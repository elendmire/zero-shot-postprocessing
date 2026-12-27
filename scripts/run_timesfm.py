"""TimesFM-3 zero-shot forecasts on the test set.
Per station and issue time, TimesFM-3 gets the last CONTEXT_LENGTH observations as context and the ensemble
mean as covariate (past: ensemble mean at the shortest lead; future: ensemble mean per lead) and forecasts all
leads at once. The default of 160 six-hourly steps (40 days) is the main configuration of the paper. Options:
context length, no covariate, withheld recent observations (gap control).
Usage: python scripts/run_timesfm.py [--context-length 160] [--no-covariate] [--context-gap-steps 0] [--output NAME]
Output: results/<name>.parquet and .json (the parquet is not in the repository). The default name states the
configuration: timesfm_context_<N>, timesfm_nocov_context_<N> or gap24_tsfm3. The input of the evaluation
scripts, predictions_main, is built from the 160-step run by build_main_predictions.py.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from zeropp.config import load_experiment_config
from zeropp.data.splits import load_test
from zeropp.eval.results import write_result
from zeropp.eval.scores import crps_from_quantiles
from zeropp.models.tsfm_timesfm import CHECKPOINT, CHECKPOINT_REVISION, TimesFM3

CONTEXT_LENGTH = 160  # six-hourly steps of past observations and covariate, per station (40 days)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def default_name(context_length: int, no_covariate: bool = False, context_gap_steps: int = 0) -> str:
    """Result name that states the configuration of the run."""
    if context_gap_steps:
        name = f"gap{context_gap_steps * 6}_tsfm3"
        if context_length != CONTEXT_LENGTH:
            name += f"_context_{context_length}"
        return name + ("_nocov" if no_covariate else "")
    return f"timesfm_{'nocov_' if no_covariate else ''}context_{context_length}"


def _freshest_ens_mean_lookup(station_df: pd.DataFrame) -> pd.Series:
    """Ensemble mean at the shortest available lead of each valid time (past part of the covariate)."""
    min_step = station_df.groupby("valid_time")["step_hours"].transform("min")
    freshest_rows = station_df[station_df["step_hours"] == min_step]
    return freshest_rows.groupby("valid_time")["t2m_forecast"].mean()


def main(context_length: int = CONTEXT_LENGTH, output: str | None = None,
         no_covariate: bool = False, context_gap_steps: int = 0) -> None:
    name = output or default_name(context_length, no_covariate, context_gap_steps)
    quantile_levels = load_experiment_config().quantile_levels
    t0 = time.time()

    test_df = load_test()
    test_df["issue_time"] = test_df["valid_time"] - pd.to_timedelta(test_df["step_hours"], unit="h")

    model = TimesFM3(quantile_levels=quantile_levels, device=DEVICE)
    print(f"Running TimesFM-3 on device={DEVICE!r}, context_length={context_length}, no_covariate={no_covariate}, "
          f"context_gap_steps={context_gap_steps} -> results/{name}.parquet")

    tsfm_preds, obs_values = [], []
    meta_station, meta_valid_time, meta_step_hours = [], [], []
    n_groups = 0
    n_skipped_short_context = 0
    n_skipped_missing_covariate = 0

    for station_id, station_df in test_df.groupby("station_id"):
        station_df = station_df.sort_values("valid_time")

        # observed series of the station (model context)
        obs_lookup = (
            station_df.drop_duplicates("valid_time")[["valid_time", "t2m_obs"]]
            .sort_values("valid_time")
            .reset_index(drop=True)
        )
        obs_times = obs_lookup["valid_time"].to_numpy()
        obs_vals = obs_lookup["t2m_obs"].to_numpy()

        # past part of the ensemble-mean covariate
        freshest_ens_mean = _freshest_ens_mean_lookup(station_df)
        ens_vals = freshest_ens_mean.reindex(obs_lookup["valid_time"]).to_numpy()

        for issue_time, group in station_df.groupby("issue_time"):
            n_groups += 1
            idx = np.searchsorted(obs_times, np.datetime64(issue_time), side="left")
            gap = context_gap_steps
            if idx < context_length + gap:
                n_skipped_short_context += 1
                continue

            # with a gap the context ends `gap` steps before the issue time; the covariate is kept in full
            past_ens_covariate = ens_vals[idx - gap - context_length: idx]
            if np.isnan(past_ens_covariate).any():
                n_skipped_missing_covariate += 1
                continue
            context = obs_vals[idx - gap - context_length: idx - gap]

            by_lead = (
                group.groupby("step_hours")
                .agg(
                    ens_mean=("t2m_forecast", "mean"),
                    obs=("t2m_obs", "first"),
                    valid_time=("valid_time", "first"),
                )
                .sort_index()
            )
            future_ens_means = by_lead["ens_mean"].to_numpy()
            horizon = len(future_ens_means)
            if horizon == 0:
                continue
            lead_pos = np.arange(horizon)
            if gap > 0:
                # lead l maps to horizon step l/6 + gap; needs the complete 6-hourly lead grid
                if not np.array_equal(by_lead.index.to_numpy(), 6.0 * np.arange(horizon)):
                    n_skipped_missing_covariate += 1
                    continue
                lead_pos = lead_pos + gap
                horizon = horizon + gap

            # ensemble mean over past and future
            covariate = np.concatenate([past_ens_covariate, future_ens_means])

            tsfm_input = {"context": [context], "horizon": horizon}
            if not no_covariate:
                tsfm_input["past_future_ens_mean"] = [covariate]
            tsfm_pred = model.predict_quantiles(tsfm_input)  # shape (1, horizon, n_quantiles)

            for i, step_hours in enumerate(by_lead.index):
                tsfm_preds.append(tsfm_pred[0, lead_pos[i]])
                obs_values.append(by_lead["obs"].iloc[i])
                meta_station.append(station_id)
                meta_valid_time.append(by_lead["valid_time"].iloc[i])
                meta_step_hours.append(step_hours)

    print(
        f"Processed {n_groups} (station, issue_time) groups "
        f"({n_skipped_short_context} skipped for insufficient prior context, "
        f"{n_skipped_missing_covariate} skipped for missing past ensemble-mean coverage)"
    )

    n = len(obs_values)
    preds = np.array(tsfm_preds).reshape(n, len(quantile_levels))
    obs = np.array(obs_values).reshape(n)
    res = pd.DataFrame(preds, columns=[f"q{level}" for level in quantile_levels])
    res.insert(0, "obs", obs)
    res.insert(0, "step_hours", meta_step_hours)
    res.insert(0, "valid_time", meta_valid_time)
    res.insert(0, "station_id", meta_station)
    res.insert(0, "method", "tsfm3")
    write_result(res, name=name, model_version=f"{CHECKPOINT} @ {CHECKPOINT_REVISION[:12]}",
                 config={"context_length": context_length, "covariate": not no_covariate,
                         "context_gap_steps": context_gap_steps, "quantile_levels": quantile_levels,
                         "device": DEVICE, "n_rows": n, "runtime_s": time.time() - t0})
    crps = crps_from_quantiles(obs.reshape(n, 1), preds.reshape(n, 1, -1), quantile_levels).mean()
    print(f"TimesFM-3 (context_length={context_length}): {n} instances, CRPS={crps:.4f}; saved results/{name}.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-length", type=int, default=CONTEXT_LENGTH)
    parser.add_argument("--output", default=None, help="result name (default: states the configuration)")
    parser.add_argument("--context-gap-steps", type=int, default=0,
                        help="withhold the last N six-hourly observations before issue time (context ends N steps earlier; "
                             "horizon extended by N, lead l -> step l/6+N); only the original leads are scored")
    parser.add_argument("--no-covariate", action="store_true",
                        help="run TimesFM-3 on the target context only (no past_future_covariates)")
    args = parser.parse_args()
    main(context_length=args.context_length, output=args.output, no_covariate=args.no_covariate,
         context_gap_steps=args.context_gap_steps)
