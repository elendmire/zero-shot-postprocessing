"""Diebold-Mariano tests behind the comparisons made in the text.

Every test is the HAC Diebold-Mariano test on daily mean CRPS differences used elsewhere in the paper
(zeropp.eval.robust_significance: Newey-West lag 5, Harvey et al. correction), computed on the common test set.
mean_diff is CRPS(method_a) - CRPS(method_b), so a negative value favours method_a. Families:

  overall    every method against TimesFM-3 and Chronos-2 (40-day context), and TimesFM-3 against Chronos-2
  lead_0_24  the same on lead times 0-24 h
  lead       local lead-specific EMOS and single-rule rolling EMOS (40 days) against both models at each lead time
  season     single-rule rolling EMOS (40 days) and local lead-specific EMOS against both models in each season
  same_days  single-rule rolling EMOS against both models given the same number of days
  vs_loso    single-rule rolling EMOS against lead-specific EMOS of the other stations, for each window
  between    further pairs of trained methods

p_holm is the Holm-adjusted p-value over the tests of a family with the same pair of methods (21 lead times or
four seasons) and equals dm_pvalue elsewhere. The CRPS of the DRN is the mean over three seeds per instance.

Inputs: predictions_main, chronos2_context_{8,28,40,160,640}, timesfm_context_{8,40,640} and instance_crps_emos
(emos_variants.py --parts sweep,loso,rolling_all) in results/, and the archives in data/raw/.
Output: results/significance_tests.parquet and .json.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from zeropp.config import load_experiment_config
from zeropp.data.build import build_test_long_table, build_train_ensemble_stats_with_ids
from zeropp.eval.results import write_result
from zeropp.eval.robust_significance import robust_comparison
from zeropp.eval.scores import crps_from_quantiles
from zeropp.models.drn import DRN
from zeropp.models.variance_inflation import VarianceInflationBaseline

import training_size as sweep
from seasonal_training import SEASONS, season_of_month

RESULTS = Path("results")
KEY = ["station_id", "valid_time", "step_hours"]
MODELS = ("tsfm3", "chronos2")
ROLLING = "rolling_emos_local_adaptive_w"
MAIN_WINDOW = 40
# context steps of the zero-shot runs with a rolling window of the same number of days
SAME_DAYS = {"tsfm3": {2: 8, 10: 40, 40: 160, 160: 640}, "chronos2": {2: 8, 7: 28, 10: 40, 40: 160, 160: 640}}


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def model_crps(name: str, keys: pd.DataFrame, levels: list[float], method: str | None = None) -> np.ndarray:
    """Per-instance CRPS of a prediction file, in the order of keys."""
    qcols = [f"q{level}" for level in levels]
    d = pd.read_parquet(RESULTS / f"{name}.parquet")
    if method is not None:
        d = d[d["method"] == method]
    m = keys.merge(d.drop_duplicates(KEY), on=KEY, how="left")
    assert m["obs"].notna().all(), f"{name} does not cover the common set"
    return crps_from_quantiles(m["obs"].to_numpy()[:, None], m[qcols].to_numpy()[:, None, :], levels).ravel()


def trained_crps(test: pd.DataFrame, levels: list[float], seeds: list[int]) -> dict:
    """Per-instance CRPS of the DRN and of both variance-inflation baselines, fit on the full archive."""
    train = build_train_ensemble_stats_with_ids(sweep.REFORECAST_PATH, sweep.REFORECAST_OBS_PATH)
    X = {"ens_mean": test[["ens_mean"]].to_numpy(), "ens_var": test[["ens_var"]].to_numpy()}
    y = test[["obs"]].to_numpy()

    def crps(q):
        return crps_from_quantiles(y, q, levels).ravel()

    out = {
        "var_inflation_fixed": crps(VarianceInflationBaseline.from_fixed_multiplier(
            sweep.LAMBDA_CLIM, quantile_levels=levels).predict_quantiles(X)),
        "var_inflation_trainfit": crps(VarianceInflationBaseline(quantile_levels=levels).fit(
            train[["ens_mean", "ens_var", "t2m_obs"]]).predict_quantiles(X)),
    }
    cols = ["station_id", "year_idx", "time_idx", "ens_mean", "ens_var", "t2m_obs"]
    out["drn"] = np.mean([crps(DRN(quantile_levels=levels, seed=s).fit(train[cols]).predict_quantiles(
        {**X, "station_id": test["station_id"].to_numpy()})) for s in seeds], axis=0)
    return out


def compare(loss: dict, a: str, b: str, valid_time: np.ndarray, mask: np.ndarray, **labels) -> dict:
    la, lb = loss[a][mask], loss[b][mask]
    assert not (np.isnan(la).any() or np.isnan(lb).any()), (a, b)
    return {**labels, "method_a": a, "method_b": b, "n_instances": int(mask.sum()), "crps_a": float(la.mean()),
            "crps_b": float(lb.mean()), **robust_comparison(la, lb, valid_time[mask])}


def main() -> None:
    cfg = load_experiment_config()
    levels, seeds = cfg.quantile_levels, cfg.data_size_sweep_seeds[:3]

    emos = pd.read_parquet(RESULTS / "instance_crps_emos.parquet")
    keys = emos[KEY]
    loss = {c: emos[c].to_numpy(dtype=float) for c in emos.columns if c not in KEY}
    loss["raw_ensemble"] = model_crps("predictions_main", keys, levels, "raw_ensemble")
    loss["tsfm3"] = model_crps("predictions_main", keys, levels, "tsfm3")
    loss["chronos2"] = model_crps("chronos2_context_160", keys, levels)
    for model, runs in SAME_DAYS.items():
        prefix = "timesfm" if model == "tsfm3" else "chronos2"
        for steps in runs.values():
            loss[f"{model}_ctx{steps}"] = model_crps(f"{prefix}_context_{steps}", keys, levels)

    long = build_test_long_table(sweep.FORECAST_PATH, sweep.FORECAST_OBS_PATH)
    test = keys.merge(long.groupby(KEY).agg(ens_mean=("t2m_forecast", "mean"), ens_var=("t2m_forecast", "var"),
                                            obs=("t2m_obs", "first")).reset_index(), on=KEY, how="left")
    loss.update(trained_crps(test, levels, seeds))

    vt = keys["valid_time"].to_numpy()
    step = keys["step_hours"].to_numpy()
    issue = pd.to_datetime(keys["valid_time"]) - pd.to_timedelta(keys["step_hours"], unit="h")
    season = issue.dt.month.map(season_of_month).to_numpy()
    everything = np.ones(len(keys), dtype=bool)
    rolling = f"{ROLLING}{MAIN_WINDOW}"
    methods = ["raw_ensemble", "var_inflation_fixed", "emos_loso", "emos_loso_leadspec", "var_inflation_trainfit",
               "emos_pooled", "emos_pooled_leadspec", "emos_local", "emos_local_leadspec", "drn", rolling]

    rows = []
    for family, mask in [("overall", everything), ("lead_0_24", step <= 24)]:
        for m in methods:
            rows += [compare(loss, m, ref, vt, mask, family=family) for ref in MODELS]
        rows.append(compare(loss, "tsfm3", "chronos2", vt, mask, family=family))
    for m in ("emos_local_leadspec", rolling):
        for ref in MODELS:
            rows += [compare(loss, m, ref, vt, step == s, family="lead", step_hours=float(s))
                     for s in np.unique(step)]
            rows += [compare(loss, m, ref, vt, season == s, family="season", season=s) for s in SEASONS]
    for ref, runs in SAME_DAYS.items():
        rows += [compare(loss, f"{ROLLING}{days}", f"{ref}_ctx{steps}", vt, everything, family="same_days",
                         window_days=days) for days, steps in runs.items()]
    windows = sorted(int(c.removeprefix(ROLLING)) for c in loss if c.startswith(ROLLING))
    rows += [compare(loss, f"{ROLLING}{w}", "emos_loso_leadspec", vt, everything, family="vs_loso", window_days=w)
             for w in windows]
    for a, b in [(rolling, "emos_local_leadspec"), (rolling, "drn"), ("drn", "emos_local"),
                 ("emos_local_leadspec", "drn")]:
        rows.append(compare(loss, a, b, vt, everything, family="between"))

    out = pd.DataFrame(rows)
    out["p_holm"] = out["dm_pvalue"]
    for family in ("lead", "season"):
        for _, idx in out[out["family"] == family].groupby(["method_a", "method_b"]).groups.items():
            out.loc[idx, "p_holm"] = holm(out.loc[idx, "dm_pvalue"].to_numpy())
    write_result(out, name="significance_tests", model_version="significance-tests",
                 config={"hac_lag": 5, "bootstrap_block_days": 7, "drn_seeds": seeds, "same_days": SAME_DAYS,
                         "main_window_days": MAIN_WINDOW})
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 400):
        print(out[["family", "method_a", "method_b", "step_hours", "season", "window_days", "crps_a", "crps_b",
                   "mean_diff", "dm_pvalue", "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
