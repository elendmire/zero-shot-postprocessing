"""Build results/predictions_main.parquet, the input of the evaluation scripts.

predictions_main holds the per-instance quantiles of the raw ensemble and of TimesFM-3 with the main 160-step
(40-day) context, both restricted to the common test set, i.e. the instances of the longest context
(timesfm_context_640). The raw-ensemble quantiles are computed from the 51 members. The matching Chronos-2 run,
chronos2_context_160, is read directly by the evaluation scripts; this script checks that it covers the set.

Inputs: results/timesfm_context_160.parquet, results/timesfm_context_640.parquet, results/chronos2_context_160
(.parquet and .json) and the test archive in data/raw/.
Output: results/predictions_main.parquet and .json (the parquet is not in the repository).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from zeropp.config import load_experiment_config
from zeropp.data.splits import load_test
from zeropp.eval.results import write_result
from zeropp.eval.scores import crps_from_quantiles

RESULTS = Path("results")
KEY = ["station_id", "valid_time", "step_hours"]
MAIN_CONTEXT = 160  # six-hourly steps (40 days)
COMMON_CONTEXT = 640  # longest context; its instances are the common test set
N_COMMON = 583_450
N_MEMBERS = 51


def ensemble_quantiles(test: pd.DataFrame, levels: list[float], n_members: int = N_MEMBERS) -> pd.DataFrame:
    """Empirical member quantiles and the observation of every (station, valid time, lead)."""
    t = test.sort_values(KEY, kind="stable")
    assert (t.groupby(KEY).size() == n_members).all(), "instances with a different number of members"
    members = t["t2m_forecast"].to_numpy().reshape(-1, n_members)
    first = t.iloc[::n_members]
    out = first[KEY].reset_index(drop=True)
    out["obs"] = first["t2m_obs"].to_numpy()
    out[[f"q{level}" for level in levels]] = np.quantile(members, levels, axis=1).T
    return out


def restrict(df: pd.DataFrame, common: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rows of df on the common set, in the order of the common set; every instance must be present once."""
    assert not df.duplicated(KEY).any(), f"duplicate instances in {name}"
    out = common.merge(df, on=KEY, how="left")
    assert out["obs"].notna().all(), f"{name} does not cover the common set"
    return out


def check_context(name: str, expected: int) -> None:
    """Compare the context length in the JSON sidecar of a run, if there is one, with the expected value."""
    path = RESULTS / f"{name}.json"
    if path.exists():
        got = json.loads(path.read_text())["config"]["context_length"]
        assert got == expected, f"{name} was run with {got} steps of context, expected {expected}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    levels = load_experiment_config().quantile_levels
    qcols = [f"q{level}" for level in levels]
    main_name, common_name = f"timesfm_context_{MAIN_CONTEXT}", f"timesfm_context_{COMMON_CONTEXT}"
    chronos_name = f"chronos2_context_{MAIN_CONTEXT}"
    for name, n in [(main_name, MAIN_CONTEXT), (common_name, COMMON_CONTEXT), (chronos_name, MAIN_CONTEXT)]:
        check_context(name, n)

    common = pd.read_parquet(RESULTS / f"{common_name}.parquet", columns=KEY)
    assert len(common) == N_COMMON and not common.duplicated().any(), f"common set has {len(common)} instances"
    tsfm = pd.read_parquet(RESULTS / f"{main_name}.parquet")
    if "method" in tsfm.columns:
        tsfm = tsfm[tsfm["method"] == "tsfm3"]
    tsfm = restrict(tsfm, common, main_name)
    raw = restrict(ensemble_quantiles(load_test(), levels), common, "raw ensemble")
    np.testing.assert_allclose(raw["obs"].to_numpy(), tsfm["obs"].to_numpy(), rtol=0, atol=1e-3)
    chronos = restrict(pd.read_parquet(RESULTS / f"{chronos_name}.parquet"), common, chronos_name)

    out = pd.concat([d.assign(method=m)[["method"] + KEY + ["obs"] + qcols]
                     for m, d in [("raw_ensemble", raw), ("tsfm3", tsfm)]], ignore_index=True)
    crps = {m: float(crps_from_quantiles(d["obs"].to_numpy()[:, None], d[qcols].to_numpy()[:, None, :], levels).mean())
            for m, d in [("raw_ensemble", raw), ("tsfm3", tsfm), ("chronos2", chronos)]}
    print({m: round(v, 4) for m, v in crps.items()})
    inputs = [RESULTS / f"{n}.parquet" for n in (main_name, common_name, chronos_name)]
    write_result(out, name="predictions_main", model_version="main-predictions",
                 config={"context_length": MAIN_CONTEXT, "common_set": common_name, "n_instances": len(common),
                         "quantile_levels": levels, "crps": crps,
                         "inputs_sha256": {p.name: sha256(p) for p in inputs}})


if __name__ == "__main__":
    main()
