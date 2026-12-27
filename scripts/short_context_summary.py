"""Scores of every TimesFM-3 and Chronos-2 context-length run on the instances common to all runs.
Context lengths are in six-hourly steps (40 steps = 10 days); CRPS is twice the mean pinball loss. Runs read
(missing files are skipped): timesfm_context_*, timesfm_nocov_context_* and chronos2_context_*.
Output: results/short_context_summary.parquet (Fig. 2, Table 6).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from zeropp.eval.results import write_result

R = Path("results")
KEYS = ["station_id", "valid_time", "step_hours"]
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
QCOLS = [f"q{q}" for q in LEVELS]

# (label, model, covariate, context steps, file)
RUNS = (
    [(f"timesfm3_cov_{n}", "timesfm3", True, n, f"timesfm_context_{n}") for n in (4, 8, 16, 32, 40, 160, 640)]
    + [(f"timesfm3_nocov_{n}", "timesfm3", False, n, f"timesfm_nocov_context_{n}") for n in (4, 8, 16, 32, 40)]
    + [(f"chronos2_{n}", "chronos2", True, n, f"chronos2_context_{n}") for n in (8, 16, 28, 40, 160, 640)]
)


def crps_pinball(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    lv = np.asarray(LEVELS)
    d = y[:, None] - q
    return 2.0 * np.mean(np.maximum(lv * d, (lv - 1.0) * d), axis=1)


def main() -> None:
    loaded = {}
    for label, model, cov, n, fname in RUNS:
        path = R / f"{fname}.parquet"
        if not path.exists():
            print(f"missing {path}, skipped")
            continue
        df = pd.read_parquet(path).drop_duplicates(KEYS)
        loaded[label] = (model, cov, n, fname, df)
        print(f"{label:22s} {fname:34s} rows={len(df)}")

    common = None
    for _, _, _, _, df in loaded.values():
        k = pd.MultiIndex.from_frame(df[KEYS])
        common = k if common is None else common.intersection(k)
    common_df = common.to_frame(index=False)
    print(f"common instance set: {len(common_df)} rows across {len(loaded)} runs")

    rows = []
    for label, (model, cov, n, fname, df) in loaded.items():
        d = common_df.merge(df, on=KEYS, how="left").sort_values(KEYS)
        y = d["obs"].to_numpy(dtype=float)
        q = d[QCOLS].to_numpy(dtype=float)
        crps = crps_pinball(y, q)
        rows.append({
            "run": label, "model": model, "covariate": cov, "context_steps": n,
            "context_days": n / 4.0, "n_instances": len(d), "n_own_instances": len(loaded[label][4]),
            "crps": float(crps.mean()),
            "coverage_80pct": float(np.mean((y >= q[:, 0]) & (y <= q[:, -1]))),
            "mean_width_80pct": float(np.mean(q[:, -1] - q[:, 0])),
            "source": fname,
        })
    out = pd.DataFrame(rows).sort_values(["model", "covariate", "context_steps"]).reset_index(drop=True)
    write_result(out, name="short_context_summary", model_version="short-context-summary",
                 config={"runs": {r[0]: r[4] for r in RUNS if r[0] in loaded}, "n_common_instances": len(common_df)})
    print(out.drop(columns=["source"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
