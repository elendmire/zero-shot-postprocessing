import numpy as np
import pandas as pd
import pytest

import build_main_predictions as bmp

KEY = bmp.KEY


def _long(n_members=5):
    rows = []
    for valid in ("2017-07-01", "2017-07-02"):
        for step in (0.0, 6.0):
            for member in range(n_members):
                rows.append({"station_id": 1, "valid_time": pd.Timestamp(valid), "step_hours": step, "member": member,
                             "t2m_forecast": 280.0 + step + member, "t2m_obs": 281.0 + step})
    return pd.DataFrame(rows)


def test_ensemble_quantiles_match_groupwise_quantiles_for_shuffled_rows():
    long = _long()
    levels = [0.1, 0.5, 0.9]
    out = bmp.ensemble_quantiles(long.sample(frac=1, random_state=0), levels, n_members=5).set_index(KEY)
    for key, group in long.groupby(KEY):
        np.testing.assert_allclose(out.loc[key, ["q0.1", "q0.5", "q0.9"]].to_numpy(dtype=float),
                                   np.quantile(group["t2m_forecast"], levels))
        assert out.loc[key, "obs"] == group["t2m_obs"].iloc[0]


def test_ensemble_quantiles_rejects_incomplete_ensembles():
    with pytest.raises(AssertionError):
        bmp.ensemble_quantiles(_long().iloc[1:], [0.5], n_members=5)


def test_restrict_keeps_only_the_common_set_and_requires_full_coverage():
    full = bmp.ensemble_quantiles(_long(), [0.5], n_members=5)
    common = full[KEY].iloc[[2, 0]].reset_index(drop=True)
    out = bmp.restrict(full, common, "run")
    pd.testing.assert_frame_equal(out[KEY], common)
    with pytest.raises(AssertionError):
        bmp.restrict(full.iloc[:1], common, "run")


def test_check_context_rejects_a_run_with_another_context_length(tmp_path, monkeypatch):
    monkeypatch.setattr(bmp, "RESULTS", tmp_path)
    (tmp_path / "chronos2_context_160.json").write_text('{"config": {"context_length": 40}}')
    with pytest.raises(AssertionError):
        bmp.check_context("chronos2_context_160", 160)
    bmp.check_context("no_sidecar", 160)
