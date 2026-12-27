import numpy as np
import pandas as pd

import significance_tests as sig


def test_holm_matches_hand_computed_values_and_keeps_order():
    np.testing.assert_allclose(sig.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_holm_is_capped_at_one():
    assert sig.holm([0.9, 0.8]).max() == 1.0


def test_compare_sign_and_mask():
    days = pd.date_range("2018-01-01", periods=60).to_numpy()
    rng = np.random.default_rng(0)
    loss = {"a": 1.0 + 0.1 * rng.random(60), "b": 2.0 + 0.1 * rng.random(60)}
    mask = np.arange(60) < 40
    out = sig.compare(loss, "a", "b", days, mask, family="overall")
    assert out["n_instances"] == 40 and out["mean_diff"] < 0 and out["dm_pvalue"] < 0.01


def test_same_days_pairs_use_equal_lengths():
    for runs in sig.SAME_DAYS.values():
        assert all(steps == 4 * days for days, steps in runs.items())
