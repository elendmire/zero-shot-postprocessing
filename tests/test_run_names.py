"""Default result names of the zero-shot runs must state the configuration and match the names read later."""
import pytest

pytest.importorskip("torch")


def test_chronos_default_output_states_the_context_length():
    import run_chronos2 as run
    assert run.CONTEXT_LENGTH == 160
    assert run.default_out(160) == "results/chronos2_context_160"
    assert run.default_out(40) == "results/chronos2_context_40"
    assert run.default_out(160, 4) == "results/gap24_chronos2"


def test_timesfm_default_output_states_the_configuration():
    pytest.importorskip("timesfm")
    import run_timesfm as run
    assert run.CONTEXT_LENGTH == 160
    assert run.default_name(160) == "timesfm_context_160"
    assert run.default_name(8, no_covariate=True) == "timesfm_nocov_context_8"
    assert run.default_name(160, context_gap_steps=4) == "gap24_tsfm3"


def test_context_summaries_read_the_named_runs():
    import context_length_summary as cls
    import short_context_summary as scs
    assert cls._path(40).name == "timesfm_context_40.parquet"
    files = {label: fname for label, _, _, _, fname in scs.RUNS}
    assert files["timesfm3_cov_40"] == "timesfm_context_40"
    assert files["chronos2_40"] == "chronos2_context_40"
