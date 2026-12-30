"""Report the selected LES paths without implying that a launch has run."""
from gpuwm.core import arwen_plus as ap, les_fast
from test_les_diagnostic_ccn import _storm, automatic


def test_storm_report_distinguishes_mp8_and_the_deep_column_selector(automatic, monkeypatch):
    for key in ("HEAD", "WIND", "TKE_DIFFUSION", "BRICK", "MARCH", "STREAM_COLUMNS", "DIFF6_PACK"):
        monkeypatch.delenv("GPUWM_LES_" + key, raising=False)
    with ap.offline_child_scope():
        thompson = _storm(mp_physics=8, nssl_ccn_on=-1)
        rpt = les_fast.selection_report(thompson)
        assert rpt["form"] == "fast" and "ROUTES" in rpt["parts"]
        assert rpt["eligible_storm_operators"] == [
            "TKE_DIFFUSION", "HEAD", "WIND", "BRICK", "MARCH", "STREAM_COLUMNS"]
        assert "DIFF6_PACK" in rpt["parts"]
        with monkeypatch.context() as m:
            m.setenv("GPUWM_LES_DIFF6_PACK", "0")
            disabled = les_fast.selection_report(thompson)
            assert "DIFF6_PACK" not in disabled["parts"]
            assert set(disabled["parts"]) == set(rpt["parts"]) - {"DIFF6_PACK"}
        rpt = les_fast.selection_report(_storm(mp_physics=8, nssl_ccn_on=-1, diff_6th_opt=0))
        assert "DIFF6_PACK" not in rpt["parts"]
        assert les_fast.selection_report(_storm(nz=49))["eligible_storm_operators"] == [
            "TKE_DIFFUSION", "HEAD", "WIND", "BRICK", "MARCH"]
        assert les_fast.selection_report(_storm(nz=64))["eligible_storm_operators"] == [
            "TKE_DIFFUSION", "HEAD", "WIND", "BRICK", "MARCH", "STREAM_COLUMNS"]
        monkeypatch.setenv("GPUWM_LES_BRICK", "0")
        assert les_fast.selection_report(_storm())["eligible_storm_operators"] == [
            "TKE_DIFFUSION", "HEAD", "WIND", "STREAM_COLUMNS"]
        monkeypatch.setenv("GPUWM_LES_FAST", "0")
        for cfg in (thompson, _storm()):
            rpt = les_fast.selection_report(cfg)
            assert rpt["form"] == "ordinary" and not rpt["eligible_storm_operators"]
