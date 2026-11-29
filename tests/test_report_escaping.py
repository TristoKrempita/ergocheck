import pandas as pd
import pytest
import typer

from ergocheck.cli import _check_grip
from ergocheck.report import generate_ergo_report

XSS = '<img src=x onerror=alert(1)>'


def _scores():
    cols = ["reba_final", "trunk_score", "neck_score", "legs_score",
            "upper_arm_score", "lower_arm_score", "wrist_score"]
    df = pd.DataFrame([[5, 2, 1, 1, 2, 1, 1]] * 3, columns=cols)
    df["frame_idx"] = range(3)
    return df


def test_ergo_report_escapes_user_fields(tmp_path):
    meta = {"grip": XSS, "assessment": "<b>x</b>", "subject_note": "<script>1</script>",
            "date": "<i>d</i>", "resolution": "<u>r</u>"}
    out = generate_ergo_report(_scores(), meta, tmp_path / "report.html")
    html = out.read_text(encoding="utf-8")
    for raw in (XSS, "<b>x</b>", "<script>1</script>", "<i>d</i>", "<u>r</u>"):
        assert raw not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html


def test_check_grip():
    assert _check_grip(" Poor ") == "poor"
    for bad in (XSS, "", "great", "good;"):
        with pytest.raises(typer.BadParameter):
            _check_grip(bad)
