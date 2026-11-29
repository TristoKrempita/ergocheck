import pytest
import typer

from ergocheck.cli import _check_duration
from ergocheck.ingest import VideoMeta


def _meta(duration):
    return VideoMeta("x.mp4", 64, 48, 10.0, 0, duration, "h264", 0, False)


def test_check_duration():
    _check_duration(_meta(599.0), 600)
    with pytest.raises(typer.Exit):
        _check_duration(_meta(601.0), 600)
    _check_duration(_meta(9999.0), 0)  # 0 disables
