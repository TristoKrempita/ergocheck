"""Tests for video ingestion module."""

from pathlib import Path

from formcheck.ingest import VideoMeta


class TestVideoMeta:
    def test_needs_reencode_hevc(self):
        meta = VideoMeta(
            path=Path("test.mp4"),
            width=1920, height=1080, fps=30.0,
            nb_frames=300, duration_s=10.0,
            codec="hevc", rotation=0, needs_reencode=True,
        )
        assert meta.needs_reencode is True

    def test_no_reencode_h264(self):
        meta = VideoMeta(
            path=Path("test.mp4"),
            width=1920, height=1080, fps=30.0,
            nb_frames=300, duration_s=10.0,
            codec="h264", rotation=0, needs_reencode=False,
        )
        assert meta.needs_reencode is False

    def test_rotation_stored(self):
        meta = VideoMeta(
            path=Path("test.mp4"),
            width=1080, height=1920, fps=60.0,
            nb_frames=600, duration_s=10.0,
            codec="h264", rotation=90, needs_reencode=False,
        )
        assert meta.rotation == 90
