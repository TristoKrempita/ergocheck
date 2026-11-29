"""Tests for video ingestion module."""

from pathlib import Path

from ergocheck.ingest import VideoMeta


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


def _write_clip(path, n=30, fps=10, size=(64, 48)):
    import cv2
    import numpy as np

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        frame = np.full((size[1], size[0], 3), i * 8, np.uint8)
        frame[:, :, 2] = 200  # red channel in BGR
        w.write(frame)
    w.release()


def _meta(path, rotation=0):
    return VideoMeta(path, 64, 48, 10.0, 30, 3.0, "mpeg4", rotation, False)


def test_iter_frames_is_lazy_and_ordered(tmp_path):
    import types

    from ergocheck.ingest import iter_frames, read_frames

    clip = tmp_path / "c.mp4"
    _write_clip(clip)
    it = iter_frames(clip, _meta(clip))
    assert isinstance(it, types.GeneratorType)
    frames = list(it)
    assert len(frames) == 30
    ts = [t for _, t in frames]
    assert ts == sorted(ts) and ts[1] - ts[0] == __import__("pytest").approx(0.1, abs=0.02)
    assert frames[0][0].shape == (48, 64, 3)
    # RGB by default (red channel is index 0), BGR on request
    assert frames[0][0][..., 0].mean() > 150
    bgr = next(iter_frames(clip, _meta(clip), bgr=True))[0]
    assert bgr[..., 2].mean() > 150
    # eager helper agrees
    eager, ets = read_frames(clip, _meta(clip))
    assert len(eager) == 30 and ets == ts


def test_iter_frames_sparse_and_rotation(tmp_path):
    from ergocheck.ingest import iter_frames

    clip = tmp_path / "c.mp4"
    _write_clip(clip)
    sparse = list(iter_frames(clip, _meta(clip), min_interval_s=1.0))
    assert [round(t) for _, t in sparse] == [0, 1, 2]
    rot = next(iter_frames(clip, _meta(clip, rotation=90)))[0]
    assert rot.shape == (64, 48, 3)
