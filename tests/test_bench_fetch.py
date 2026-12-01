"""Fetcher retry / atomic-write logic with HTTP mocked (no network)."""
import io
import urllib.error
import zipfile

import pytest

from ergocheck.bench import andy


def _http_err(code, retry_after=None):
    from email.message import Message
    h = Message()
    if retry_after:
        h["Retry-After"] = retry_after
    return urllib.error.HTTPError("https://x/f.zip", code, "err", h, None)


def _patch(monkeypatch, outcomes):
    calls = []
    it = iter(outcomes)

    def fake(req, timeout=None):
        calls.append(req)
        o = next(it)
        if isinstance(o, Exception):
            raise o
        return o

    monkeypatch.setattr(andy.urllib.request, "urlopen", fake)
    return calls


def test_retries_500_then_succeeds(monkeypatch):
    calls = _patch(monkeypatch, [_http_err(500), _http_err(503), "ok"])
    sleeps = []
    r = andy._urlopen_retry(andy.urllib.request.Request("https://x/f.zip"), sleep=sleeps.append)
    assert r == "ok" and len(calls) == 3
    assert sleeps == [2.0, 4.0]  # exponential backoff


def test_honours_retry_after(monkeypatch):
    _patch(monkeypatch, [_http_err(429, "7"), "ok"])
    sleeps = []
    andy._urlopen_retry(andy.urllib.request.Request("https://x/f.zip"), sleep=sleeps.append)
    assert sleeps == [7.0]


def test_retries_network_errors(monkeypatch):
    _patch(monkeypatch, [urllib.error.URLError("reset"), TimeoutError("t"), "ok"])
    assert andy._urlopen_retry(andy.urllib.request.Request("https://x/f.zip"), sleep=lambda s: None) == "ok"


def test_404_not_retried_and_names_url(monkeypatch):
    calls = _patch(monkeypatch, [_http_err(404)])
    with pytest.raises(andy.FetchError, match=r"404.*https://x/f\.zip"):
        andy._urlopen_retry(andy.urllib.request.Request("https://x/f.zip"), sleep=lambda s: None)
    assert len(calls) == 1


def test_gives_up_with_clear_error(monkeypatch):
    calls = _patch(monkeypatch, [_http_err(500)] * 3)
    with pytest.raises(andy.FetchError, match=r"giving up after 3 tries \(HTTP 500\).*https://x/f\.zip"):
        andy._urlopen_retry(andy.urllib.request.Request("https://x/f.zip"), tries=3, sleep=lambda s: None)
    assert len(calls) == 3


def test_atomic_write_leaves_no_part_file(tmp_path):
    p = tmp_path / "a.mp4"
    andy._atomic_write(p, b"abc")
    assert p.read_bytes() == b"abc" and not list(tmp_path.glob("*.part"))


def test_read_member_roundtrip_and_crc(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("m.bin", b"hello world")
    z = zipfile.ZipFile(io.BytesIO(buf.getvalue()))
    assert andy._read_member(z, "m.bin") == b"hello world"
    raw = bytearray(buf.getvalue())
    raw[raw.index(b"hello")] ^= 0xFF  # corrupt payload -> CRC mismatch
    with pytest.raises(zipfile.BadZipFile):
        andy._read_member(zipfile.ZipFile(io.BytesIO(bytes(raw))), "m.bin")
