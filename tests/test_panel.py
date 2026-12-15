import json
import urllib.error
import urllib.request

import pytest

from transcribator_mcp import cache, panel, transcribe


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("TRANSCRIBATOR_PANEL_PORT", "0")
    srv = panel.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def call(url, data=None, token=True, host=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Panel-Token"] = panel.TOKEN
    if host:
        headers["Host"] = host
    body = json.dumps(data).encode() if data is not None else None
    request = urllib.request.Request(url, data=body, headers=headers, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8")


def test_page_and_status(server, sample_video):
    cache.remember_video("a" * 20, sample_video)
    code, html = call(server + "/")
    assert code == 200 and panel.TOKEN in html
    code, body = call(server + "/api/status")
    status = json.loads(body)
    assert code == 200 and status["model"]["loaded"] == []
    assert status["videos"][0]["name"] == "sample.mp4"
    assert "available_mb" in status["system"]


def test_post_requires_token_and_local_host(server):
    assert call(server + "/api/unload", {}, token=False)[0] == 403
    assert call(server + "/api/unload", {}, host="evil.example.com")[0] == 403
    assert call(server + "/api/status", host="evil.example.com")[0] == 403


def test_unload_via_panel(server, monkeypatch):
    monkeypatch.setattr(transcribe, "_MODELS", {("small", "cpu", "int8"): object()})
    code, body = call(server + "/api/unload", {})
    assert code == 200 and json.loads(body) == {"unloaded": True}
    assert not transcribe._MODELS


def test_clear_video_removes_its_data_only(server, sample_video):
    first, second = "a" * 20, "b" * 20
    for h in (first, second):
        cache.remember_video(h, sample_video)
        cache.subdir("frames", h).joinpath("x.jpg").write_bytes(b"1")
    code, _ = call(server + "/api/clear", {"scope": "video", "target": first})
    assert code == 200
    root = cache.cache_root()
    assert not (root / "videos" / first).exists() and not (root / "frames" / first).exists()
    assert (root / "videos" / second).exists() and (root / "frames" / second).exists()


def test_clear_rejects_bad_targets(server):
    assert call(server + "/api/clear", {"scope": "video", "target": "../.."})[0] == 400
    assert call(server + "/api/clear", {"scope": "model", "target": "../videos"})[0] == 400
    assert call(server + "/api/clear", {"scope": "everything"})[0] == 400


def test_delete_model_dir(server):
    model = cache.subdir("models", "models--Systran--faster-whisper-tiny")
    (model / "weights.bin").write_bytes(b"1234")
    other = cache.subdir("videos", "keep")
    code, _ = call(server + "/api/clear", {"scope": "model", "target": "models--Systran--faster-whisper-tiny"})
    assert code == 200 and not model.exists() and other.exists()


def test_dir_size_ignores_symlinks(tmp_path):
    real = tmp_path / "blobs"
    real.mkdir()
    (real / "a.bin").write_bytes(b"x" * 100)
    (tmp_path / "link.bin").symlink_to(real / "a.bin")
    assert cache.dir_size(tmp_path) == 100
