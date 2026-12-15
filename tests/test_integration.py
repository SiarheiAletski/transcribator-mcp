import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest
from platformdirs import user_cache_dir

from conftest import make_video
from transcribator_mcp import cache, server, transcribe


def _real_model_dir(name):
    root = Path(os.environ.get("TRANSCRIBATOR_REAL_CACHE") or user_cache_dir("transcribator-mcp", appauthor=False)) / "models"
    return root if any(root.glob(f"models--*faster-whisper-{name}")) else None


@pytest.mark.skipif(sys.platform != "darwin", reason="speech is synthesised with the macOS 'say' command")
def test_real_whisper_transcribes_synthesised_speech(tmp_path):
    models = _real_model_dir("tiny")
    if models is None:
        pytest.skip("faster-whisper 'tiny' model is not in the local cache (run: transcribator-mcp --download-model tiny)")
    (cache.cache_root() / "models").symlink_to(models, target_is_directory=True)
    aiff, wav = tmp_path / "speech.aiff", tmp_path / "speech.wav"
    subprocess.run(["say", "-o", str(aiff), "Open the display options and change the time format to timecode."], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)], check=True)
    video = make_video(tmp_path / "spoken.mp4", speech_wav=wav)
    result = asyncio.run(server.transcribe(str(video), language="en", model="tiny"))
    text = " ".join(s["text"] for s in result["segments"]).lower()
    assert result["segments"] and result["language"] == "en"
    assert sum(word in text for word in ("display", "options", "time", "format", "timecode")) >= 3
    timeline = asyncio.run(server.build_timeline(str(video), language="en", model="tiny", output="both"))
    assert timeline["speech_segments"] >= 1 and "says:" in timeline["markdown"]
    transcribe.unload_models()


def test_stdio_end_to_end_on_silent_video(tmp_path, silent_video):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "transcribator_mcp.server"],
            env={"TRANSCRIBATOR_CACHE": str(tmp_path / "cache"), "PATH": os.environ.get("PATH", ""),
                 "PYTHONPATH": str(Path(__file__).parent.parent / "src")},
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                out = {}
                for name, args in [
                    ("build_timeline", {"video_path": str(silent_video), "output": "both"}),
                    ("extract_keyframes", {"video_path": str(silent_video), "mode": "interval", "interval": 2}),
                    ("extract_keyframes", {"video_path": str(silent_video), "mode": "scene"}),
                    ("cut_clip", {"video_path": str(silent_video), "start": "0:01", "end": "0:04", "kind": "video"}),
                    ("extract_audio", {"video_path": str(silent_video)}),
                    ("unload_model", {}),
                ]:
                    result = await session.call_tool(name, args)
                    out.setdefault(name, []).append(result)
                return out

    import json

    out = asyncio.run(asyncio.wait_for(run(), 120))
    timeline = json.loads(out["build_timeline"][0].content[0].text)
    assert timeline["has_audio"] is False and timeline["scene_changes"] == 2
    interval, scene = (json.loads(r.content[0].text) for r in out["extract_keyframes"])
    assert interval["count"] == 3 and scene["count"] == 2
    assert Path(json.loads(out["cut_clip"][0].content[0].text)["clip_path"]).exists()
    assert out["extract_audio"][0].isError and "no audio track" in out["extract_audio"][0].content[0].text
    assert json.loads(out["unload_model"][0].content[0].text) == {"unloaded": False}


def test_cli_download_model(monkeypatch):
    import types

    created = []

    class Fake:
        def __init__(self, name, **kwargs):
            created.append(name)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Fake))
    monkeypatch.setattr(transcribe, "_MODELS", {})
    monkeypatch.setattr(transcribe, "check_memory", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["transcribator-mcp", "--download-model", "tiny"])
    started = []
    monkeypatch.setattr(server.mcp, "run", lambda **kw: started.append(kw))
    server.main()
    assert created == ["tiny"] and not started


def test_cli_panel_flag_starts_panel_and_server(monkeypatch):
    from transcribator_mcp import panel

    calls = []
    monkeypatch.setattr(panel, "start", lambda: calls.append("panel"))
    monkeypatch.setattr(server.mcp, "run", lambda **kw: calls.append(("run", kw)))
    monkeypatch.setattr(sys, "argv", ["transcribator-mcp", "--panel"])
    server.main()
    assert calls[0] == "panel" and calls[1][0] == "run"


def test_panel_not_started_by_default(monkeypatch):
    from transcribator_mcp import panel

    calls = []
    monkeypatch.delenv("TRANSCRIBATOR_PANEL", raising=False)
    monkeypatch.setattr(panel, "start", lambda: calls.append("panel"))
    monkeypatch.setattr(server.mcp, "run", lambda **kw: calls.append("run"))
    monkeypatch.setattr(sys, "argv", ["transcribator-mcp"])
    server.main()
    assert calls == ["run"]
