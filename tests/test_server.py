import asyncio

from transcribator_mcp import server, transcribe


def test_build_timeline_end_to_end_with_mocked_speech(sample_video, monkeypatch):
    def fake(path, video_hash, language, model, glossary, progress=None):
        return {"language": "en", "duration": 6.0,
                "segments": [{"start": 0.5, "end": 1.5, "text": "first"},
                             {"start": 3.0, "end": 4.0, "text": "second"}]}

    monkeypatch.setattr(transcribe, "transcribe_video", fake)
    result = asyncio.run(server.build_timeline(str(sample_video), output="both"))
    assert result["speech_segments"] == 2
    assert result["scene_changes"] == 2
    assert "says: \"first\"" in result["markdown"]
    assert all(e["frame"] for e in result["events"])


def test_tools_registered():
    names = {t.name for t in asyncio.run(server.mcp.list_tools())}
    assert names == {"extract_audio", "transcribe", "extract_keyframes", "build_timeline", "cut_clip", "unload_model"}


def test_unload_model_tool(monkeypatch):
    monkeypatch.setattr(transcribe, "_MODELS", {("small", "cpu", "int8"): object()})
    assert asyncio.run(server.unload_model()) == {"unloaded": True}
    assert not transcribe._MODELS
    assert asyncio.run(server.unload_model()) == {"unloaded": False}
