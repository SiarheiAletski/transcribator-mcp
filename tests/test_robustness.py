import asyncio
import shutil
import sys
import wave
from pathlib import Path

import pytest

from transcribator_mcp import cache, media, transcribe
from transcribator_mcp.errors import TranscribatorError


def test_corrupt_cached_audio_is_rebuilt(sample_video):
    path = cache.resolve_video(sample_video)
    video_hash = cache.file_hash(path)
    out = media.extract_audio(path, video_hash)
    out.write_bytes(b"")
    again = media.extract_audio(path, video_hash)
    with wave.open(str(again), "rb") as wav:
        assert wav.getnframes() > 0


def test_corrupt_cached_frame_is_regrabbed(sample_video):
    path = cache.resolve_video(sample_video)
    video_hash = cache.file_hash(path)
    frame = media.grab_frames(path, video_hash, [1.0])[0]["path"]
    Path(frame).write_bytes(b"not an image")
    media.grab_frames(path, video_hash, [1.0])
    assert media.valid_image(frame)


def test_corrupt_cached_clip_is_recut(sample_video):
    path = cache.resolve_video(sample_video)
    video_hash = cache.file_hash(path)
    clip = media.cut_clip(path, video_hash, 1.0, 3.0, "audio")
    clip.write_bytes(b"")
    again = media.cut_clip(path, video_hash, 1.0, 3.0, "audio")
    assert media.valid_wav(again)


def test_only_latest_model_stays_loaded(monkeypatch):
    import types

    created = []

    class Fake:
        def __init__(self, name, **kwargs):
            created.append(name)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Fake))
    monkeypatch.setattr(transcribe, "_MODELS", {})
    transcribe.load_model("small")
    transcribe.load_model("medium")
    assert len(transcribe._MODELS) == 1
    transcribe.load_model("small")
    assert created == ["small", "medium", "small"]


def test_invalid_language_gives_clear_error(monkeypatch):
    class Model:
        def transcribe(self, audio, **kwargs):
            raise ValueError("is not a valid language code")

    monkeypatch.setattr(transcribe.media, "wav_duration", lambda p: 10.0)
    monkeypatch.setattr(transcribe.media, "read_wav_chunk", lambda p, s, n: [0.0] * 160)
    with pytest.raises(TranscribatorError, match="language code 'russian'"):
        transcribe.run_whisper(Model(), "x.wav", "russian", "g")


def test_unicode_path_with_spaces(sample_video, tmp_path):
    target = tmp_path / "Видео для теста №1.mp4"
    shutil.copy(sample_video, target)
    path = cache.resolve_video(str(target))
    video_hash = cache.file_hash(path)
    assert media.valid_wav(media.extract_audio(path, video_hash))
    assert media.grab_frames(path, video_hash, [0.5])[0]["path"]
    assert media.valid_video(media.cut_clip(path, video_hash, 1.0, 3.0, "video"))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="system ffmpeg not installed")
def test_ffmpeg_fallback_when_pyav_fails(sample_video, monkeypatch):
    monkeypatch.setattr(media, "find_ffmpeg", lambda: shutil.which("ffmpeg"))

    def boom(*args, **kwargs):
        raise OSError("simulated PyAV failure")

    monkeypatch.setattr(media, "_write_wav_pyav", boom)
    monkeypatch.setattr(media, "_grab_pyav", boom)
    monkeypatch.setattr(media, "_cut_video_pyav", boom)
    monkeypatch.setattr(media, "_scene_scores_pyav", boom)
    path = cache.resolve_video(sample_video)
    video_hash = cache.file_hash(path)
    assert media.valid_wav(media.extract_audio(path, video_hash))
    frames = media.grab_frames(path, video_hash, [0.5, 3.0])
    assert all(media.valid_image(f["path"]) for f in frames)
    scores = media.scene_scores(path, video_hash)
    assert len(media.pick_scenes(scores)) == 2
    assert media.valid_video(media.cut_clip(path, video_hash, 1.0, 3.0, "video"))


def test_no_ffmpeg_and_pyav_failure_gives_clear_error(sample_video, monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("simulated PyAV failure")

    monkeypatch.setattr(media, "_grab_pyav", boom)
    path = cache.resolve_video(sample_video)
    with pytest.raises(TranscribatorError, match="no system ffmpeg"):
        media.grab_frames(path, cache.file_hash(path), [1.0])


def test_stdio_server_lists_tools_and_reports_errors(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "transcribator_mcp.server"],
            env={"TRANSCRIBATOR_CACHE": str(tmp_path / "cache"), "PYTHONPATH": str(Path(__file__).parent.parent / "src"),
                 "PATH": __import__("os").environ.get("PATH", "")},
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                names = {t.name for t in (await session.list_tools()).tools}
                result = await session.call_tool("extract_audio", {"video_path": str(tmp_path / "нет.mp4")})
                return names, result

    names, result = asyncio.run(asyncio.wait_for(run(), 60))
    assert names == {"extract_audio", "transcribe", "extract_keyframes", "build_timeline", "cut_clip", "unload_model"}
    assert result.isError and "File not found" in result.content[0].text


def test_model_unloads_after_idle(monkeypatch):
    import time
    import types

    class Fake:
        def __init__(self, name, **kwargs):
            pass

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Fake))
    monkeypatch.setattr(transcribe, "_MODELS", {})
    monkeypatch.setenv("TRANSCRIBATOR_MODEL_IDLE_SECONDS", "0.2")
    transcribe._begin_use()
    transcribe.load_model("small")
    transcribe._end_use()
    assert transcribe._MODELS
    time.sleep(0.6)
    assert not transcribe._MODELS


def test_new_use_cancels_pending_unload(monkeypatch):
    import time
    import types

    class Fake:
        def __init__(self, name, **kwargs):
            pass

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Fake))
    monkeypatch.setattr(transcribe, "_MODELS", {})
    monkeypatch.setenv("TRANSCRIBATOR_MODEL_IDLE_SECONDS", "0.3")
    transcribe._begin_use()
    transcribe.load_model("small")
    transcribe._end_use()
    time.sleep(0.15)
    transcribe._begin_use()
    time.sleep(0.5)
    assert transcribe._MODELS
    transcribe._end_use()
    time.sleep(0.6)
    assert not transcribe._MODELS


def test_idle_seconds_parsing(monkeypatch):
    monkeypatch.delenv("TRANSCRIBATOR_MODEL_IDLE_SECONDS", raising=False)
    assert transcribe.idle_seconds() == 300.0
    monkeypatch.setenv("TRANSCRIBATOR_MODEL_IDLE_SECONDS", "0")
    assert transcribe.idle_seconds() == 0.0
    monkeypatch.setenv("TRANSCRIBATOR_MODEL_IDLE_SECONDS", "abc")
    assert transcribe.idle_seconds() == 300.0


def test_stale_timer_generation_is_ignored(monkeypatch):
    monkeypatch.setattr(transcribe, "_MODELS", {("small", "cpu", "int8"): object()})
    stale = transcribe._STATE["generation"]
    transcribe._begin_use()
    transcribe._end_use()
    assert transcribe.unload_models(stale) is False
    assert transcribe._MODELS
    transcribe._STATE["timer"].cancel()
    assert transcribe.unload_models(transcribe._STATE["generation"]) is True


def test_parallel_identical_transcriptions_run_once(sample_video, monkeypatch):
    import threading
    import time

    calls = []

    def fake_run(model, wav_path, language, prompt, progress=None):
        calls.append(1)
        time.sleep(0.3)
        return {"language": "en", "duration": 6.0, "segments": []}

    monkeypatch.setattr(transcribe, "run_whisper", fake_run)
    monkeypatch.setattr(transcribe, "load_model", lambda name: object())
    path = cache.resolve_video(sample_video)
    video_hash = cache.file_hash(path)
    threads = [threading.Thread(target=transcribe.transcribe_video, args=(path, video_hash, "auto", "small", "")) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1


def test_different_models_do_not_run_concurrently(sample_video, monkeypatch):
    import threading
    import time

    active = []
    peak = []

    def fake_run(model, wav_path, language, prompt, progress=None):
        active.append(1)
        peak.append(len(active))
        time.sleep(0.2)
        active.pop()
        return {"language": "en", "duration": 6.0, "segments": []}

    monkeypatch.setattr(transcribe, "run_whisper", fake_run)
    monkeypatch.setattr(transcribe, "load_model", lambda name: object())
    path = cache.resolve_video(sample_video)
    video_hash = cache.file_hash(path)
    threads = [threading.Thread(target=transcribe.transcribe_video, args=(path, video_hash, "auto", m, "")) for m in ("small", "medium")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max(peak) == 1


def test_build_timeline_without_audio(silent_video):
    from transcribator_mcp import server

    result = asyncio.run(server.build_timeline(str(silent_video), output="both"))
    assert result["has_audio"] is False
    assert result["speech_segments"] == 0
    assert result["scene_changes"] == 2
    assert "scene change" in result["markdown"]


def _fake_whisper(monkeypatch):
    import types

    class Fake:
        def __init__(self, name, **kwargs):
            pass

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Fake))
    monkeypatch.setattr(transcribe, "_MODELS", {})


def _set_available(monkeypatch, gb):
    import types

    monkeypatch.setattr(transcribe.psutil, "virtual_memory", lambda: types.SimpleNamespace(available=int(gb * transcribe.GB)))


def test_memory_check_blocks_model_that_does_not_fit(monkeypatch):
    _fake_whisper(monkeypatch)
    monkeypatch.delenv("TRANSCRIBATOR_SKIP_MEMORY_CHECK", raising=False)
    monkeypatch.delenv("TRANSCRIBATOR_DEVICE", raising=False)
    _set_available(monkeypatch, 1.0)
    with pytest.raises(TranscribatorError, match="Not enough free memory.*'medium'"):
        transcribe.load_model("medium")
    assert not transcribe._MODELS


def test_memory_check_allows_model_that_fits(monkeypatch):
    _fake_whisper(monkeypatch)
    monkeypatch.delenv("TRANSCRIBATOR_SKIP_MEMORY_CHECK", raising=False)
    _set_available(monkeypatch, 8.0)
    assert transcribe.load_model("medium") is not None


def test_memory_check_counts_memory_of_model_being_replaced(monkeypatch):
    _fake_whisper(monkeypatch)
    monkeypatch.delenv("TRANSCRIBATOR_SKIP_MEMORY_CHECK", raising=False)
    monkeypatch.delenv("TRANSCRIBATOR_DEVICE", raising=False)
    monkeypatch.delenv("TRANSCRIBATOR_COMPUTE_TYPE", raising=False)
    _set_available(monkeypatch, 2.0)
    transcribe.load_model("small")
    _set_available(monkeypatch, 1.2)
    transcribe.load_model("medium")
    assert list(transcribe._MODELS)[0][0] == "medium"


def test_memory_check_can_be_skipped_and_ignores_unknown_models(monkeypatch):
    _fake_whisper(monkeypatch)
    _set_available(monkeypatch, 0.1)
    monkeypatch.setenv("TRANSCRIBATOR_SKIP_MEMORY_CHECK", "1")
    assert transcribe.load_model("large-v3") is not None
    monkeypatch.delenv("TRANSCRIBATOR_SKIP_MEMORY_CHECK")
    assert transcribe.load_model("someone/custom-model") is not None
