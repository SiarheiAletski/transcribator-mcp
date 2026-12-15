import asyncio
import threading
import time

import pytest

from transcribator_mcp import activity, panel, server, transcribe


@pytest.fixture(autouse=True)
def clean_activity():
    with activity._LOCK:
        activity._ACTIVE.clear()
        activity._RECENT.clear()


def test_operation_lifecycle_and_eta(monkeypatch):
    op = activity.start("transcribe", "a.mp4")
    snap = activity.snapshot()
    assert snap["active"][0]["tool"] == "transcribe" and snap["active"][0]["percent"] == 0.0
    assert snap["active"][0]["eta"] is None
    op.update(0.5, "Half way")
    op.update(0.2, "ignored lower value")
    entry = activity.snapshot()["active"][0]
    assert entry["percent"] == 50.0 and entry["message"] == "ignored lower value"
    assert entry["eta"] is not None
    op.finish()
    snap = activity.snapshot()
    assert snap["active"] == [] and snap["recent"][0]["video"] == "a.mp4" and snap["recent"][0]["error"] is None


def test_recent_history_is_bounded_and_newest_first():
    for i in range(15):
        activity.start("cut_clip", f"{i}.mp4").finish()
    recent = activity.snapshot()["recent"]
    assert len(recent) == 10 and recent[0]["video"] == "14.mp4"


def test_tool_registers_progress_and_records_failure(sample_video, monkeypatch):
    seen = []

    def fake(path, video_hash, language, model, glossary, progress=None):
        progress(0.4, "Transcribing 40s of 100s")
        seen.append(activity.snapshot()["active"][0])
        raise RuntimeError("boom")

    monkeypatch.setattr(transcribe, "transcribe_video", fake)
    with pytest.raises(RuntimeError):
        asyncio.run(server.transcribe(str(sample_video)))
    assert seen[0]["tool"] == "transcribe" and seen[0]["percent"] == 40.0 and seen[0]["video"] == "sample.mp4"
    snap = activity.snapshot()
    assert snap["active"] == [] and snap["recent"][0]["error"] == "boom"


def test_panel_status_includes_activity(sample_video):
    op = activity.start("build_timeline", "x.mp4")
    op.update(0.25, "Scanning for visual changes")
    status = panel.collect_status()
    assert status["activity"]["active"][0]["message"] == "Scanning for visual changes"
    op.finish()
    assert panel.collect_status()["activity"]["recent"][0]["tool"] == "build_timeline"


def test_activity_visible_while_tool_is_running(sample_video, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def slow(path, video_hash, language, model, glossary, progress=None):
        progress(0.1, "working")
        started.set()
        release.wait(5)
        return {"language": "en", "duration": 6.0, "segments": []}

    monkeypatch.setattr(transcribe, "transcribe_video", slow)

    async def run():
        task = asyncio.create_task(server.transcribe(str(sample_video)))
        await asyncio.get_running_loop().run_in_executor(None, started.wait, 5)
        during = activity.snapshot()["active"]
        release.set()
        await task
        return during

    during = asyncio.run(run())
    assert len(during) == 1 and during[0]["percent"] == 10.0
    assert activity.snapshot()["active"] == []
