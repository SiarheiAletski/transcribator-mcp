import asyncio
import os
import sys
from pathlib import Path

from transcribator_mcp import cache, media, server, timeline, transcribe


class FakeCtx:
    def __init__(self):
        self.calls = []

    async def report_progress(self, progress, total=None, message=None):
        self.calls.append((progress, total, message))


def test_build_timeline_reports_monotonic_progress_to_100(sample_video, monkeypatch):
    def fake(path, video_hash, language, model, glossary, progress=None):
        for i in range(1, 6):
            progress(i / 5, f"Transcribing {i}")
        return {"language": "en", "duration": 6.0, "segments": [{"start": 0.5, "end": 1.5, "text": "first"}]}

    monkeypatch.setattr(transcribe, "transcribe_video", fake)
    monkeypatch.setattr(server.time, "monotonic", lambda: next(counter))
    counter = iter(x * 1.0 for x in range(10_000))
    ctx = FakeCtx()
    asyncio.run(server.build_timeline(str(sample_video), ctx=ctx))
    values = [c[0] for c in ctx.calls]
    assert values == sorted(values) and values[-1] == 100.0
    assert all(c[1] == 100 for c in ctx.calls)
    assert any("Transcribing" in (c[2] or "") for c in ctx.calls)
    assert any("Grabbing frame" in (c[2] or "") for c in ctx.calls)


def test_progress_is_throttled(monkeypatch):
    ctx = FakeCtx()

    async def run():
        report = server._make_progress(ctx)
        for i in range(100):
            report(i / 1000, "x")
        report(1.0, "done")
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert len(ctx.calls) <= 3 and ctx.calls[-1][0] == 100.0


def test_run_whisper_reports_progress(monkeypatch):
    class Seg:
        def __init__(self, start, end, text):
            self.start, self.end, self.text = start, end, text

    class Model:
        def transcribe(self, audio, **kwargs):
            return iter([Seg(0.0, 10.0, "a"), Seg(10.0, 30.0, "b")]), type("I", (), {"language": "en"})()

    monkeypatch.setattr(transcribe.media, "wav_duration", lambda p: 60.0)
    monkeypatch.setattr(transcribe.media, "read_wav_chunk", lambda p, s, n: [0.0] * 160)
    seen = []
    transcribe.run_whisper(Model(), "x.wav", "auto", "", lambda f, m=None: seen.append((f, m)))
    assert [round(f, 2) for f, _ in seen] == [round(10 / 60, 2), 0.5]


def test_stdio_client_receives_progress_notifications(tmp_path, sample_video):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    received = []

    async def on_progress(progress, total, message):
        received.append((progress, total, message))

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
                await session.call_tool(
                    "extract_keyframes", {"video_path": str(sample_video), "mode": "scene"},
                    progress_callback=on_progress,
                )

    asyncio.run(asyncio.wait_for(run(), 60))
    assert received and received[-1][0] == 100.0 and received[-1][1] == 100


def _events():
    return [
        {"t": 0.5, "end": 3.0, "kind": "speech", "text": "Open options", "frame": "/tmp/my frames/t000000.50.jpg"},
        {"t": 20.0, "kind": "scene", "frame": "/tmp/my frames/t000020.00.jpg"},
        {"t": 42.0, "end": 45.0, "kind": "speech", "text": "Click Save", "frame": None},
    ]


def test_render_report_structure():
    text = timeline.render_report("bug.mp4", 125.0, "en", _events())
    assert text.startswith("# Timeline: bug.mp4")
    assert "- Duration: 2:05" in text and "- Speech segments: 2" in text and "- Scene changes: 1" in text
    assert "- **0:00** — Open options" in text and "- **0:20** — scene change" in text
    assert "![frame at 0:00](</tmp/my frames/t000000.50.jpg>)" in text
    assert "## Transcript" in text and "[0:42] Click Save" in text


def test_relative_links_are_url_quoted():
    link = timeline.relative_link("my video.timeline_frames")
    assert link("/x/y/t000001.00.jpg") == "my%20video.timeline_frames/t000001.00.jpg"


def test_build_timeline_saves_and_exports_report(sample_video, tmp_path, monkeypatch):
    def fake(path, video_hash, language, model, glossary, progress=None):
        return {"language": "en", "duration": 6.0,
                "segments": [{"start": 0.5, "end": 1.5, "text": "первый"}, {"start": 3.0, "end": 4.0, "text": "второй"}]}

    monkeypatch.setattr(transcribe, "transcribe_video", fake)
    out = tmp_path / "отчёт для бага"
    result = asyncio.run(server.build_timeline(str(sample_video), report_dir=str(out)))
    cached = Path(result["report_path"])
    assert cached.exists() and "первый" in cached.read_text(encoding="utf-8")
    exported = Path(result["exported_report"])
    assert exported == out / "sample.timeline.md"
    text = exported.read_text(encoding="utf-8")
    assert "sample.timeline_frames/" in text and str(cache.cache_root()) not in text
    frames = list((out / "sample.timeline_frames").glob("*.jpg"))
    assert frames and all(f.stat().st_size > 0 for f in frames)
    assert "report_dir" not in result and "exported_report" in result


def test_no_export_without_report_dir(sample_video, monkeypatch):
    monkeypatch.setattr(transcribe, "transcribe_video",
                        lambda *a, **k: {"language": "en", "duration": 6.0, "segments": []})
    result = asyncio.run(server.build_timeline(str(sample_video)))
    assert "exported_report" not in result and Path(result["report_path"]).exists()
