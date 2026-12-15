import argparse
import asyncio
import os
import shutil
import sys
import time
from pathlib import Path

from mcp.server.fastmcp import Context, FastMCP

from . import activity, cache, media, timeline
from . import transcribe as stt
from .cache import log
from .errors import TranscribatorError
from .timefmt import parse_time

mcp = FastMCP(
    "transcribator",
    instructions=(
        "Tools for analysing screen recordings (task and bug-report videos): speech transcript, "
        "key frames and a merged timeline. Start with build_timeline; look at the frame images it "
        "lists with your file-reading tool."
    ),
)


def _make_progress(ctx, operation=None):
    loop = asyncio.get_running_loop() if ctx is not None else None
    state = {"last": 0.0}

    def report(fraction, message=None):
        if operation is not None:
            operation.update(fraction, message)
        if ctx is None:
            return
        now = time.monotonic()
        if fraction < 1.0 and now - state["last"] < 0.5:
            return
        state["last"] = now
        asyncio.run_coroutine_threadsafe(ctx.report_progress(round(fraction * 100, 1), 100, message), loop)

    return report


async def _run(tool, video_path, ctx, work):
    operation = activity.start(tool, Path(str(video_path)).name if video_path else None)
    progress = _make_progress(ctx, operation)
    try:
        result = await asyncio.to_thread(work, progress)
    except BaseException as error:
        operation.finish(str(error) or type(error).__name__)
        raise
    operation.finish()
    return result


def _sub(report, low, high):
    if report is None:
        return None

    def inner(fraction, message=None):
        report(low + (high - low) * min(max(fraction, 0.0), 1.0), message)

    return inner


def _prepare(video_path):
    path = cache.resolve_video(video_path)
    video_hash = cache.file_hash(path)
    cache.remember_video(video_hash, path)
    return path, video_hash


def _frames_for_mode(path, video_hash, mode, interval, threshold, min_gap, max_frames,
                     image_format, max_width, language, model, glossary, progress=None):
    info = media.probe(path)
    if not info["has_video"]:
        raise TranscribatorError(f"'{path.name}' has no video track")
    if mode == "segments":
        result = stt.transcribe_video(path, video_hash, language, model, glossary, _sub(progress, 0.0, 0.7))
        times = [s["start"] for s in result["segments"]]
        meta = {"language": result["language"]}
    elif mode == "scene":
        scenes = media.pick_scenes(media.scene_scores(path, video_hash, progress=_sub(progress, 0.0, 0.7)), threshold, min_gap)
        times = [s["time"] for s in scenes]
        meta = {"scene_scores": {str(s["time"]): s["score"] for s in scenes}}
    elif mode == "interval":
        if interval <= 0:
            raise TranscribatorError("interval must be greater than 0")
        duration = info["duration"] or 0.0
        times = []
        t = 0.0
        while t < max(duration - 0.05, 0.05) and len(times) <= max_frames:
            times.append(t)
            t += interval
        meta = {}
    else:
        raise TranscribatorError("mode must be 'segments', 'scene' or 'interval'")
    truncated = len(times) > max_frames
    times = times[:max_frames]
    low = 0.0 if mode == "interval" else 0.7
    frames = media.grab_frames(path, video_hash, times, max_width, image_format, _sub(progress, low, 1.0))
    return frames, {**meta, "truncated": truncated}


def _export_report(path, report_dir, speech, events):
    target = Path(report_dir).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    frames_name = f"{stem}.timeline_frames"
    frames_dir = target / frames_name
    frames_dir.mkdir(exist_ok=True)
    for event in events:
        if event.get("frame"):
            shutil.copy2(event["frame"], frames_dir / Path(event["frame"]).name)
    report = target / f"{stem}.timeline.md"
    text = timeline.render_report(path.name, speech["duration"], speech["language"], events,
                                  timeline.relative_link(frames_name))
    report.write_text(text, encoding="utf-8")
    return str(report)


@mcp.tool()
async def extract_audio(video_path: str, ctx: Context = None) -> dict:
    """Extract the audio track of a video to a 16 kHz mono WAV file in the cache directory."""

    def work(progress):
        path, video_hash = _prepare(video_path)
        out = media.extract_audio(path, video_hash)
        return {"audio_path": str(out), "duration": round(media.wav_duration(out), 2)}

    return await _run("extract_audio", video_path, ctx, work)


@mcp.tool()
async def transcribe(video_path: str, language: str = "auto", model: str = "small",
                     glossary: str = "", ctx: Context = None) -> dict:
    """Transcribe speech in a video with faster-whisper. Returns segments [{start, end, text}] in seconds.
    glossary is passed to Whisper as the initial prompt (domain terms); empty uses the default from TRANSCRIBATOR_GLOSSARY / TRANSCRIBATOR_GLOSSARY_FILE, if set, otherwise none."""

    def work(progress):
        path, video_hash = _prepare(video_path)
        return stt.transcribe_video(path, video_hash, language, model, glossary, progress)

    return await _run("transcribe", video_path, ctx, work)


@mcp.tool()
async def extract_keyframes(video_path: str, mode: str = "segments", interval: float = 10.0,
                            threshold: float = 0.06, min_gap: float = 1.0, max_frames: int = 200,
                            image_format: str = "jpg", max_width: int = 1280, language: str = "auto",
                            model: str = "small", glossary: str = "", ctx: Context = None) -> dict:
    """Save frames as image files and return their timestamps.
    mode='segments': one frame at the start of each speech segment (uses the transcript).
    mode='scene': frames where the picture changes abruptly (threshold = mean frame difference 0..1, min_gap seconds apart).
    mode='interval': one frame every `interval` seconds."""

    def work(progress):
        path, video_hash = _prepare(video_path)
        frames, meta = _frames_for_mode(path, video_hash, mode, interval, threshold, min_gap,
                                        max_frames, image_format, max_width, language, model, glossary, progress)
        return {"mode": mode, "count": len(frames), "frames": frames, **meta}

    return await _run("extract_keyframes", video_path, ctx, work)


@mcp.tool()
async def build_timeline(video_path: str, language: str = "auto", model: str = "small",
                         glossary: str = "", scene_threshold: float = 0.06, min_scene_gap: float = 1.0,
                         max_frames: int = 200, output: str = "markdown", report_dir: str = "",
                         ctx: Context = None) -> dict:
    """Main tool: merge speech segments, scene-change markers and the nearest frame into one ordered timeline.
    Returns markdown lines like `0:42 — says: "..." — frame: <path>`; view the frame files to see the screen.
    output='markdown' (default), 'json' (events only) or 'both'. The full JSON is always saved to timeline_json,
    and a Markdown report with embedded frames to report_path. If report_dir is set, a self-contained copy
    (<name>.timeline.md plus a frames folder with relative links) is also written there as exported_report."""

    def work(progress):
        path, video_hash = _prepare(video_path)
        info = media.probe(path)
        if not info["has_video"]:
            raise TranscribatorError(f"'{path.name}' has no video track")
        audio_available = True
        try:
            speech = stt.transcribe_video(path, video_hash, language, model, glossary, _sub(progress, 0.0, 0.6))
        except media.NoAudioError:
            audio_available = False
            log("No audio track: building the timeline from visual changes only")
            speech = {"language": None, "duration": round(info["duration"] or 0.0, 2), "segments": []}
        scenes = media.pick_scenes(media.scene_scores(path, video_hash, progress=_sub(progress, 0.6, 0.85)), scene_threshold, min_scene_gap)
        scene_times = [s["time"] for s in scenes]
        planned = timeline.plan_frame_times(speech["segments"], scene_times)
        truncated = len(planned) > max_frames
        frames = media.grab_frames(path, video_hash, timeline.thin_times(planned, max_frames),
                                  progress=_sub(progress, 0.85, 1.0))
        events = timeline.merge_timeline(speech["segments"], scene_times, frames)
        key = cache.params_key(language=language, model=model, glossary=stt.effective_prompt(glossary),
                               threshold=scene_threshold, gap=min_scene_gap, max_frames=max_frames)
        json_path = cache.json_cache_path(video_hash, "timeline", key)
        full = {"video": str(path), "duration": speech["duration"], "language": speech["language"],
                "events": events}
        cache.save_json(json_path, full)
        report_path = json_path.with_suffix(".md")
        report_text = timeline.render_report(path.name, speech["duration"], speech["language"], events)
        report_path.write_text(report_text, encoding="utf-8")
        result = {
            "video": str(path),
            "duration": speech["duration"],
            "language": speech["language"],
            "speech_segments": len(speech["segments"]),
            "scene_changes": len(scenes),
            "frames": len(frames),
            "truncated_frames": truncated,
            "timeline_json": str(json_path),
            "has_audio": audio_available,
            "report_path": str(report_path),
        }
        if report_dir and report_dir.strip():
            result["exported_report"] = _export_report(path, report_dir, speech, events)
        if output in ("markdown", "both"):
            result["markdown"] = timeline.render_markdown(events)
        if output in ("json", "both"):
            result["events"] = events
        return result

    return await _run("build_timeline", video_path, ctx, work)


@mcp.tool()
async def cut_clip(video_path: str, start: str, end: str, kind: str = "audio", ctx: Context = None) -> dict:
    """Cut a clip between start and end (seconds, MM:SS or HH:MM:SS). kind='audio' gives a 16 kHz mono WAV,
    kind='video' gives an H.264/AAC MP4. Returns the file path."""

    def work(progress):
        path, video_hash = _prepare(video_path)
        out = media.cut_clip(path, video_hash, parse_time(start), parse_time(end), kind)
        return {"clip_path": str(out), "kind": kind}

    return await _run("cut_clip", video_path, ctx, work)


@mcp.tool()
async def unload_model() -> dict:
    """Free the Whisper model from memory now. It is reloaded automatically on the next transcription."""
    unloaded = await asyncio.to_thread(stt.unload_models)
    return {"unloaded": unloaded}


def main():
    for stream in (sys.stderr,):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(prog="transcribator-mcp")
    parser.add_argument("--panel", action="store_true", help="start the local control panel (same as TRANSCRIBATOR_PANEL=1)")
    parser.add_argument("--download-model", metavar="NAME", help="download a Whisper model into the cache and exit")
    args = parser.parse_args()
    if args.download_model:
        stt.load_model(args.download_model)
        log("Model ready")
        return
    log(f"Starting MCP server; cache dir: {cache.cache_root()}")
    if args.panel or os.environ.get("TRANSCRIBATOR_PANEL", "").strip().lower() in ("1", "true", "yes"):
        from . import panel

        panel.start()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
