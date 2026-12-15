import json
from pathlib import Path
from urllib.parse import quote

from .timefmt import format_time

MAX_FRAME_GAP = 2.5


def plan_frame_times(segments, scenes, tolerance=0.5):
    wanted = [float(s["start"]) for s in segments] + [float(t) for t in scenes]
    wanted.sort()
    planned = []
    for t in wanted:
        if not planned or t - planned[-1] > tolerance:
            planned.append(t)
    return planned


def thin_times(times, limit):
    if limit <= 0:
        return []
    if len(times) <= limit:
        return list(times)
    if limit == 1:
        return [times[0]]
    step = (len(times) - 1) / (limit - 1)
    indexes = sorted({round(i * step) for i in range(limit)})
    return [times[i] for i in indexes]


def nearest_frame(frames, t, max_gap=None):
    if not frames:
        return None
    best = min(frames, key=lambda f: abs(f["time"] - t))
    if max_gap is not None and abs(best["time"] - t) > max_gap:
        return None
    return best


def merge_timeline(segments, scenes, frames, max_gap=MAX_FRAME_GAP):
    events = []
    for seg in segments:
        frame = nearest_frame(frames, float(seg["start"]), max_gap)
        events.append(
            {
                "t": round(float(seg["start"]), 2),
                "end": round(float(seg["end"]), 2),
                "kind": "speech",
                "text": seg["text"],
                "frame": frame["path"] if frame else None,
            }
        )
    for t in scenes:
        frame = nearest_frame(frames, float(t), max_gap)
        events.append(
            {
                "t": round(float(t), 2),
                "kind": "scene",
                "frame": frame["path"] if frame else None,
            }
        )
    order = {"scene": 0, "speech": 1}
    events.sort(key=lambda e: (e["t"], order[e["kind"]]))
    return events


def render_markdown(events):
    lines = []
    for event in events:
        stamp = format_time(event["t"])
        frame = f' — frame: {event["frame"]}' if event.get("frame") else ""
        if event["kind"] == "speech":
            text = event["text"].replace('"', "'")
            lines.append(f'{stamp} — says: "{text}"{frame}')
        else:
            lines.append(f"{stamp} — scene change{frame}")
    return "\n".join(lines)


def dumps_compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def render_report(video_name, duration, language, events, link=None):
    link = link or (lambda path: f"<{path}>")
    speech = [e for e in events if e["kind"] == "speech"]
    scenes = [e for e in events if e["kind"] == "scene"]
    lines = [
        f"# Timeline: {video_name}",
        "",
        f"- Duration: {format_time(duration or 0)}",
        f"- Language: {language or 'n/a'}",
        f"- Speech segments: {len(speech)}",
        f"- Scene changes: {len(scenes)}",
        "",
        "## Timeline",
        "",
    ]
    for event in events:
        stamp = format_time(event["t"])
        if event["kind"] == "speech":
            lines.append(f"- **{stamp}** — {event['text']}")
        else:
            lines.append(f"- **{stamp}** — scene change")
        if event.get("frame"):
            lines.append(f"  ![frame at {stamp}]({link(event['frame'])})")
    if speech:
        lines += ["", "## Transcript", ""]
        lines += [f"[{format_time(e['t'])}] {e['text']}" for e in speech]
    return "\n".join(lines) + "\n"


def relative_link(folder_name):
    def make(path):
        return f"{quote(folder_name)}/{quote(Path(path).name)}"

    return make
