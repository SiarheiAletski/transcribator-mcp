import re

from .errors import TranscribatorError


def format_time(seconds):
    total = int(max(0.0, seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def parse_time(value):
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        raise TranscribatorError("Empty time value")
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    parts = text.split(":")
    if len(parts) not in (2, 3) or not all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts):
        raise TranscribatorError(f"Cannot parse time '{value}': use seconds, MM:SS or HH:MM:SS(.ms)")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds
