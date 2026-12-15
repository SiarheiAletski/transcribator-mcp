import hashlib
import json
import os
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from platformdirs import user_cache_dir

from .errors import TranscribatorError

_HASH_MEMO = {}
_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


@contextmanager
def locked(*key):
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(key, threading.Lock())
    with lock:
        yield


def tmp_path(path):
    path = Path(path)
    return path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")


def log(message):
    print(f"[transcribator-mcp] {message}", file=sys.stderr, flush=True)


def cache_root():
    override = os.environ.get("TRANSCRIBATOR_CACHE")
    root = Path(override).expanduser() if override else Path(user_cache_dir("transcribator-mcp", appauthor=False))
    root.mkdir(parents=True, exist_ok=True)
    return root


def subdir(*parts):
    path = cache_root().joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_video(video_path):
    if not video_path or not str(video_path).strip():
        raise TranscribatorError("video_path is empty")
    path = Path(str(video_path)).expanduser()
    if not path.exists():
        raise TranscribatorError(f"File not found: {path}")
    if not path.is_file():
        raise TranscribatorError(f"Not a regular file: {path}")
    return path.resolve()


def file_hash(path):
    path = Path(path)
    stat = path.stat()
    memo_key = (str(path), stat.st_size, stat.st_mtime_ns)
    cached = _HASH_MEMO.get(memo_key)
    if cached:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    result = digest.hexdigest()
    _HASH_MEMO[memo_key] = result
    return result


def params_key(**params):
    payload = json.dumps(params, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def video_dir(video_hash):
    return subdir("videos", video_hash[:20])


def json_cache_path(video_hash, name, key):
    return video_dir(video_hash) / f"{name}-{key}.json"


def load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_json(path, data):
    path = Path(path)
    tmp = tmp_path(path)
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def dir_size(path):
    path = Path(path)
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    seen = set()
    for item in path.rglob("*"):
        try:
            if not item.is_file():
                continue
            real = item.resolve()
            if real in seen:
                continue
            seen.add(real)
            total += real.stat().st_size
        except OSError:
            pass
    return total


def remember_video(video_hash, path):
    meta = video_dir(video_hash) / "meta.json"
    previous = load_json(meta) or {}
    path = str(path)
    if previous.get("path") == path and time.time() - previous.get("last_used", 0) < 60:
        return
    save_json(meta, {"path": path, "name": Path(path).name, "last_used": time.time()})
