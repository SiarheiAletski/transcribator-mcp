import gc
import os
import threading
import time
from pathlib import Path

import psutil

from . import cache, media
from .cache import log
from .errors import TranscribatorError

CHUNK_SECONDS = 600.0
CHUNK_OVERLAP_SECONDS = 15.0
CHUNK_THRESHOLD_SECONDS = 900.0
PROMPT_TAIL_CHARS = 200
PROMPT_WARN_CHARS = 600

_MODELS = {}
_STATE_LOCK = threading.Lock()
_STATE = {"timer": None, "busy": 0, "generation": 0, "unload_at": None}
_RUN_LOCK = threading.Lock()
DEFAULT_IDLE_SECONDS = 300.0
MODEL_INT8_GB = {
    "tiny": 0.3, "tiny.en": 0.3, "base": 0.4, "base.en": 0.4,
    "small": 0.9, "small.en": 0.9, "medium": 1.5, "medium.en": 1.5,
    "large-v1": 3.0, "large-v2": 3.0, "large-v3": 3.0, "large": 3.0,
    "large-v3-turbo": 1.6, "turbo": 1.6,
}
COMPUTE_FACTOR = {"int8": 1.0, "int8_float16": 1.0, "int8_float32": 1.0, "int16": 2.0, "float16": 2.0, "bfloat16": 2.0, "float32": 4.0}
MEMORY_MARGIN = 1.3
GB = 1024 ** 3


def idle_seconds():
    raw = os.environ.get("TRANSCRIBATOR_MODEL_IDLE_SECONDS")
    if raw is None or not raw.strip():
        return DEFAULT_IDLE_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_IDLE_SECONDS


def unload_models(generation=None):
    with _STATE_LOCK:
        if generation is not None and generation != _STATE["generation"]:
            return False
        if _STATE["busy"]:
            _schedule_unload_locked()
            return False
        had = bool(_MODELS)
        _MODELS.clear()
        _STATE["timer"] = None
        _STATE["unload_at"] = None
    if had:
        gc.collect()
        log("Whisper model unloaded from memory")
    return had


def _schedule_unload_locked():
    timer = _STATE["timer"]
    if timer is not None:
        timer.cancel()
    _STATE["generation"] += 1
    timer = threading.Timer(idle_seconds(), unload_models, args=(_STATE["generation"],))
    timer.daemon = True
    _STATE["timer"] = timer
    _STATE["unload_at"] = time.time() + idle_seconds()
    timer.start()


def _begin_use():
    with _STATE_LOCK:
        _STATE["busy"] += 1
        _STATE["generation"] += 1
        timer = _STATE["timer"]
        if timer is not None:
            timer.cancel()
            _STATE["timer"] = None
        _STATE["unload_at"] = None


def _end_use():
    with _STATE_LOCK:
        _STATE["busy"] -= 1
        if not _STATE["busy"] and _MODELS:
            _schedule_unload_locked()


def status():
    with _STATE_LOCK:
        loaded = [
            {"name": n, "device": d, "compute_type": c, "estimated_bytes": estimate_model_bytes(n, c)}
            for n, d, c in _MODELS
        ]
        return {"loaded": loaded, "busy": _STATE["busy"] > 0, "unload_at": _STATE["unload_at"],
                "idle_seconds": idle_seconds()}


def device_settings():
    device = os.environ.get("TRANSCRIBATOR_DEVICE", "cpu")
    compute = os.environ.get("TRANSCRIBATOR_COMPUTE_TYPE")
    if not compute:
        compute = "int8" if device == "cpu" else "float16"
    return device, compute


def model_dir():
    return cache.subdir("models")


def estimate_model_bytes(name, compute):
    base = MODEL_INT8_GB.get(name)
    if base is None:
        return None
    return int(base * COMPUTE_FACTOR.get(compute, 1.0) * GB)


def check_memory(name, device, compute):
    if os.environ.get("TRANSCRIBATOR_SKIP_MEMORY_CHECK", "").strip().lower() in ("1", "true", "yes"):
        return
    if device != "cpu":
        return
    needed = estimate_model_bytes(name, compute)
    if needed is None:
        return
    freed = sum(estimate_model_bytes(n, c) or 0 for n, _, c in _MODELS)
    available = psutil.virtual_memory().available + freed
    if needed * MEMORY_MARGIN > available:
        raise TranscribatorError(
            f"Not enough free memory for Whisper model '{name}' ({compute}): needs about "
            f"{needed / GB:.1f} GB (+{int((MEMORY_MARGIN - 1) * 100)}% margin), available about {available / GB:.1f} GB. "
            f"Close other applications, use a smaller model, or set TRANSCRIBATOR_SKIP_MEMORY_CHECK=1 to try anyway."
        )


def load_model(name):
    device, compute = device_settings()
    key = (name, device, compute)
    with cache.locked("model", *key):
        if key not in _MODELS:
            from faster_whisper import WhisperModel

            check_memory(name, device, compute)
            _MODELS.clear()

            log(f"Loading Whisper model '{name}' ({device}, {compute}); the first run downloads it")
            try:
                _MODELS[key] = WhisperModel(
                    name, device=device, compute_type=compute, download_root=str(model_dir())
                )
            except Exception as error:
                raise TranscribatorError(f"Cannot load Whisper model '{name}': {error}") from error
        return _MODELS[key]


def default_glossary():
    inline = os.environ.get("TRANSCRIBATOR_GLOSSARY", "").strip()
    if inline:
        return inline
    file_path = os.environ.get("TRANSCRIBATOR_GLOSSARY_FILE", "").strip()
    if file_path:
        path = Path(file_path).expanduser()
        if not path.is_absolute():
            raise TranscribatorError(f"TRANSCRIBATOR_GLOSSARY_FILE must be an absolute path, got '{file_path}'")
        try:
            return path.read_text(encoding="utf-8-sig").strip()
        except OSError as error:
            raise TranscribatorError(f"Cannot read TRANSCRIBATOR_GLOSSARY_FILE '{file_path}': {error}") from error
    return ""


def effective_prompt(glossary):
    text = (glossary or "").strip()
    return text if text else default_glossary()


def run_whisper(model, wav_path, language, prompt, progress=None):
    duration = media.wav_duration(wav_path)
    segments = []
    detected = None
    if len(prompt) > PROMPT_WARN_CHARS:
        log(f"Glossary is {len(prompt)} characters long; Whisper keeps only the last ~224 tokens of the prompt, so earlier terms are ignored")
    lang = None if language in (None, "", "auto") else language
    position = 0.0
    while position < duration:
        if (position == 0.0 and duration <= CHUNK_THRESHOLD_SECONDS) or duration - position <= CHUNK_SECONDS + CHUNK_OVERLAP_SECONDS:
            window_end, keep_before = duration, None
        else:
            window_end, keep_before = position + CHUNK_SECONDS + CHUNK_OVERLAP_SECONDS, position + CHUNK_SECONDS
        audio = media.read_wav_chunk(wav_path, position, window_end - position)
        tail = " ".join(s["text"] for s in segments[-3:])[-PROMPT_TAIL_CHARS:]
        kept = []
        try:
            iterator, info = model.transcribe(
                audio,
                language=lang or detected,
                initial_prompt=f"{tail} {prompt}".strip() or None,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
                beam_size=5,
            )
            detected = detected or info.language
            for seg in iterator:
                text = seg.text.strip()
                start = position + seg.start
                if not text or (keep_before is not None and start >= keep_before):
                    continue
                kept.append({"start": round(start, 2), "end": round(position + seg.end, 2), "text": text})
                if progress and duration:
                    progress(min((position + seg.end) / duration, 1.0), f"Transcribing {position + seg.end:.0f}s of {duration:.0f}s")
        except ValueError as error:
            raise TranscribatorError(f"Whisper rejected the request (check the language code '{language}'): {error}") from error
        segments.extend(kept)
        log(f"Transcribed {min(window_end, duration):.0f}s of {duration:.0f}s")
        if keep_before is None:
            break
        position = max(keep_before, kept[-1]["end"]) if kept else keep_before
    return {"language": detected, "duration": round(duration, 2), "segments": segments}


def transcribe_video(path, video_hash, language="auto", model="small", glossary="", progress=None):
    prompt = effective_prompt(glossary)
    key = cache.params_key(language=language or "auto", model=model, prompt=prompt, vad=True)
    cache_path = cache.json_cache_path(video_hash, "transcript", key)
    with cache.locked("transcript", video_hash, key):
        cached = cache.load_json(cache_path)
        if cached is not None:
            log("Transcript served from cache")
            return cached
        wav_path = media.extract_audio(path, video_hash)
        with _RUN_LOCK:
            _begin_use()
            try:
                if progress:
                    progress(0.0, f"Loading Whisper model '{model}'")
                result = run_whisper(load_model(model), wav_path, language, prompt, progress)
            finally:
                _end_use()
        cache.save_json(cache_path, result)
        return result
