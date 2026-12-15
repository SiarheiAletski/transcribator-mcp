import os

from . import cache, media
from .cache import log
from .errors import TranscribatorError

DEFAULT_GLOSSARY = "SMPTE, PGStudio, Workspace, Control Panel, LPM, Source Panel, timecode, drop frame"
CHUNK_SECONDS = 600.0
CHUNK_OVERLAP_SECONDS = 15.0
CHUNK_THRESHOLD_SECONDS = 900.0
PROMPT_TAIL_CHARS = 200

_MODELS = {}


def device_settings():
    device = os.environ.get("TRANSCRIBATOR_DEVICE", "cpu")
    compute = os.environ.get("TRANSCRIBATOR_COMPUTE_TYPE")
    if not compute:
        compute = "int8" if device == "cpu" else "float16"
    return device, compute


def model_dir():
    return cache.subdir("models")


def load_model(name):
    device, compute = device_settings()
    key = (name, device, compute)
    with cache.locked("model", *key):
        if key not in _MODELS:
            from faster_whisper import WhisperModel

            _MODELS.clear()

            log(f"Loading Whisper model '{name}' ({device}, {compute}); the first run downloads it")
            try:
                _MODELS[key] = WhisperModel(
                    name, device=device, compute_type=compute, download_root=str(model_dir())
                )
            except Exception as error:
                raise TranscribatorError(f"Cannot load Whisper model '{name}': {error}") from error
        return _MODELS[key]


def effective_prompt(glossary):
    text = (glossary or "").strip()
    return text if text else DEFAULT_GLOSSARY


def run_whisper(model, wav_path, language, prompt):
    duration = media.wav_duration(wav_path)
    segments = []
    detected = None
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
                initial_prompt=f"{prompt} {tail}".strip() if tail else prompt,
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
        except ValueError as error:
            raise TranscribatorError(f"Whisper rejected the request (check the language code '{language}'): {error}") from error
        segments.extend(kept)
        log(f"Transcribed {min(window_end, duration):.0f}s of {duration:.0f}s")
        if keep_before is None:
            break
        position = max(keep_before, kept[-1]["end"]) if kept else keep_before
    return {"language": detected, "duration": round(duration, 2), "segments": segments}


def transcribe_video(path, video_hash, language="auto", model="small", glossary=""):
    prompt = effective_prompt(glossary)
    key = cache.params_key(language=language or "auto", model=model, prompt=prompt, vad=True)
    cache_path = cache.json_cache_path(video_hash, "transcript", key)
    cached = cache.load_json(cache_path)
    if cached is not None:
        log("Transcript served from cache")
        return cached
    wav_path = media.extract_audio(path, video_hash)
    result = run_whisper(load_model(model), wav_path, language, prompt)
    cache.save_json(cache_path, result)
    return result
