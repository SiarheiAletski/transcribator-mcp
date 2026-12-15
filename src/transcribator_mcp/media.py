import os
import re
import shutil
import subprocess
import wave
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from . import cache
from .cache import log
from .errors import TranscribatorError

AUDIO_RATE = 16000
SCENE_SIZE = (96, 54)
PYAV_ERRORS = (av.FFmpegError, OSError, ValueError)


def _cc(stream):
    return getattr(stream, "cctx", None) or stream.codec_context


class NoAudioError(TranscribatorError):
    pass


def find_ffmpeg():
    override = os.environ.get("TRANSCRIBATOR_FFMPEG")
    if override and Path(override).exists():
        return override
    return shutil.which("ffmpeg")


def run_ffmpeg(args):
    exe = find_ffmpeg()
    if not exe:
        raise TranscribatorError(
            "PyAV could not handle this file and no system ffmpeg was found. "
            "Install ffmpeg or set TRANSCRIBATOR_FFMPEG to its full path."
        )
    result = subprocess.run(
        [exe, "-hide_banner", "-nostdin", "-y", *args],
        capture_output=True,
    )
    if result.returncode != 0:
        tail = result.stderr.decode("utf-8", errors="replace").strip().splitlines()[-5:]
        raise TranscribatorError("ffmpeg failed: " + " | ".join(tail))
    return result


def _open_failure(path, error):
    return TranscribatorError(
        f"Cannot open '{path.name}' (unsupported or corrupted container/codec): {error}"
    )


def probe(path):
    try:
        with av.open(str(path)) as container:
            video = container.streams.video[0] if container.streams.video else None
            duration = float(container.duration) / av.time_base if container.duration else None
            return {
                "duration": duration,
                "has_audio": bool(container.streams.audio),
                "has_video": video is not None,
                "width": video.codec_context.width if video else None,
                "height": video.codec_context.height if video else None,
            }
    except PYAV_ERRORS as error:
        if not find_ffmpeg():
            raise _open_failure(path, error)
        log(f"PyAV cannot open file ({error}); probing with ffmpeg")
        result = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True)
        text = result.stderr.decode("utf-8", errors="replace")
        match = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", text)
        duration = None
        if match:
            duration = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
        return {
            "duration": duration,
            "has_audio": "Audio:" in text,
            "has_video": "Video:" in text,
            "width": None,
            "height": None,
        }


def _frame_time(frame, fallback):
    value = frame.time
    return fallback if value is None else float(value)


def _write_wav_pyav(path, out_path, start, end):
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise NoAudioError(f"'{path.name}' has no audio track")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=AUDIO_RATE)
        if start and start > 0:
            container.seek(int(start * av.time_base), backward=True, any_frame=False)
        tmp = cache.tmp_path(out_path)
        origin = None
        written = 0
        with wave.open(str(tmp), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(AUDIO_RATE)

            def emit(frames):
                nonlocal written
                for out in frames:
                    samples = out.to_ndarray().reshape(-1)
                    t0 = origin + written / AUDIO_RATE
                    written += samples.size
                    if start is not None:
                        skip = int(round((start - t0) * AUDIO_RATE))
                        if skip > 0:
                            samples = samples[skip:]
                    if end is not None:
                        keep = int(round((end - max(t0, start or 0.0)) * AUDIO_RATE))
                        samples = samples[: max(keep, 0)]
                    if samples.size:
                        wav.writeframes(samples.astype("<i2").tobytes())

            done = False
            for frame in container.decode(stream):
                ft = _frame_time(frame, 0.0)
                if origin is None:
                    origin = ft
                if end is not None and ft >= end:
                    done = True
                    break
                emit(resampler.resample(frame))
            if not done:
                emit(resampler.resample(None))
        os.replace(tmp, out_path)


def extract_audio_range(path, out_path, start=None, end=None):
    out_path = Path(out_path)
    try:
        _write_wav_pyav(path, out_path, start, end)
    except NoAudioError:
        raise
    except PYAV_ERRORS as error:
        log(f"PyAV audio extraction failed ({error}); falling back to ffmpeg")
        args = []
        if start:
            args += ["-ss", f"{start:.3f}"]
        args += ["-i", str(path)]
        if end is not None:
            args += ["-t", f"{end - (start or 0.0):.3f}"]
        args += ["-vn", "-ac", "1", "-ar", str(AUDIO_RATE), "-c:a", "pcm_s16le", str(out_path)]
        if not probe(path)["has_audio"]:
            raise NoAudioError(f"'{path.name}' has no audio track")
        run_ffmpeg(args)
    return out_path


def valid_wav(path):
    try:
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() > 0
    except (OSError, EOFError, wave.Error):
        return False


def valid_image(path):
    from PIL import Image

    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def valid_video(path):
    try:
        with av.open(str(path)) as container:
            return bool(container.streams.video)
    except PYAV_ERRORS:
        return False


def extract_audio(path, video_hash):
    out = cache.video_dir(video_hash) / "audio.wav"
    with cache.locked("audio", video_hash):
        if out.exists() and valid_wav(out):
            return out
        log(f"Extracting audio from {path.name}")
        return extract_audio_range(path, out)


def read_wav_chunk(wav_path, start_s, length_s):
    with wave.open(str(wav_path), "rb") as wav:
        rate = wav.getframerate()
        wav.setpos(min(int(start_s * rate), wav.getnframes()))
        raw = wav.readframes(int(length_s * rate))
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def wav_duration(wav_path):
    with wave.open(str(wav_path), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def _scene_scores_pyav(path, step, progress=None):
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise TranscribatorError(f"'{path.name}' has no video track")
        stream = container.streams.video[0]
        _cc(stream).thread_type = "AUTO"
        total_duration = float(container.duration) / av.time_base if container.duration else None
        scores = []
        previous = None
        next_sample = 0.0
        for index, frame in enumerate(container.decode(stream)):
            ft = _frame_time(frame, index / 30.0)
            if ft + 1e-6 < next_sample:
                continue
            next_sample = ft + step
            if progress and total_duration:
                progress(min(ft / total_duration, 1.0), "Scanning for visual changes")
            small = frame.reformat(width=SCENE_SIZE[0], height=SCENE_SIZE[1], format="gray").to_ndarray()
            small = small.astype(np.int16)
            if previous is not None:
                scores.append([round(ft, 3), float(np.abs(small - previous).mean() / 255.0)])
            previous = small
        return scores


def _scene_scores_ffmpeg(path, step, progress=None):
    exe = find_ffmpeg()
    if not exe:
        raise TranscribatorError("PyAV could not decode the video and no system ffmpeg was found")
    w, h = SCENE_SIZE
    process = subprocess.Popen(
        [exe, "-hide_banner", "-nostdin", "-v", "error", "-i", str(path), "-an",
         "-vf", f"fps={1.0 / step},scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    scores = []
    previous = None
    index = 0
    size = w * h
    while True:
        raw = process.stdout.read(size)
        if len(raw) < size:
            break
        current = np.frombuffer(raw, dtype=np.uint8).reshape(h, w).astype(np.int16)
        if previous is not None:
            scores.append([round(index * step, 3), float(np.abs(current - previous).mean() / 255.0)])
        previous = current
        index += 1
        if progress and index % 20 == 0:
            progress(0.5, "Scanning for visual changes")
    process.wait()
    return scores


def scene_scores(path, video_hash, step=0.25, progress=None):
    key = cache.params_key(step=step, size=SCENE_SIZE)
    cache_path = cache.json_cache_path(video_hash, "scenescores", key)
    with cache.locked("scenes", video_hash, key):
        cached = cache.load_json(cache_path)
        if cached is not None:
            return cached
        log(f"Scanning {path.name} for visual changes (step {step}s)")
        try:
            scores = _scene_scores_pyav(path, step, progress)
        except PYAV_ERRORS as error:
            log(f"PyAV video decoding failed ({error}); falling back to ffmpeg")
            scores = _scene_scores_ffmpeg(path, step, progress)
        cache.save_json(cache_path, scores)
        return scores


def pick_scenes(scores, threshold=0.06, min_gap=1.0):
    result = []
    for t, score in scores:
        if score < threshold:
            continue
        if result and t - result[-1]["time"] < min_gap:
            if score > result[-1]["score"]:
                result[-1] = {"time": t, "score": score}
            continue
        result.append({"time": t, "score": score})
    return [{"time": round(r["time"], 2), "score": round(r["score"], 4)} for r in result]


def _save_frame(frame, out_path, max_width, image_format):
    width, height = frame.width, frame.height
    if max_width and width > max_width:
        height = int(round(height * max_width / width))
        width = max_width
    image = frame.reformat(width=width, height=height, format="rgb24").to_image()
    tmp = cache.tmp_path(out_path)
    if image_format == "png":
        image.save(tmp, format="PNG")
    else:
        image.save(tmp, format="JPEG", quality=85)
    os.replace(tmp, out_path)


def _grab_pyav(path, todo, max_width, image_format, progress=None):
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise TranscribatorError(f"'{path.name}' has no video track")
        stream = container.streams.video[0]
        _cc(stream).thread_type = "AUTO"
        iterator = None
        position = None
        held = None
        held_time = None
        for number, (t, out_path) in enumerate(todo, 1):
            if progress:
                progress(number / len(todo), f"Grabbing frame {number} of {len(todo)}")
            if held is not None and held_time >= t:
                _save_frame(held, out_path, max_width, image_format)
                continue
            if iterator is None or position is None or t < position or t - position > 10.0:
                container.seek(int(t * av.time_base), backward=True, any_frame=False)
                iterator = container.decode(stream)
                position = None
                held = None
            chosen = None
            chosen_time = None
            last = None
            for frame in iterator:
                ft = _frame_time(frame, position or 0.0)
                position = ft
                last = (frame, ft)
                if ft >= t - 0.001:
                    chosen, chosen_time = frame, ft
                    break
            if chosen is None and last is not None:
                chosen, chosen_time = last
            if chosen is None:
                raise TranscribatorError(f"No video frame available at {t:.2f}s in '{path.name}'")
            held, held_time = chosen, chosen_time
            _save_frame(chosen, out_path, max_width, image_format)


def _grab_ffmpeg(path, todo, max_width, image_format, progress=None):
    for number, (t, out_path) in enumerate(todo, 1):
        if progress:
            progress(number / len(todo), f"Grabbing frame {number} of {len(todo)}")
        args = ["-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1"]
        if max_width:
            args += ["-vf", f"scale='min({max_width},iw)':-2"]
        if image_format != "png":
            args += ["-q:v", "3"]
        run_ffmpeg(args + [str(out_path)])


def grab_frames(path, video_hash, times, max_width=1280, image_format="jpg", progress=None):
    image_format = "png" if str(image_format).lower() == "png" else "jpg"
    out_dir = cache.subdir("frames", video_hash[:20], f"w{max_width or 0}-{image_format}")
    items = []
    for t in sorted(set(round(float(x), 2) for x in times)):
        items.append((t, out_dir / f"t{t:09.2f}.{image_format}"))
    with cache.locked("frames", video_hash):
        todo = [(t, p) for t, p in items if not (p.exists() and valid_image(p))]
        if todo:
            log(f"Grabbing {len(todo)} frame(s) from {path.name}")
            try:
                _grab_pyav(path, todo, max_width, image_format, progress)
            except PYAV_ERRORS as error:
                log(f"PyAV frame grabbing failed ({error}); falling back to ffmpeg")
                _grab_ffmpeg(path, todo, max_width, image_format, progress)
    return [{"time": t, "path": str(p)} for t, p in items]


def _cut_video_pyav(path, out_path, start, end):
    tmp = cache.tmp_path(out_path).with_suffix(".mp4")
    with av.open(str(path)) as source, av.open(str(tmp), "w", format="mp4") as target:
        vin = source.streams.video[0] if source.streams.video else None
        if vin is None:
            raise TranscribatorError(f"'{path.name}' has no video track")
        ain = source.streams.audio[0] if source.streams.audio else None
        rate = vin.average_rate or Fraction(30)
        width = vin.codec_context.width - vin.codec_context.width % 2
        height = vin.codec_context.height - vin.codec_context.height % 2
        vout = target.add_stream("libx264", rate=rate)
        vctx = _cc(vout)
        vctx.width, vctx.height, vctx.pix_fmt = width, height, "yuv420p"
        vctx.options = {"crf": "23", "preset": "veryfast"}
        vctx.time_base = Fraction(1, 1000)
        last_pts = -1
        aout = resampler = None
        if ain is not None:
            aout = target.add_stream("aac", rate=ain.codec_context.sample_rate or 48000)
            layout = "mono" if ain.codec_context.channels == 1 else "stereo"
            resampler = av.AudioResampler(format="fltp", layout=layout, rate=_cc(aout).rate)
        source.seek(int(start * av.time_base), backward=True, any_frame=False)
        streams = [vin] + ([ain] if ain is not None else [])
        finished = {vin.index: False, **({ain.index: False} if ain is not None else {})}
        for packet in source.demux(*streams):
            if all(finished.values()):
                break
            if packet.dts is None and packet.size == 0:
                continue
            for frame in packet.decode():
                ft = _frame_time(frame, 0.0)
                if ft >= end:
                    finished[packet.stream.index] = True
                    continue
                if ft < start:
                    continue
                if packet.stream.index == vin.index:
                    new = frame.reformat(width=width, height=height, format="yuv420p")
                    pts = max(int(round((ft - start) * 1000)), last_pts + 1)
                    last_pts = pts
                    new.pts = pts
                    new.time_base = Fraction(1, 1000)
                    for out_packet in vout.encode(new):
                        target.mux(out_packet)
                else:
                    frame.pts = int(round((ft - start) * frame.sample_rate))
                    frame.time_base = Fraction(1, frame.sample_rate)
                    for resampled in resampler.resample(frame):
                        for out_packet in aout.encode(resampled):
                            target.mux(out_packet)
        for out_packet in vout.encode(None):
            target.mux(out_packet)
        if aout is not None:
            for out_packet in aout.encode(None):
                target.mux(out_packet)
    os.replace(tmp, out_path)


def cut_clip(path, video_hash, start, end, kind):
    if end <= start:
        raise TranscribatorError(f"end ({end}) must be greater than start ({start})")
    if start < 0:
        raise TranscribatorError("start must not be negative")
    if kind not in ("audio", "video"):
        raise TranscribatorError("kind must be 'audio' or 'video'")
    info = probe(path)
    if info["duration"] and start >= info["duration"]:
        raise TranscribatorError(f"start ({start:.2f}s) is beyond the end of the video ({info['duration']:.2f}s)")
    if info["duration"]:
        end = min(end, info["duration"])
    extension = "wav" if kind == "audio" else "mp4"
    out_dir = cache.subdir("clips")
    out = out_dir / f"{video_hash[:12]}-{start:.2f}-{end:.2f}-{kind}.{extension}"
    with cache.locked("clip", out.name):
        if out.exists() and (valid_wav(out) if kind == "audio" else valid_video(out)):
            return out
        log(f"Cutting {kind} clip {start:.2f}-{end:.2f}s from {path.name}")
        if kind == "audio":
            extract_audio_range(path, out, start, end)
            return out
        try:
            _cut_video_pyav(path, out, start, end)
        except PYAV_ERRORS as error:
            log(f"PyAV video cut failed ({error}); falling back to ffmpeg")
            run_ffmpeg(
                ["-ss", f"{start:.3f}", "-i", str(path), "-t", f"{end - start:.3f}",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", str(out)]
            )
        return out
