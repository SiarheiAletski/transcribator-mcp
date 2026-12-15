import wave
from fractions import Fraction

import av
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSCRIBATOR_CACHE", str(tmp_path / "cache"))
    from transcribator_mcp import media

    monkeypatch.setattr(media, "find_ffmpeg", lambda: None)


def make_video(path, seconds=6, with_audio=True):
    fps = 10
    width, height = 160, 90
    colors = [(200, 30, 30), (30, 200, 30), (30, 30, 200)]
    with av.open(str(path), "w") as container:
        video = container.add_stream("libx264", rate=fps)
        vctx = getattr(video, "cctx", None) or video.codec_context
        vctx.width, vctx.height, vctx.pix_fmt = width, height, "yuv420p"
        audio = None
        if with_audio:
            audio = container.add_stream("aac", rate=16000)
            (getattr(audio, "cctx", None) or audio.codec_context).layout = "mono"
        for i in range(seconds * fps):
            color = colors[(i // (2 * fps)) % 3]
            array = np.zeros((height, width, 3), dtype=np.uint8)
            array[:, :] = color
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts = i
            frame.time_base = Fraction(1, fps)
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode(None):
            container.mux(packet)
        if audio is not None:
            samples = int(16000 * seconds)
            t = np.arange(samples) / 16000
            wave_data = (np.sin(2 * np.pi * 440 * t) * 8000).astype(np.int16)
            for offset in range(0, samples, 1024):
                chunk = wave_data[offset:offset + 1024].reshape(1, -1)
                frame = av.AudioFrame.from_ndarray(chunk, format="s16", layout="mono")
                frame.sample_rate = 16000
                frame.pts = offset
                frame.time_base = Fraction(1, 16000)
                for packet in audio.encode(frame):
                    container.mux(packet)
            for packet in audio.encode(None):
                container.mux(packet)
    return path


@pytest.fixture
def sample_video(tmp_path):
    return make_video(tmp_path / "sample.mp4")


@pytest.fixture
def silent_video(tmp_path):
    return make_video(tmp_path / "silent.mp4", with_audio=False)
