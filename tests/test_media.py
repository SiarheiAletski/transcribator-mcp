import wave

import pytest

from transcribator_mcp import cache, media
from transcribator_mcp.errors import TranscribatorError


def test_probe(sample_video):
    info = media.probe(sample_video)
    assert info["has_audio"] and info["has_video"]
    assert info["duration"] == pytest.approx(6, abs=0.5)


def test_extract_audio_is_16k_mono(sample_video):
    path = cache.resolve_video(sample_video)
    out = media.extract_audio(path, cache.file_hash(path))
    with wave.open(str(out), "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.getnchannels() == 1
        assert wav.getnframes() / 16000 == pytest.approx(6, abs=0.3)


def test_no_audio_track_error(silent_video):
    path = cache.resolve_video(silent_video)
    with pytest.raises(TranscribatorError, match="no audio track"):
        media.extract_audio(path, cache.file_hash(path))


def test_missing_file():
    with pytest.raises(TranscribatorError, match="File not found"):
        cache.resolve_video("/definitely/not/here.mp4")


def test_scene_detection_finds_color_changes(sample_video):
    path = cache.resolve_video(sample_video)
    scores = media.scene_scores(path, cache.file_hash(path), step=0.25)
    scenes = media.pick_scenes(scores, threshold=0.06, min_gap=1.0)
    times = [s["time"] for s in scenes]
    assert len(times) == 2
    assert times[0] == pytest.approx(2.0, abs=0.4)
    assert times[1] == pytest.approx(4.0, abs=0.4)


def test_pick_scenes_respects_min_gap():
    scores = [[1.0, 0.5], [1.2, 0.9], [3.0, 0.4], [3.1, 0.01]]
    scenes = media.pick_scenes(scores, threshold=0.1, min_gap=1.0)
    assert [s["time"] for s in scenes] == [1.2, 3.0]


def test_grab_frames_saves_images_and_reuses(sample_video):
    path = cache.resolve_video(sample_video)
    video_hash = cache.file_hash(path)
    frames = media.grab_frames(path, video_hash, [0.0, 2.5, 5.0, 2.5])
    assert [f["time"] for f in frames] == [0.0, 2.5, 5.0]
    from PIL import Image

    colors = []
    for frame in frames:
        with Image.open(frame["path"]) as image:
            colors.append(image.convert("RGB").getpixel((5, 5)))
    assert colors[0][0] > 150 and colors[1][1] > 150 and colors[2][2] > 150
    again = media.grab_frames(path, video_hash, [0.0, 2.5, 5.0])
    assert [f["path"] for f in again] == [f["path"] for f in frames]


def test_cut_audio_and_video(sample_video):
    path = cache.resolve_video(sample_video)
    video_hash = cache.file_hash(path)
    audio = media.cut_clip(path, video_hash, 1.0, 3.0, "audio")
    with wave.open(str(audio), "rb") as wav:
        assert wav.getnframes() / 16000 == pytest.approx(2.0, abs=0.1)
    video = media.cut_clip(path, video_hash, 1.0, 3.0, "video")
    info = media.probe(video)
    assert info["has_video"] and info["duration"] == pytest.approx(2.0, abs=0.5)


def test_cut_clip_validates_range(sample_video):
    path = cache.resolve_video(sample_video)
    with pytest.raises(TranscribatorError, match="greater than start"):
        media.cut_clip(path, cache.file_hash(path), 3.0, 1.0, "audio")
