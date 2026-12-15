from transcribator_mcp import cache, transcribe


def test_file_hash_depends_on_content(tmp_path):
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"same")
    b.write_bytes(b"same")
    assert cache.file_hash(a) == cache.file_hash(b)
    b.write_bytes(b"different")
    assert cache.file_hash(a) != cache.file_hash(b)


def test_params_key_is_stable_and_sensitive():
    assert cache.params_key(a=1, b="x") == cache.params_key(b="x", a=1)
    assert cache.params_key(a=1) != cache.params_key(a=2)


def test_empty_glossary_uses_default():
    assert "SMPTE" in transcribe.effective_prompt("")
    assert transcribe.effective_prompt("foo") == "foo"


def test_transcribe_is_cached_and_mocked(sample_video, monkeypatch):
    calls = []

    def fake_run(model, wav_path, language, prompt):
        calls.append((language, prompt))
        return {"language": "en", "duration": 6.0, "segments": [{"start": 1.0, "end": 2.0, "text": "hi"}]}

    monkeypatch.setattr(transcribe, "run_whisper", fake_run)
    monkeypatch.setattr(transcribe, "load_model", lambda name: object())
    path = cache.resolve_video(sample_video)
    video_hash = cache.file_hash(path)
    first = transcribe.transcribe_video(path, video_hash, "auto", "small", "")
    second = transcribe.transcribe_video(path, video_hash, "auto", "small", "")
    assert first == second and len(calls) == 1
    transcribe.transcribe_video(path, video_hash, "en", "small", "")
    assert len(calls) == 2
    assert "PGStudio" in calls[0][1]


class FakeSeg:
    def __init__(self, start, end, text):
        self.start, self.end, self.text = start, end, text


class FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, language=None, initial_prompt=None, **kwargs):
        self.calls.append((len(audio) / 16000, language, initial_prompt))
        length = len(audio) / 16000
        segs = [FakeSeg(0.0, 5.0, "start"), FakeSeg(length - 20.0, length - 10.0, "inner"),
                FakeSeg(length - 8.0, length - 1.0, "tail")]
        return iter(segs), type("Info", (), {"language": "en"})()


def test_short_audio_single_window(tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe.media, "wav_duration", lambda p: 300.0)
    monkeypatch.setattr(transcribe.media, "read_wav_chunk", lambda p, s, n: [0.0] * int(n * 16000))
    model = FakeModel()
    result = transcribe.run_whisper(model, "x.wav", "auto", "g")
    assert len(model.calls) == 1 and result["language"] == "en"


def test_long_audio_overlaps_and_does_not_duplicate(monkeypatch):
    monkeypatch.setattr(transcribe.media, "wav_duration", lambda p: 1500.0)
    monkeypatch.setattr(transcribe.media, "read_wav_chunk", lambda p, s, n: [0.0] * int(n * 16000))
    model = FakeModel()
    result = transcribe.run_whisper(model, "x.wav", "auto", "g")
    assert len(model.calls) >= 3
    assert model.calls[1][1] == "en"
    assert "start" in model.calls[1][2]
    starts = [s["start"] for s in result["segments"]]
    assert starts == sorted(starts)
    assert all(s["end"] <= 1500.0 for s in result["segments"])
