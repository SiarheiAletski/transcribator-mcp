# transcribator-mcp

MCP server (stdio) that gives Claude the **speech transcript** and **key frames** of screen recordings (task and bug-report videos). Works on macOS and Windows, no system ffmpeg required.

- ASR: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CPU, int8 by default), VAD on, long videos are transcribed in 10-minute chunks.
- Media: [PyAV](https://pyav.org) (bundled FFmpeg libraries). If PyAV cannot open a file, a system `ffmpeg` binary is used as a fallback.
- Everything heavy is cached per user, keyed by file content hash and parameters.

## Tools

| Tool | Purpose |
| --- | --- |
| `build_timeline(video_path, language="auto", model="small", glossary="")` | Main tool. Merges speech segments, scene-change markers and the nearest frame into one ordered timeline. Returns markdown lines like `0:42 — says: "..." — frame: <path>` plus a path to the full JSON. Frames are file paths, never image bytes: open them with a file-reading tool. Also saves a Markdown report with embedded frames (`report_path`); pass `report_dir` to export a self-contained copy there (`<video>.timeline.md` plus a `<video>.timeline_frames/` folder with relative links), handy to attach to a ticket or commit. |
| `transcribe(video_path, language="auto", model="small", glossary="")` | Segments `[{start, end, text}]` in seconds. The glossary is passed to Whisper as `initial_prompt` to fix domain terms and names. There is no built-in glossary: pass one per call, or set a default with `TRANSCRIBATOR_GLOSSARY` / `TRANSCRIBATOR_GLOSSARY_FILE`. |
| `extract_keyframes(video_path, mode="segments"\|"scene"\|"interval", ...)` | Saves frames as JPG/PNG and returns timestamps. `segments`: one frame at the start of each speech segment; `scene`: frames at abrupt visual changes (`threshold`, `min_gap`); `interval`: every `interval` seconds. Frames are decoded, so sparse codec I-frames do not matter. |
| `extract_audio(video_path)` | 16 kHz mono WAV in the cache directory. |
| `unload_model()` | Frees the Whisper model from RAM immediately (it also unloads itself after 5 idle minutes). The next transcription reloads it. |
| `cut_clip(video_path, start, end, kind="audio"\|"video")` | Clip between `start` and `end` (seconds, `MM:SS` or `HH:MM:SS`); audio gives WAV, video gives H.264/AAC MP4. |

## Progress and reports

Long operations (transcription, scene scanning, frame grabbing) send MCP progress notifications (0-100 with a message such as `Transcribing 99s of 123s`) to clients that ask for them; updates are throttled to about two per second. Clients that do not request progress are unaffected, and stderr/the control panel still show activity.

`build_timeline` always writes a Markdown report next to its JSON in the cache, and with `report_dir` also exports a portable copy. Export to Word is not implemented; the Markdown opens in any editor and converts with tools such as pandoc.

## Install and run

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

### macOS

```bash
brew install uv
claude mcp add transcribator -- uvx transcribator-mcp
```

### Windows (PowerShell)

```powershell
winget install --id astral-sh.uv
claude mcp add transcribator -- uvx transcribator-mcp
```

### From GitHub (until the package is published on PyPI)

`uvx transcribator-mcp` only works once the package is on PyPI. Until then run it straight from the repository:

```bash
claude mcp add transcribator -- uvx --from git+https://github.com/SiarheiAletski/transcribator-mcp transcribator-mcp
```

In `.mcp.json` use `"args": ["--from", "git+https://github.com/SiarheiAletski/transcribator-mcp", "transcribator-mcp"]`.

### From a local checkout

```bash
uv sync
claude mcp add transcribator -- uv run --project /path/to/transcribator-mcp transcribator-mcp
```

### `.mcp.json`

```json
{
  "mcpServers": {
    "transcribator": {
      "command": "uvx",
      "args": ["transcribator-mcp"],
      "env": {
        "TRANSCRIBATOR_DEVICE": "cpu"
      }
    }
  }
}
```

Pre-download a model (otherwise the first `transcribe` call downloads it, `small` is about 460 MB):

```bash
uvx transcribator-mcp --download-model small
```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `TRANSCRIBATOR_DEVICE` | `cpu` | faster-whisper device (`cpu`, `cuda`, `auto`). |
| `TRANSCRIBATOR_COMPUTE_TYPE` | `int8` on CPU, `float16` otherwise | CTranslate2 compute type. |
| `TRANSCRIBATOR_MODEL_IDLE_SECONDS` | `300` | Unload the Whisper model from RAM after this many idle seconds (any new transcription restarts the countdown); `0` unloads right after each call. |
| `TRANSCRIBATOR_GLOSSARY` | empty | Default glossary (comma-separated terms) used when `glossary` is not passed. |
| `TRANSCRIBATOR_GLOSSARY_FILE` | empty | Absolute path to a UTF-8 text file with the default glossary (used if `TRANSCRIBATOR_GLOSSARY` is empty). |
| `TRANSCRIBATOR_SKIP_MEMORY_CHECK` | unset | Set to `1` to skip the free-memory check done before loading a Whisper model on CPU. |
| `TRANSCRIBATOR_PANEL` | unset | Set to `1` (or pass `--panel`) to start the local control panel together with the server. |
| `TRANSCRIBATOR_PANEL_PORT` | `8765` | Port of the control panel on `127.0.0.1`; if it is busy a free port is used. The URL is printed to stderr. |
| `TRANSCRIBATOR_CACHE` | per-user cache dir | Override the cache location. |
| `TRANSCRIBATOR_FFMPEG` | `ffmpeg` from `PATH` | Full path to the fallback ffmpeg binary. |

Default cache location (`transcribator-mcp` folder): `~/Library/Caches/transcribator-mcp` on macOS, `%LOCALAPPDATA%\transcribator-mcp\Cache` on Windows. It holds models, audio, transcripts, frames and clips; delete it any time.

Logs go to stderr only; stdout is the MCP channel.

## Control panel

A small local web page for watching and managing the server. It is off by default; enable it with `TRANSCRIBATOR_PANEL=1` (or the `--panel` flag) and open the URL printed to stderr (default `http://127.0.0.1:8765/`). It listens on `127.0.0.1` only and needs no extra dependencies.

![Control panel with a loaded model](docs/images/panel-model-loaded.png)

The page refreshes every second and has six blocks:

- **Current operations**: every running tool call (`transcribe`, `build_timeline`, `extract_keyframes`, `extract_audio`, `cut_clip`) with the video name, a progress bar, the current step (for example `Transcribing 80s of 123s`), elapsed time and an estimated time left, plus the ten most recent operations with their duration and result or error. This works with any MCP client, whether or not it displays MCP progress notifications.
- **Whisper model**: whether a model is loaded (`loaded`, `working` while a transcription runs, or `not loaded`), its device and compute type, an estimate of its memory, and a countdown to the automatic idle unload. **Unload now** frees it immediately; the next transcription reloads it.
- **Memory**: resident memory of the server process, free and total system memory.
- **Cache**: location of the cache folder and size of videos data (audio, transcripts, scene scores), frames, clips and models. **Clear all frames**, **Clear all clips** and **Clear all videos data** remove those folders; downloaded models are never touched by these buttons.
- **Processed videos**: every video the server has seen, with cached size, number of cached transcripts and frames, and last use; **Delete** removes the cached data of that one video (the original video file is never touched). Videos processed before the panel existed show as `(unknown file)` until they are used again.
- **Downloaded models**: Whisper models in the cache with their disk size; **Delete** removes a model (it is downloaded again on next use).

![Control panel after unloading the model](docs/images/panel-model-unloaded.png)

Every delete asks for confirmation. Changing actions also require a per-run token embedded in the page and a local `Host` header, so other websites cannot trigger them. Each running server process (for example one per Claude session) has its own panel; if the port is busy, a free port is used, so check the log line `Control panel: http://...`.

Example `.mcp.json` entry:

```json
{
  "mcpServers": {
    "transcribator": {
      "command": "uvx",
      "args": ["transcribator-mcp"],
      "env": { "TRANSCRIBATOR_PANEL": "1" }
    }
  }
}
```

## Memory

Before a model is loaded on CPU, the server compares an estimate of its size (int8: tiny 0.3 GB, base 0.4, small 0.9, medium 1.5, large 3.0; larger for float16/float32, plus a 30% margin) with the free memory reported by `psutil`, and returns a clear error if it will not fit. Only `small` (0.8 GB) and `medium` (1.4 GB) were measured on macOS; the other sizes are estimates. Unknown model names are not checked.

## License

MIT, see [LICENSE](LICENSE).

## Development

```bash
uv sync
uv run pytest
```

The tests generate a tiny synthetic video with PyAV and mock Whisper, so no model download is needed. One integration test runs real Whisper on speech synthesised with the macOS `say` command; it is skipped unless the `tiny` model is in the local cache (`uvx transcribator-mcp --download-model tiny`) and on non-macOS systems. A stdio end-to-end test starts the server as a separate process and calls its tools on a silent video.

## To check on Windows

The code is written to be Windows-safe (`pathlib`, no shell, UTF-8 JSON) but has only been run on macOS. Please verify:

1. `uvx transcribator-mcp` starts and `claude mcp list` shows `transcribator` as connected.
2. Paths with spaces and non-ASCII characters (`C:\Users\Имя\Videos\bug 1.mp4`) work in all tools.
3. All tools on a real recording; `build_timeline` frames open correctly.
4. First model download into `%LOCALAPPDATA%` (Hugging Face symlink warnings are harmless; antivirus may slow it down).
5. Cache file replacement while a viewer holds a frame open (`os.replace` can fail on Windows if the file is locked).
6. Fallback path: set `TRANSCRIBATOR_FFMPEG` and feed a file PyAV cannot open.
7. `cut_clip` with `kind="video"` (libx264 is bundled with PyAV wheels, confirm it is on Windows).
8. Optional CUDA: `TRANSCRIBATOR_DEVICE=cuda` needs cuBLAS/cuDNN installed.
