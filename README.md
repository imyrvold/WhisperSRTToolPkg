# WhisperSRTTool (Swift SPM)

A tiny Swift **command-line** app that:

1) Uses **ffmpeg** + **whisper.cpp (whisper-cli)** to create an `.<source>.original.srt`
2) Translates that SRT **natively in Swift** using **OpenAI (Responses API)**

It’s a Swift replacement for your bash `whisper` script, but with flags and environment variables.

## Prerequisites (macOS)

- `ffmpeg` available on PATH (`brew install ffmpeg`)
- `whisper-cli` built from `whisper.cpp`
- Environment variables:
  - `OPENAI_API_KEY` (required for translation)
  - Optional:
    - `OPENAI_MODEL` (default `gpt-5-mini`)
    - `OPENAI_REASONING_EFFORT` (default `low`, only used for GPT-5* models)
    - `OPENAI_MAX_OUTPUT_TOKENS` (default `1200`)
    - `SRT_BATCH_LINES` (default `30`)
  - Whisper:
    - `WHISPER_BIN` (path to `whisper-cli`)
    - `WHISPER_MODEL` (path to `.bin` model)
    - `FFMPEG_BIN` (default `ffmpeg`)

### Example `.zshrc`

```zsh
export WHISPER_BIN="$HOME/Developer/whisper.cpp/build/bin/whisper-cli"
export WHISPER_MODEL="$HOME/Developer/whisper.cpp/models/ggml-medium.bin"
export FFMPEG_BIN="ffmpeg"

export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-4o-mini"   # or gpt-5-mini
export OPENAI_REASONING_EFFORT="low" # only applied for gpt-5*
export OPENAI_MAX_OUTPUT_TOKENS="1200"
export SRT_BATCH_LINES="30"
```

## Build

```bash
swift build -c release
```

## Run (pipeline)

Mimics your bash usage:

```bash
./.build/release/WhisperSRTTool run "/path/movie.mp4" no auto
# or short form (defaults to run)
./.build/release/WhisperSRTTool "/path/movie.mp4" no auto
```

Output:
- `movie.auto.original.srt` (from whisper)
- `movie.no.srt` (translated)

## Transcribe only

```bash
./.build/release/WhisperSRTTool transcribe "/path/movie.mp4" auto
```

## Translate only

```bash
./.build/release/WhisperSRTTool translate "/path/movie.auto.original.srt" no
```

## Notes

- The tool extracts a temporary 16 kHz mono WAV with ffmpeg and then runs `whisper-cli` on that WAV (more reliable than stdin piping).
- `OPENAI_REASONING_EFFORT` is only sent when `OPENAI_MODEL` starts with `gpt-5`.
- If a translation batch fails, that batch is left as the original text and the tool continues.
