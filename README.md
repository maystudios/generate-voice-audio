# Generate Voice Audio

A local Codex/agent skill that turns exact text into one finished WAV with two
generation modes:

- **Good Generation** — Qwen3-TTS 12Hz 1.7B Base with an authorized reference
  voice, deterministic segmentation, provenance, and optional Whisper QA.
- **Fast Generation** — CPU fastText language identification, then GPU-first
  Kokoro or Supertonic 3 with automatic CPU fallback.

The repository contains code only. It does not contain model weights,
reference recordings, transcripts, consent records, or private voice profiles.

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```powershell
git clone https://github.com/maystudios/generate-voice-audio.git
cd generate-voice-audio
.\install.ps1 -Components all -Target both
```

The installer creates an isolated runtime under
`~/.cache/generate-voice-audio`, verifies/downloads the official 938-kB
fastText language model, and installs the skill in the selected Codex/agent
skill directories.

Install only the preset-voice path:

```powershell
.\install.ps1 -Components fast -Target both
```

## Quick start

Locate the installed skill and run its portable launcher:

```powershell
python "$HOME\.agents\skills\generate-voice-audio\scripts\run.py" `
  doctor --quality fast --no-require-whisper

python "$HOME\.agents\skills\generate-voice-audio\scripts\run.py" `
  generate `
  --quality fast `
  --text "This is a fast local synthesis test." `
  --output "$PWD\fast.wav" `
  --no-verify
```

German text automatically routes to Supertonic. English and other supported
Kokoro languages route to Kokoro in `auto` mode. Override with
`--fast-provider supertonic` or `--fast-provider kokoro`.

The Fast path chooses GPU first with `--hardware auto`. GPU initialization or
inference failure triggers a CPU retry. Use `--hardware cpu` to force CPU.

## Good Generation

Qwen voice cloning requires a machine-local JSON profile containing:

- `provider: "qwen"`
- `model_id: "Qwen/Qwen3-TTS-12Hz-1.7B-Base"`
- local model snapshot path
- reference audio path and SHA-256
- exact reference transcript path and SHA-256
- consent record path bound to the reference audio hash
- distribution permissions

Start from
[`examples/qwen-profile.example.json`](examples/qwen-profile.example.json) and
[`examples/consent.example.json`](examples/consent.example.json). Replace every
placeholder and bind the consent record to the exact reference WAV SHA-256.

Then run:

```powershell
python "$HOME\.agents\skills\generate-voice-audio\scripts\run.py" `
  doctor --quality good --profile "C:\voices\profile.json"

python "$HOME\.agents\skills\generate-voice-audio\scripts\run.py" `
  generate `
  --quality good `
  --profile "C:\voices\profile.json" `
  --text-file "C:\scripts\narration.txt" `
  --output "$PWD\narration.wav"
```

Set `GENERATE_VOICE_AUDIO_PROFILE` to make a profile the default.
Alternatively, pass `-DefaultProfile "C:\voices\profile.json"` to
`install.ps1`; only that local path is written to the machine-local runtime
configuration, never to the repository.

## Output

Generation writes:

- `name.wav`
- `name.json` with routing, detected language/confidence, actual hardware,
  segment timing, hashes, provider data, and provenance
- `name.verification.json` when Whisper verification is enabled

Existing outputs are not replaced unless `--force` is passed.

## Models and licenses

This repository is MIT licensed. Third-party model weights retain their own
licenses:

- Qwen3-TTS: Apache-2.0
- Kokoro-82M: Apache-2.0
- Supertonic code: MIT; model weights: OpenRAIL-M
- fastText: MIT

Open model licenses do not grant rights to clone or distribute a person's
voice. Good Generation requires explicit local authorization.

## Development

```powershell
python -m unittest discover -s tests -v
python skill\scripts\generate_voice_audio.py --help
python skill\scripts\generate_voice_audio.py doctor `
  --quality fast `
  --no-require-whisper
```
