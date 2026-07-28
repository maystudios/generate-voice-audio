# Generate Voice Audio

## Install with an AI coding agent

Copy this prompt into Codex, Claude Code, Cursor, or another coding agent:

```text
Install the Generate Voice Audio skill from:
https://github.com/maystudios/generate-voice-audio

Complete the installation in my current development environment.

1. Inspect README.md, LICENSE, install.py, and skill/SKILL.md before running
   anything.
2. If the repository already exists locally, inspect its Git status and
   preserve all local changes. Update it only with a safe fast-forward.
3. Detect my operating system and AI coding agent. Use the matching personal
   skill directory:
   - Codex: ~/.codex/skills/generate-voice-audio
   - Claude Code: ~/.claude/skills/generate-voice-audio
   - Shared agent skills: ~/.agents/skills/generate-voice-audio
   - Another agent: find its documented personal skill directory and pass that
     exact destination with --target custom --skill-dir "<destination>".
4. Make sure Git, Python, and uv are available. If uv is missing, install it
   with the official instructions from https://docs.astral.sh/uv/. Prefer a
   user-local installation and do not change unrelated system configuration.
5. Install both generation modes. Use install.ps1 on Windows or install.py on
   other systems. Select only the skill target used by this environment. The
   equivalent Python command is:
   python install.py --components all --target <codex|claude|agents>
6. Do not create, download, copy, or guess a reference voice. Good Generation
   may be configured only when I provide an authorized local Qwen profile with
   its reference recording, transcript, hashes, and consent record.
7. Run the installed portable launcher, not a source-tree shortcut:
   python "<installed-skill>/scripts/run.py" doctor --quality fast --no-require-whisper
8. Generate one short Fast Generation smoke-test WAV in a temporary directory
   with --no-verify. Confirm that the WAV and JSON report exist, then remove
   only the temporary smoke-test files.
9. Report the installed skill path, isolated runtime path, selected provider,
   actual GPU or CPU device, fallback behavior, and the exact command I can use
   for my first real generation.

Do not modify unrelated repositories, agent settings, hooks, or global Python
packages. If a required system package cannot be installed without elevated
permission, explain the exact blocker instead of bypassing it.
```

Generate Voice Audio is a local skill that turns supplied text into one WAV.
It supports a fast preset-voice path and a higher-quality Qwen voice-cloning
path. Both paths preserve the input text, split long passages
deterministically, assemble the final audio, and write a provenance report.

The repository contains code and examples. It does not contain model weights,
voice recordings, transcripts, consent records, or private voice profiles.

## Choose a generation mode

| Mode | Use it when | Model path | Voice source |
| --- | --- | --- | --- |
| `fast` | You need low startup latency or do not need voice cloning | fastText routes the text to Kokoro or Supertonic 3 | Provider presets or a Supertonic Voice Builder profile |
| `good` | Voice similarity and reading quality matter more than startup time | Qwen3-TTS 12Hz 1.7B Base | An authorized local reference profile |

Fast Generation detects the language once from the complete text. The
compressed fastText classifier runs on CPU. Kokoro and Supertonic prefer the
GPU and retry on CPU if GPU setup or inference fails.

Good Generation uses Qwen and an explicitly configured local reference voice.
The profile must bind the recording, exact transcript, and consent record by
hash.

## Manual installation

You need Git, Python, and [uv](https://docs.astral.sh/uv/). The installer uses
uv to create a Python 3.12 runtime under
`~/.cache/generate-voice-audio`. It does not install packages into your global
Python environment.

### Windows

```powershell
git clone https://github.com/maystudios/generate-voice-audio.git
cd generate-voice-audio
.\install.ps1 -Components all -Target all
```

### Linux and macOS

```bash
git clone https://github.com/maystudios/generate-voice-audio.git
cd generate-voice-audio
python3 install.py --components all --target all
```

`--target all` installs the skill in the standard personal directories for
Codex, Claude Code, and shared agent skills. To install only one copy, use
`codex`, `claude`, or `agents`.

For another agent, pass its exact skill destination:

```bash
python3 install.py \
  --components all \
  --target custom \
  --skill-dir "/absolute/path/to/skills/generate-voice-audio"
```

You can repeat `--skill-dir` or combine it with a standard target. Existing
skill folders are moved to timestamped backups before replacement.

Install only the smaller preset-voice path with:

```bash
python3 install.py --components fast --target all
```

Run `python install.py --help` to see the runtime and profile options.

## Use the skill from an agent

After installation, you can ask your coding agent directly:

```text
Use the generate-voice-audio skill. Read C:\work\narration.txt and create
C:\work\narration.wav with Fast Generation. Detect the language automatically,
prefer the GPU, verify the finished audio, and return the WAV plus its reports.
```

For an authorized Qwen voice:

```text
Use the generate-voice-audio skill with Good Generation and the authorized
profile at C:\voices\profile.json. Generate C:\work\narration.wav from
C:\work\narration.txt. Keep the wording exact and run the fidelity check.
```

The skill instructs the agent to inspect the runtime, plan deterministic
segments, generate the WAV, and treat a failed fidelity check as a result that
needs review.

## Use the command line

The installed `scripts/run.py` launcher finds the isolated runtime. This
example uses the Codex skill path on Windows:

```powershell
python "$HOME\.codex\skills\generate-voice-audio\scripts\run.py" `
  doctor --quality fast --no-require-whisper

python "$HOME\.codex\skills\generate-voice-audio\scripts\run.py" `
  generate `
  --quality fast `
  --text "This is a local synthesis test." `
  --output "$PWD\fast.wav" `
  --no-verify
```

For normal work, use `--text-file` and leave verification enabled:

```powershell
python "$HOME\.codex\skills\generate-voice-audio\scripts\run.py" `
  generate `
  --quality fast `
  --language auto `
  --hardware auto `
  --text-file "C:\work\narration.txt" `
  --output "C:\work\narration.wav"
```

Existing output files are preserved unless you pass `--force`.

## How Fast Generation routes text

The installer verifies and downloads the official compressed fastText
`lid.176.ftz` language model. Language detection stays on CPU because the
classifier is smaller than one megabyte.

With `--fast-provider auto`, Kokoro handles English, Spanish, French, Hindi,
Italian, Japanese, Portuguese, and Chinese. Supertonic handles German and the
remaining supported languages. A language outside both provider lists uses
Supertonic's language-neutral mode and keeps the detected label in the report.

`--hardware auto` and `--hardware cuda` try the GPU first. If provider
initialization or generation fails, the provider is rebuilt on CPU and the
report records the device that was actually used. `--hardware cpu` never
initializes CUDA.

You can override routing when the provider supports the detected language:

```powershell
python "$HOME\.codex\skills\generate-voice-audio\scripts\run.py" `
  generate `
  --quality fast `
  --fast-provider supertonic `
  --hardware auto `
  --language de `
  --text-file "C:\work\german.txt" `
  --output "C:\work\german.wav"
```

Kokoro's non-English frontends may require eSpeak NG. If a frontend is not
available, select Supertonic instead of forcing the wrong Kokoro language.

## Configure Good Generation

Good Generation needs a machine-local JSON profile. Start with
[`examples/qwen-profile.example.json`](examples/qwen-profile.example.json) and
[`examples/consent.example.json`](examples/consent.example.json).

The profile identifies:

* `Qwen/Qwen3-TTS-12Hz-1.7B-Base`
* the local model snapshot
* the reference audio and its SHA-256 hash
* the exact transcript and its SHA-256 hash
* a consent record bound to the reference hash
* the allowed distribution scope

Replace every placeholder. Keep the completed profile and all voice material
outside the repository.

```powershell
python "$HOME\.codex\skills\generate-voice-audio\scripts\run.py" `
  doctor `
  --quality good `
  --profile "C:\voices\profile.json"

python "$HOME\.codex\skills\generate-voice-audio\scripts\run.py" `
  generate `
  --quality good `
  --profile "C:\voices\profile.json" `
  --text-file "C:\work\narration.txt" `
  --output "C:\work\narration.wav"
```

Set `GENERATE_VOICE_AUDIO_PROFILE` to use the same profile by default. On
Windows, the installer can record that local path:

```powershell
.\install.ps1 `
  -Components all `
  -Target codex `
  -DefaultProfile "C:\voices\profile.json"
```

The installer writes only the resolved path to the machine-local runtime
configuration. It does not copy the profile or voice files into the skill.

## Output and verification

A generation named `narration.wav` can produce:

* `narration.wav`, the assembled mono PCM audio
* `narration.json`, with routing, language confidence, hardware, timing,
  provider data, hashes, and provenance
* `narration.verification.json`, when local Whisper verification is configured

The default fidelity gate expects at least 0.98 word accuracy. A
`needs_review` status or exit code 3 means the candidate was generated but did
not pass the gate. Whisper can find missing, repeated, or changed words. It
cannot prove that every pronunciation or pause sounds natural.

Use `--no-verify` only for a deliberate unverified candidate or a diagnostic
run.

## Privacy, downloads, and voice rights

Synthesis runs locally. Installation and first use may access the network to
download Python packages, the verified fastText classifier, and upstream model
files. The repository itself contains none of those files.

The project code is MIT licensed. Model weights and voices keep their upstream
terms:

* [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS): Apache-2.0
* [Kokoro-82M](https://github.com/hexgrad/Kokoro): Apache-2.0
* [Supertonic](https://github.com/supertone-inc/supertonic): MIT code and
  OpenRAIL-M weights
* [fastText](https://fasttext.cc/docs/en/language-identification.html): MIT

An open model license does not grant permission to clone or publish a person's
voice. Use your own voice, a licensed preset, a consenting performer, or a
non-identifiable synthetic voice. Check the chosen voice terms before public
or commercial distribution.

## Troubleshooting

Start with the doctor command for the selected mode:

```powershell
python "<installed-skill>\scripts\run.py" doctor `
  --quality fast `
  --no-require-whisper
```

If `uv` is missing, install it from the
[official uv documentation](https://docs.astral.sh/uv/) and rerun the
installer.

If Fast Generation falls back to CPU, inspect the generated JSON report. It
records the provider, requested hardware policy, and actual device. GPU
support depends on the installed Torch, ONNX Runtime, CUDA, and driver
combination.

If Good Generation fails before synthesis, run its doctor command and fix the
profile, hash, consent, model path, or runtime error it reports. Do not bypass
profile validation.

## Development

```powershell
python -m unittest discover -s tests -v
python install.py --help
python skill\scripts\generate_voice_audio.py --help
python skill\scripts\generate_voice_audio.py doctor `
  --quality fast `
  --no-require-whisper
```

The main implementation lives in `skill/scripts`. Provider and routing notes
are in `skill/references`.
