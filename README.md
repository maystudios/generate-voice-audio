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
5. Ask which capabilities I want. I may choose one or more:
   - fast: fastText language detection with Kokoro or Supertonic preset voices
   - reference-cloning: Qwen Base with an authorized reference recording
   - voice-design: Qwen VoiceDesign for creating original synthetic candidates

   Treat reference-cloning and voice-design as independent downloads.
   VoiceDesign must not silently install Qwen Base. If I want to design a voice
   and use the chosen candidate for normal Good Generation, I need both
   capabilities.

   For fast, ask whether to use:
   - auto: install only fastText now, then ask before downloading the routed
     Kokoro or Supertonic model when the first text reveals its language
   - kokoro: prepare Kokoro immediately
   - supertonic: prepare Supertonic immediately

   For reference-cloning, ask for the recording path, an exact transcript
   file, its language, the permitted private/public/commercial scope, and an
   explicit confirmation that I have the necessary voice and performance
   rights. Recommend 10 to 20 seconds of clear, single-speaker audio. Explain
   that 60 seconds is the supported safety maximum, not a target.

   For voice-design, ask for the target language, intended distribution scope,
   and either my own voice description or permission to use this default:
   "A calm, composed middle-aged male German narrator with a warm, deep and
   resonant baritone, medium-low pitch, a steady medium speaking pace, clear
   and precise articulation, restrained natural emotion, and a confident,
   trustworthy delivery, suited for technical explanations, audiobook
   reading, and documentary narration."
   Also require confirmation that the voice must not imitate an identifiable
   person. Ask whether to use the bundled preview script or a custom script
   containing representative names and technical terms. Generate up to three
   short candidates with the official
   Qwen3-TTS-12Hz-1.7B-VoiceDesign model and let me choose one. Never pass a
   free-form voice description to Base and never choose a candidate for me.

   Ask which CUDA device to use if the machine has more than one. Qwen requires
   CUDA with BF16 support and has no CPU fallback. Do not infer rights,
   consent, distribution scope, capability choice, or a voice description
   from silence.
6. Build a read-only installation plan before changing the runtime:
   python install.py --features <space-separated choices> \
     --fast-provider <auto|kokoro|supertonic> \
     --target <codex|claude|agents|all> --plan

   Show me the complete plan. List Python package groups, version constraints,
   source, target runtime, and whether each group will be installed or reused.
   If Python 3.12 is not already available, disclose that uv may download a
   managed Python build and show its destination before asking for approval.
   For every model or file asset, state the exact model ID, official source,
   pinned revision, approximate size, and local destination. Ask for permission
   only after showing that plan.
7. After I approve the plan, rerun the same command with
   --confirm-download instead of --plan. Do not add capabilities that I did
   not choose. Do not download a provider or Qwen checkpoint through an
   implicit library call.
8. Run the installed portable launcher, not a source-tree shortcut. Use
   `models status` to report the selected features and installed assets.
9. If I selected reference-cloning or voice-design, use the matching installed
   workflow. A selected VoiceDesign candidate needs reference-cloning before
   it can become a stable Base profile for Good Generation. Ask before adding
   that capability. Keep recordings, transcripts, profiles, reports, and
   consent records outside the repository and installed skill directory.
10. Run the relevant doctor and one short smoke test for each usable
    synthesis workflow. For `voice-design` alone, create a short candidate
    only after I approve the description and non-imitation requirement.
    `--no-verify` is acceptable only for this installation check. Confirm that
    each WAV and JSON report exists, then remove only the temporary smoke-test
    files.
11. Report the installed skill path, isolated runtime path, selected
    capabilities, installed model IDs and revisions, provider, actual GPU or
    CPU device, fallback behavior, and the exact command for my first real
    generation.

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

## Choose capabilities

The installer treats these as separate capabilities. Choose only what you
need now. You can add another capability later.

| Capability | What it installs | Use it for |
| --- | --- | --- |
| `fast` | fastText plus an optional Kokoro or Supertonic provider | Low-latency preset voices |
| `reference-cloning` | Qwen3-TTS 12Hz 1.7B Base | Good Generation with an authorized reference |
| `voice-design` | Qwen3-TTS 12Hz 1.7B VoiceDesign | Creating original synthetic voice candidates |

Fast Generation detects the language once from the complete text. The
compressed fastText classifier runs on CPU. Kokoro and Supertonic prefer the
GPU and retry on CPU if GPU setup or inference fails.

Good Generation always synthesizes through Qwen Base and a stable local
reference profile. That reference can come from an authorized recording or
from a synthetic candidate created once with Qwen VoiceDesign. The profile
binds the selected audio, exact transcript, provenance, and authorization
record by hash. This mode requires a CUDA GPU with BF16 support and does not
fall back to CPU.

VoiceDesign is independent of Base. Selecting `voice-design` downloads only
the VoiceDesign checkpoint. To design a candidate and then use it for normal
Good Generation, select both `voice-design` and `reference-cloning`.

## Manual installation

You need Git, Python, and [uv](https://docs.astral.sh/uv/). The installer uses
uv to create a Python 3.12 runtime under
`~/.cache/generate-voice-audio`. It does not install packages into your global
Python environment.

### Windows

```powershell
git clone https://github.com/maystudios/generate-voice-audio.git
cd generate-voice-audio
.\install.ps1 `
  -Features fast,reference-cloning `
  -FastProvider auto `
  -Target all `
  -Plan

# Run this only after reviewing and approving the plan.
.\install.ps1 `
  -Features fast,reference-cloning `
  -FastProvider auto `
  -Target all `
  -ConfirmDownload
```

### Linux and macOS

```bash
git clone https://github.com/maystudios/generate-voice-audio.git
cd generate-voice-audio
python3 install.py \
  --features fast reference-cloning \
  --fast-provider auto \
  --target all \
  --plan

# Run this only after reviewing and approving the plan.
python3 install.py \
  --features fast reference-cloning \
  --fast-provider auto \
  --target all \
  --confirm-download
```

`--target all` installs the skill in the standard personal directories for
Codex, Claude Code, and shared agent skills. To install only one copy, use
`codex`, `claude`, or `agents`.

For another agent, pass its exact skill destination:

```bash
python3 install.py \
  --features fast \
  --fast-provider auto \
  --target custom \
  --skill-dir "/absolute/path/to/skills/generate-voice-audio" \
  --plan
```

You can repeat `--skill-dir` or combine it with a standard target. Existing
skill folders are moved to timestamped backups before replacement.

For a Fast-only install, use:

```bash
python3 install.py \
  --features fast \
  --fast-provider auto \
  --target all \
  --plan
```

`--plan` never changes the runtime. The installer also refuses to mutate
anything without `--confirm-download`. Run `python install.py --help` to see
the runtime and profile options. The plan also states whether the isolated
Python 3.12 runtime already exists. If it does not, uv may obtain a managed
Python build as part of the approved installation.

## Manage capabilities and downloads later

The installed launcher has a model manager. It can inspect the current state,
show a download plan, download missing assets, or replace the active feature
selection.

```powershell
$voice = "$HOME\.codex\skills\generate-voice-audio\scripts\run.py"

python $voice models status

python $voice models plan `
  --features fast,reference-cloning `
  --fast-provider auto

python $voice models ensure `
  --features reference-cloning `
  --fast-provider auto `
  --confirm-download

python $voice models select `
  --features fast,reference-cloning `
  --fast-provider auto `
  --confirm-download
```

The same commands work in Bash:

```bash
voice="$HOME/.codex/skills/generate-voice-audio/scripts/run.py"

python3 "$voice" models status
python3 "$voice" models plan \
  --features fast,voice-design \
  --fast-provider auto
python3 "$voice" models select \
  --features fast,voice-design \
  --fast-provider auto \
  --confirm-download
```

`models ensure` installs missing packages and assets without changing the
active selection. `models select` makes the supplied list the complete active
selection. It does not add to the old list. When adding a capability, pass
every capability you still want:

```powershell
# Keep Fast Generation active while adding Qwen Base.
python $voice models plan `
  --features fast,reference-cloning `
  --fast-provider auto

# Run only after approving the plan.
python $voice models select `
  --features fast,reference-cloning `
  --fast-provider auto `
  --confirm-download
```

The manager downloads only missing assets and reuses validated snapshots.
Changing the active selection does not delete old models, packages, profiles,
or recordings. During an approved install it reports when package setup starts,
when each model download starts, where it is staged, and when it is ready.
There is no automatic cleanup command.

### Managed model catalog

The plan prints the source, pinned revision, target, and estimated download
size before any network transfer.

| Asset | Official source | Pinned revision | Approximate size |
| --- | --- | --- | --- |
| fastText language ID | `https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz` | SHA-256 `8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83` | 0.9 MB |
| Kokoro | `hexgrad/Kokoro-82M` | `f3ff3571791e39611d31c381e3a41a3af07b4987` | 347 MiB |
| Supertonic 3 | `Supertone/supertonic-3` | `724fb5abbf5502583fb520898d45929e62f02c0b` | 385 MiB |
| Qwen Base | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `fd4b254389122332181a7c3db7f27e918eec64e3` | 4.23 GiB |
| Qwen VoiceDesign | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | `5ecdb67327fd37bb2e042aab12ff7391903235d3` | 4.21 GiB |

Package downloads can add to these estimates. The manager stages each model,
checks its required files, and records it only after the download completes.
It will not overwrite a conflicting managed directory.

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

With `--fast-provider auto`, the installer downloads only the official
compressed fastText `lid.176.ftz` classifier. It does not install Kokoro,
Supertonic, or their weights yet. Language detection stays on CPU because the
classifier is smaller than one megabyte.

With `--fast-provider auto`, Kokoro handles English, Spanish, French, Hindi,
Italian, Japanese, Portuguese, and Chinese. Supertonic handles German and the
remaining supported languages. A language outside both provider lists uses
Supertonic's language-neutral mode and keeps the detected label in the report.

The first generation detects the full text language, chooses one provider,
and checks for its managed local snapshot. If that provider is missing, the
command prints a confirmation plan and exits without downloading. Review the
plan, then rerun the same generation command with
`--confirm-model-download`:

```powershell
python "$HOME\.codex\skills\generate-voice-audio\scripts\run.py" `
  generate `
  --quality fast `
  --fast-provider auto `
  --language auto `
  --text-file "C:\work\german.txt" `
  --output "C:\work\german.wav" `
  --confirm-model-download
```

That confirmation covers only the provider selected for the detected
language. Later runs use the local snapshot. Provider libraries receive
explicit local model paths, and Supertonic runs with automatic downloading
disabled.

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

Qwen has two independent capabilities:

1. `reference-cloning` installs Base. Use it with a clean recording you are
   authorized to use.
2. `voice-design` installs VoiceDesign. Use it to create original synthetic
   candidates from a description.

VoiceDesign can create candidates without Base. Normal Good Generation always
uses a hash-bound Base profile, so using a designed candidate for narration
requires `reference-cloning` too. Add it later with `models plan` followed by
`models select` or `models ensure`; do not assume that VoiceDesign installed
it.

Base is the voice-cloning checkpoint and does not accept a free-form voice
description. Descriptions belong to the separate
`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` checkpoint. See the official
[Base model card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) and
[VoiceDesign model card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign).

Before starting, decide the language and whether the result may be used
privately, publicly, or commercially. Keep recordings, transcripts, reports,
profiles, and authorization records outside this repository.

### Use an authorized recording

Start with roughly 10 to 20 seconds of clean, uninterrupted, single-speaker
audio. The setup accepts up to 60 seconds by default, but a longer recording
is not automatically better. Supply a UTF-8 file containing the exact words
spoken in the recording. The
[Qwen recording guide](https://www.alibabacloud.com/help/en/model-studio/voice-cloning-user-guide)
contains the source recording requirements.

```powershell
python "$HOME\.codex\skills\generate-voice-audio\scripts\run.py" `
  create-qwen-profile `
  --source-kind authorized_recording `
  --reference-audio "C:\voices\reference.wav" `
  --reference-text-file "C:\voices\reference.txt" `
  --profile-output "C:\voices\profile.json" `
  --consent-output "C:\voices\authorization.json" `
  --profile-id "my-authorized-voice" `
  --label "My authorized voice" `
  --language de `
  --authorization "I own this performance and authorize private local TTS use." `
  --confirm-rights `
  --set-default
```

Add `--allow-public` or `--allow-commercial` only when the actual
authorization covers that scope.

### Design an original voice

Voice descriptions work best when they are concise and specific about
apparent age, gender presentation, pitch, pace, timbre, articulation,
emotional range, and use case. Do not name or request imitation of a real
person. The bundled German default is:

> A calm, composed middle-aged male German narrator with a warm, deep and
> resonant baritone, medium-low pitch, a steady medium speaking pace, clear
> and precise articulation, restrained natural emotion, and a confident,
> trustworthy delivery, suited for technical explanations, audiobook
> reading, and documentary narration.

The same prompt is available as
[`examples/german-narrator-description.txt`](examples/german-narrator-description.txt).

Generate one to three candidates:

```powershell
python "$HOME\.codex\skills\generate-voice-audio\scripts\run.py" `
  design-voice `
  --use-default-description `
  --language de `
  --output "C:\voices\german-narrator.wav" `
  --candidates 3 `
  --confirm-no-identifiable-imitation
```

Use `--voice-description` or `--voice-description-file` instead of
`--use-default-description` for a custom voice. Listen to every candidate and
choose one yourself. The command also writes one exact `.reference.txt` file
and a `.design.json` provenance report.

Turn the selected candidate into a stable Base profile:

```powershell
python "$HOME\.codex\skills\generate-voice-audio\scripts\run.py" `
  create-qwen-profile `
  --source-kind qwen_voice_design `
  --reference-audio "C:\voices\german-narrator-02.wav" `
  --reference-text-file "C:\voices\german-narrator.reference.txt" `
  --design-report "C:\voices\german-narrator.design.json" `
  --profile-output "C:\voices\profile.json" `
  --consent-output "C:\voices\authorization.json" `
  --profile-id "german-narrator" `
  --label "German narrator" `
  --language de `
  --confirm-no-identifiable-imitation `
  --set-default
```

The design checkpoint is used only for setup. Normal narration continues
through Base with the reviewed, hash-bound reference, avoiding a freshly
redesigned voice for every segment.

### Validate and use the profile

```powershell
python "$HOME\.codex\skills\generate-voice-audio\scripts\run.py" `
  doctor `
  --quality good `
  --device cuda:0 `
  --profile "C:\voices\profile.json"

python "$HOME\.codex\skills\generate-voice-audio\scripts\run.py" `
  generate `
  --quality good `
  --profile "C:\voices\profile.json" `
  --text-file "C:\work\narration.txt" `
  --output "C:\work\narration.wav"
```

For manual profile construction, see
[`examples/qwen-profile.example.json`](examples/qwen-profile.example.json) and
[`examples/consent.example.json`](examples/consent.example.json). Replace
every placeholder and do not bypass the hash or authorization checks.

Set `GENERATE_VOICE_AUDIO_PROFILE` to use the same profile by default. On
Windows, the installer can record that local path:

```powershell
.\install.ps1 `
  -Features reference-cloning `
  -Target codex `
  -DefaultProfile "C:\voices\profile.json" `
  -Plan
```

After reviewing the plan, repeat it with `-ConfirmDownload`. The installer
writes only the resolved path to the machine-local runtime configuration. It
does not copy the profile or voice files into the skill.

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
download Python packages, the verified fastText classifier, and approved
upstream model files. Every managed download needs a displayed plan followed
by `--confirm-download` or `--confirm-model-download`. Provider code does not
start an undisclosed model download. The repository itself contains no model
weights.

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
