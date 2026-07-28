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
5. Ask whether I want Fast Generation, Good Generation, or both. If my choice
   includes Good Generation, also ask me to choose one setup option:
   A. I already have a clean reference recording that I own or am explicitly
      authorized to use.
   B. I want Qwen to design a new, original synthetic voice from a description.
   C. Skip Good Generation configuration for now.

   For A, ask for the recording path, an exact transcript file, its language,
   the permitted private/public/commercial scope, and an explicit confirmation
   that I have the necessary voice and performance rights. Recommend 10 to 20
   seconds of clear, single-speaker audio. Explain that 60 seconds is the
   supported safety maximum, not a required or automatically better length.

   For B, ask for the target language, intended distribution scope, and either
   my own voice description or permission to use this default:
   "A calm, composed middle-aged male German narrator with a warm, deep and
   resonant baritone, medium-low pitch, a steady medium speaking pace, clear
   and precise articulation, restrained natural emotion, and a confident,
   trustworthy delivery, suited for technical explanations, audiobook
   reading, and documentary narration."
   Also require confirmation that the voice must not imitate an identifiable
   person. Ask whether to use the bundled preview script or a custom script
   containing representative names and technical terms. Generate up to three
   short candidates with the official
   Qwen3-TTS-12Hz-1.7B-VoiceDesign model, let me listen and choose one, then
   turn only the selected candidate into a stable
   Qwen3-TTS-12Hz-1.7B-Base clone profile. Never pass a free-form voice
   description to the Base model and never choose a candidate for me.

   Ask which CUDA device to use if the machine has more than one, and whether
   the final profile should become the default. Good Generation requires CUDA
   with BF16 support and has no CPU fallback. Before downloading either Qwen checkpoint, state the exact model ID,
   official source, approximate download size, and local destination, then ask
   for permission. Do not infer rights, consent, distribution scope, or a
   voice description from silence.
6. Install only the selected component or components. Use install.ps1 on
   Windows or install.py on other systems. Select only the skill target used
   by this environment. The equivalent Python command is:
   python install.py --components <fast|good|all> --target <codex|claude|agents>
7. Run the installed portable launcher, not a source-tree shortcut.
8. If I selected Good option A or B, use the installed `create-qwen-profile` or
   `design-voice` workflow, validate the resulting profile with
   `doctor --quality good`, and keep all recordings, transcripts, profiles,
   reports, and consent records outside the cloned repository and installed
   skill directory.
9. Run `doctor` and generate one short smoke-test WAV for each configured mode
   in a temporary directory. `--no-verify` is acceptable only for this
   installation check. Confirm that each WAV and JSON report exists, then
   remove only the temporary smoke-test files.
10. Report the installed skill path, isolated runtime path, selected provider,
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
| `good` | Voice similarity and reading quality matter more than startup time | Qwen3-TTS 12Hz 1.7B Base | An authorized recording or a reviewed Qwen VoiceDesign candidate |

Fast Generation detects the language once from the complete text. The
compressed fastText classifier runs on CPU. Kokoro and Supertonic prefer the
GPU and retry on CPU if GPU setup or inference fails.

Good Generation always synthesizes through Qwen Base and a stable local
reference profile. That reference can come from an authorized recording or
from a synthetic candidate created once with Qwen VoiceDesign. The profile
binds the selected audio, exact transcript, provenance, and authorization
record by hash. This mode requires a CUDA GPU with BF16 support and does not
fall back to CPU.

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

Good Generation has two setup paths, but one stable synthesis path:

1. Use a clean recording you are authorized to use.
2. Ask Qwen VoiceDesign to create an original synthetic candidate, review it,
   and use the selected candidate as the reference.

Both paths end in a hash-bound profile for
`Qwen/Qwen3-TTS-12Hz-1.7B-Base`. Base is the voice-cloning checkpoint; it does
not accept a free-form voice description. Descriptions belong to the separate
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
  --base-model-path "C:\models\Qwen3-TTS-12Hz-1.7B-Base" `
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
  --voice-design-model-path "C:\models\Qwen3-TTS-12Hz-1.7B-VoiceDesign" `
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
  --base-model-path "C:\models\Qwen3-TTS-12Hz-1.7B-Base" `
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
