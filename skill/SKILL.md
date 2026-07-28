---
name: generate-voice-audio
description: Generate a finished local WAV from supplied text with either Good Generation (Qwen3-TTS 12Hz 1.7B Base with an authorized recording or a reviewed Qwen VoiceDesign reference) or Fast Generation (CPU fastText language detection with GPU-first Kokoro/Supertonic 3 routing and CPU fallback), deterministic segmentation, sample-accurate assembly, provenance reports, and optional local Whisper fidelity verification. Use for narration, articles, dialogue, audiobook passages, cloned or designed-voice TTS, multilingual preset-voice TTS, or reproducible long-form spoken audio.
---

# Generate Voice Audio

Turn exact supplied text into one mono PCM WAV. Keep model weights, reference
voices, transcripts, and consent evidence outside the skill.

## Runtime

Use `scripts/run.py` as the portable entry point. It resolves the isolated
runtime written by the repository installer, then launches
`scripts/generate_voice_audio.py`.

```powershell
python "<skill-root>\scripts\run.py" --help
```

Inspect `--help` before first use in an environment.

## Check installed capabilities

The runtime has three independent feature flags:

- `fast`: fastText language detection and a Kokoro or Supertonic preset voice.
- `reference-cloning`: Qwen Base for an authorized reference recording.
- `voice-design`: Qwen VoiceDesign for original synthetic candidates.

Run the read-only status command before assuming a model is available:

```powershell
python "<skill-root>\scripts\run.py" models status
```

To add or change a capability, show a read-only plan first:

```powershell
python "<skill-root>\scripts\run.py" models plan `
  --features fast,reference-cloning `
  --fast-provider auto
```

The plan names every source, pinned revision, target, approximate size, and
missing package group. Show it to the user and obtain permission before a
mutating command. Then use one of these:

```powershell
# Download missing assets without changing the active feature selection.
python "<skill-root>\scripts\run.py" models ensure `
  --features reference-cloning `
  --confirm-download

# Download missing assets and replace the active feature selection.
python "<skill-root>\scripts\run.py" models select `
  --features fast,reference-cloning `
  --fast-provider auto `
  --confirm-download
```

`models select` replaces the active list. Pass every feature that should
remain active. It never deletes old model snapshots, packages, profiles, or
recordings.

VoiceDesign and Base are separate checkpoints. `voice-design` must not imply
`reference-cloning`, and `reference-cloning` must not imply `voice-design`.
If the user wants to design a candidate and then use it for normal Good
Generation, plan and select both capabilities.

## Select generation quality

- Use `--quality good` for maximum voice similarity and reading quality.
  This loads Qwen3-TTS 12Hz 1.7B Base and requires a local voice profile with
  a hash-bound reference recording, exact transcript, and authorization
  record. The reference may be an authorized recording or a synthetic
  candidate created once with Qwen VoiceDesign and selected by the user. Good
  Generation requires a CUDA device with BF16 support and has no CPU fallback.
- Use `--quality fast` for low-latency preset voices. Detect the complete
  text language once with the 938-kB fastText `lid.176.ftz` model on CPU.
  `--fast-provider auto` selects Kokoro for a supported language and
  Supertonic 3 otherwise. Both prefer GPU with `--hardware auto` and retry on
  CPU if GPU initialization or inference fails.
- A Fast install with provider `auto` contains only fastText at first. The
  first generation detects the language and prints the exact routed-provider
  plan if its model is missing. Do not add `--confirm-model-download` until
  the user approves that plan. Rerun the same generation command with the flag
  after approval.
- Override Fast routing with `--fast-provider kokoro|supertonic` only when the
  requested model supports the detected or explicit language. Unsupported
  Kokoro input routes to Supertonic instead of being pronounced with the wrong
  language frontend.
- Do not allow Kokoro, Supertonic, or Qwen libraries to download models
  implicitly. Use only explicit paths or snapshots recorded by the model
  manager.

Read `references/providers.md` before changing routing, voices, supported
languages, hardware policy, or dependency pins. Read
`references/qwen3-tts-guidance.md` before changing Qwen reference length,
VoiceDesign prompts, segment duration, token budget, sampling, or distribution
policy.

## Configure Good Generation

Before configuring Qwen, ask whether the user:

1. has a clean reference recording they own or are explicitly authorized to
   use;
2. wants Qwen to design an original synthetic voice; or
3. wants to leave Good Generation unconfigured.

Do not infer a choice, rights, distribution scope, or voice description.
Before downloading a Qwen checkpoint, run the matching read-only plan, show
the model ID, source, pinned revision, approximate size, and destination, then
obtain permission:

```powershell
python "<skill-root>\scripts\run.py" models plan --features reference-cloning
python "<skill-root>\scripts\run.py" models plan --features voice-design
```

These are independent plans. Do not download Base merely because the user
wants to audition designed voices. If the user later chooses a candidate and
wants a stable Good Generation profile, show a new `reference-cloning` plan
and ask before adding Base.

For an existing recording:

- Recommend 10 to 20 seconds of clean, continuous, single-speaker speech. Treat
  60 seconds as the default maximum, not a target.
- Require an exact UTF-8 transcript file, the recording language, intended
  private/public/commercial scope, a concrete authorization statement, and an
  explicit rights confirmation.
- Create the profile with `create-qwen-profile --source-kind
  authorized_recording`. Never treat local file access as consent.

For a described voice:

- Ask for the language and a concise description covering apparent age,
  gender presentation, pitch, pace, timbre, articulation, emotion, and use
  case. Never request imitation of an identifiable person. Use the bundled
  gendered default only after the user explicitly accepts it.
- If the user accepts a default German narrator, use
  `--use-default-description`.
- Ask whether to use the bundled preview text or a supplied preview script
  containing representative names and technical terms.
- Generate one to three candidates with
  `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`, return the WAVs for listening, and
  wait for the user to choose one.
- Create the final profile from only the selected WAV, generated transcript,
  and design report with `create-qwen-profile --source-kind
  qwen_voice_design --confirm-no-identifiable-imitation`.

For either setup path, ask for the private/public/commercial scope, the CUDA
device when more than one is available, and whether the finished profile
should become the runtime default.

Keep the model boundary explicit: Base clones a reference and does not accept
a free-form voice description. VoiceDesign creates the candidate only during
setup. Normal narration can use the selected candidate through Base only after
`reference-cloning` is installed and a profile has been created. This keeps
the voice stable between segments.

## Workflow

1. Preserve target wording exactly. Do not paraphrase, translate, expand
   symbols, or silently correct it.
2. Run the matching doctor once per session:

```powershell
python "<skill-root>\scripts\run.py" doctor --quality fast
python "<skill-root>\scripts\run.py" doctor --quality good --device cuda:0 --profile "C:\absolute\profile.json"
```

3. For long or unusual text, run `plan` and inspect boundaries. The segmenter
   is deterministic and verifies that non-whitespace text did not change.
4. Run `generate`. Prefer `--text-file` beyond one short sentence.
5. Keep default 10-second target and 18-second maximum unless evidence for the
   chosen provider, language, and voice supports a change.
6. Require the default Whisper check for a claimed accepted result. Treat
   `status: needs_review`, exit code 3, or word accuracy below 0.98 as a failed
   fidelity gate. Whisper does not prove perfect pronunciation or alignment.
7. Return the WAV, generation JSON, and verification JSON. State duration,
   provider, detected language and confidence, actual hardware, segment count,
   and verified word accuracy.

## Commands

Fast automatic routing:

```powershell
python "<skill-root>\scripts\run.py" generate `
  --quality fast `
  --text-file "C:\absolute\script.txt" `
  --output "C:\absolute\narration.wav"
```

If automatic routing reports a missing provider, show its emitted plan to the
user. After approval, rerun that same command with
`--confirm-model-download`. This installs only the provider selected for the
detected language.

Fast explicit Supertonic:

```powershell
python "<skill-root>\scripts\run.py" generate `
  --quality fast `
  --fast-provider supertonic `
  --hardware auto `
  --language auto `
  --text-file "C:\absolute\script.txt" `
  --output "C:\absolute\narration.wav"
```

Good Qwen voice clone:

```powershell
python "<skill-root>\scripts\run.py" generate `
  --quality good `
  --profile "C:\absolute\authorized-profile.json" `
  --text-file "C:\absolute\script.txt" `
  --output "C:\absolute\narration.wav"
```

Create a profile from an authorized recording:

```powershell
python "<skill-root>\scripts\run.py" create-qwen-profile `
  --source-kind authorized_recording `
  --reference-audio "C:\absolute\reference.wav" `
  --reference-text-file "C:\absolute\reference.txt" `
  --profile-output "C:\absolute\profile.json" `
  --consent-output "C:\absolute\authorization.json" `
  --profile-id "authorized-voice" `
  --language de `
  --authorization "Concrete authorized scope supplied by the user." `
  --confirm-rights
```

Design candidates for a new German voice:

```powershell
python "<skill-root>\scripts\run.py" design-voice `
  --use-default-description `
  --language de `
  --output "C:\absolute\german-narrator.wav" `
  --candidates 3 `
  --confirm-no-identifiable-imitation
```

After the user selects a candidate:

```powershell
python "<skill-root>\scripts\run.py" create-qwen-profile `
  --source-kind qwen_voice_design `
  --reference-audio "C:\absolute\german-narrator-02.wav" `
  --reference-text-file "C:\absolute\german-narrator.reference.txt" `
  --design-report "C:\absolute\german-narrator.design.json" `
  --profile-output "C:\absolute\profile.json" `
  --consent-output "C:\absolute\authorization.json" `
  --profile-id "german-narrator" `
  --language de `
  --confirm-no-identifiable-imitation
```

Generation writes `narration.wav`, `narration.json`, and
`narration.verification.json`. Existing outputs are never replaced without
`--force`. Use `--keep-parts` only for listening review. Use `--no-verify` only
when the user explicitly accepts an unverified candidate or when diagnosing
generation.

## Repair

If fidelity fails:

1. Inspect reports for omissions, repetitions, truncation, numbers, acronyms,
   language misrouting, or seams.
2. Confirm the detected language and actual provider before changing sampling.
3. Retry with `--max-seconds 12 --target-seconds 8` for a long failed take.
4. For Good Generation, change the base seed only after confirming
   segmentation and profile integrity.
5. Keep at most three evaluated attempts.

Do not normalize, denoise, compress, EQ, or time-stretch before the raw take
passes content review.

## Safety

Good Generation requires a local reference, exact transcript, and
authorization record bound to the reference hash. Use only the user's own
voice, a properly licensed preset, a consenting performer, or an original
non-identifiable synthetic voice. Never clone an identifiable person merely
because a recording is accessible, and never invent consent evidence.

Fast Generation uses upstream preset voices or an explicitly supplied
Supertonic Voice Builder profile. It does not turn arbitrary reference audio
into a Kokoro or Supertonic clone. Check each model and voice license before
public or commercial distribution.
