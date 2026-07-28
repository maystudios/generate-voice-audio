---
name: generate-voice-audio
description: Generate a finished local WAV from supplied text with either Good Generation (Qwen3-TTS 12Hz 1.7B Base plus an authorized reference voice) or Fast Generation (CPU fastText language detection with GPU-first Kokoro/Supertonic 3 routing and CPU fallback), deterministic segmentation, sample-accurate assembly, provenance reports, and optional local Whisper fidelity verification. Use for narration, articles, dialogue, audiobook passages, cloned-voice TTS, multilingual preset-voice TTS, or reproducible long-form spoken audio.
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

## Select generation quality

- Use `--quality good` for maximum voice similarity and reading quality.
  This loads Qwen3-TTS 12Hz 1.7B Base and requires an authorized local voice
  profile with a hash-bound reference recording, exact transcript, and consent
  record.
- Use `--quality fast` for low-latency preset voices. Detect the complete
  text language once with the 938-kB fastText `lid.176.ftz` model on CPU.
  `--fast-provider auto` selects Kokoro for a supported language and
  Supertonic 3 otherwise. Both prefer GPU with `--hardware auto` and retry on
  CPU if GPU initialization or inference fails.
- Override Fast routing with `--fast-provider kokoro|supertonic` only when the
  requested model supports the detected or explicit language. Unsupported
  Kokoro input routes to Supertonic instead of being pronounced with the wrong
  language frontend.

Read `references/providers.md` before changing routing, voices, supported
languages, hardware policy, or dependency pins. Read
`references/qwen3-tts-guidance.md` before changing Qwen reference length,
segment duration, token budget, sampling, or distribution policy.

## Workflow

1. Preserve target wording exactly. Do not paraphrase, translate, expand
   symbols, or silently correct it.
2. Run the matching doctor once per session:

```powershell
python "<skill-root>\scripts\run.py" doctor --quality fast
python "<skill-root>\scripts\run.py" doctor --quality good --profile "C:\absolute\profile.json"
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

Good Generation requires a local recording, exact transcript, and consent
record bound to the reference hash. Use only the user's own voice, a properly
licensed preset, a consenting performer, or a non-identifiable synthetic
voice. Never clone an identifiable person merely because a recording is
accessible.

Fast Generation uses upstream preset voices or an explicitly supplied
Supertonic Voice Builder profile. It does not turn arbitrary reference audio
into a Kokoro or Supertonic clone. Check each model and voice license before
public or commercial distribution.
