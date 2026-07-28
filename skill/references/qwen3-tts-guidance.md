# Qwen3-TTS operating guidance

## Contents

- Evidence boundary
- Reference voice
- Target-text segmentation
- Generation limits
- Fidelity checks
- Rights and distribution
- Sources

## Evidence boundary

There is no official universal optimum for one target-text take or a reference
recording. Treat the durations below as operational defaults, not model
guarantees.

The official Qwen repository describes the 1.7B Base checkpoint as supporting
voice cloning from a three-second reference. It documents
`create_voice_clone_prompt` for reusing one extracted prompt across multiple
generations. It does not claim that three seconds is always the
highest-quality reference or publish one best target-take duration.

## Reference voice

Prefer a clean, owned recording in the target language with an exact
transcript. As a portable starting range, test 10–30 seconds.

The runner allows up to 60 seconds by default as a conservative operational
ceiling. The pinned `qwen-tts==0.1.1` path processes the full reference; it
does not silently trim long input. Require
`--allow-long-reference-experiment` above the ceiling and treat the result as
experimental until it passes transcription and listening review.

## Target-text segmentation

Use a 10-second target, 4-second soft minimum, and 18-second hard operational
maximum by default. Split first at paragraph and sentence boundaries, then at
clauses, commas, and whitespace. Preserve all non-whitespace text.

This range balances two risks:

- Longer takes reduce audible seams and can improve prosodic continuity.
- Shorter takes isolate retries and reduce rate drift, repetition, omitted
  endings, and token-cap runaway.

An issue filed against the Base checkpoint reported increasing speaking speed
above roughly 100 characters on one setup. It was closed as inactive and is
not an official limit, so use it only as weak evidence for conservative
defaults. Calibrate with the actual voice, language, punctuation, and terms.

## Generation limits

The pinned checkpoint's `generation_config.json` contains
`max_new_tokens: 8192`. That is a permissive model ceiling, not a recommended
single-take budget. The bundled runner estimates duration from text, converts
it to the checkpoint's 13-position-per-second clock, adds safety margin, and
caps automatic takes at 512 codec tokens. It rejects output using at least
97% of the selected budget.

The checkpoint exposes 32,768 talker positions and the tokenizer operates at
roughly 12.5 codec frames per second. Architectural context size does not
guarantee stable speech over that entire horizon. Never infer a quality-safe
audio duration from the context window alone.

Load `Qwen3TTSModel` once and call `create_voice_clone_prompt` once. Reuse that
prompt for every segment. Fix Python, NumPy, Torch, and CUDA seeds immediately
before each take, and derive each segment seed from one recorded base seed.

## Fidelity checks

The target text is passed to Qwen without rewriting. Generated speech can
still mispronounce, omit, or repeat content. Run local Whisper
large-v3-turbo after assembly and require at least 0.98 naive normalized word
accuracy for automatic acceptance.

Whisper verification is diagnostic:

- It does not prove perfect pronunciation.
- It is not forced alignment.
- It may disagree on punctuation, compounds, names, numbers, or technical
  notation.
- Listen to seams and critical terms before distribution.

## Rights and distribution

Qwen3-TTS code and released checkpoints are Apache-2.0, but the model license
does not grant voice, performance, privacy, or publicity rights. Keep
reference audio and consent evidence outside the skill. Block public or
commercial output unless the selected local profile explicitly authorizes
that scope.

## Sources

- Official Qwen3-TTS repository and voice-clone API:
  <https://github.com/QwenLM/Qwen3-TTS>
- Official 1.7B Base model card:
  <https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base>
- Pinned model configuration:
  <https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/blob/fd4b254389122332181a7c3db7f27e918eec64e3/config.json>
- Qwen3-TTS technical report:
  <https://arxiv.org/abs/2601.15621>
- User-reported long-text rate drift:
  <https://github.com/QwenLM/Qwen3-TTS/issues/239>
