# Qwen3-TTS operating guidance

## Contents

- Evidence boundary
- Model boundary
- Reference voice
- Voice descriptions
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

## Model boundary

The official 1.7B checkpoints have different jobs:

- `Qwen/Qwen3-TTS-12Hz-1.7B-Base` performs voice cloning from reference
  audio. It supports `create_voice_clone_prompt` and `generate_voice_clone`.
  It does not accept a free-form voice description.
- `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` creates a voice from text plus an
  `instruct` description through `generate_voice_design`.
- `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` uses supported preset speakers and is
  not the profile path used by this skill.

For a described voice, use VoiceDesign once to create one to three short
reference candidates. Let the user listen and select one, then create a
hash-bound Base clone profile from the selected WAV and its exact generated
transcript. Do not invoke VoiceDesign independently for every narration
segment; separately sampled voices can drift.

## Reference voice

Prefer a clean, owned recording in the target language with an exact
transcript. As a portable starting range, test 10–20 seconds. The official
recording guide recommends clear, continuous, single-speaker speech with no
music or background voices, a normal pace, short pauses, and at least 24 kHz
mono audio.

The runner allows up to 60 seconds by default as a conservative operational
ceiling, not as a required length or quality target. The pinned
`qwen-tts==0.1.1` path processes the full reference; it does not silently trim
long input. Require
`--allow-long-reference-experiment` above the ceiling and treat the result as
experimental until it passes transcription and listening review.

## Voice descriptions

No single description is guaranteed to produce the best voice. Keep the
instruction concise, concrete, and internally consistent. Describe:

- apparent age and gender presentation;
- pitch and vocal range;
- pace and rhythm;
- timbre and resonance;
- articulation and pronunciation;
- emotional intensity;
- intended use, such as technical explanation or audiobook narration.

Do not name a real person or request an identifiable imitation. Treat
recording cleanliness and “studio quality” as output-review criteria rather
than relying on those vague phrases to define the voice.

The bundled German default is:

> A calm, composed middle-aged male German narrator with a warm, deep and
> resonant baritone, medium-low pitch, a steady medium speaking pace, clear
> and precise articulation, restrained natural emotion, and a confident,
> trustworthy delivery, suited for technical explanations, audiobook
> reading, and documentary narration.

Use the natural-language description as `instruct`, the exact preview script
as `text`, and the full Qwen language name such as `German` as `language`.
Generate candidates with `non_streaming_mode=True`, record the seed and
sampling values, and retain the design report. The selected reference must
remain traceable to that report by SHA-256.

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
- Official 1.7B VoiceDesign model card:
  <https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign>
- Official Python implementation:
  <https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/inference/qwen3_tts_model.py>
- Official voice-design guide:
  <https://www.alibabacloud.com/help/en/model-studio/voice-design-user-guide>
- Official voice-cloning and recording guide:
  <https://www.alibabacloud.com/help/en/model-studio/voice-cloning-user-guide>
- Pinned model configuration:
  <https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/blob/fd4b254389122332181a7c3db7f27e918eec64e3/config.json>
- Qwen3-TTS technical report:
  <https://arxiv.org/abs/2601.15621>
- User-reported long-text rate drift:
  <https://github.com/QwenLM/Qwen3-TTS/issues/239>
