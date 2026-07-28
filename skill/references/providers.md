# Provider and routing guidance

## Contents

- Quality modes
- Managed capabilities and downloads
- Language detection
- Fast provider routing
- Hardware policy
- Voices and rights
- Sources

## Quality modes

`good` always synthesizes with `Qwen/Qwen3-TTS-12Hz-1.7B-Base` and a stable
local reference profile. The reference may be an authorized recording or a
reviewed synthetic candidate. Base does not accept a free-form voice
description.

`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` is a separate setup checkpoint. It can
create candidates without Base. If the user chooses a candidate for normal
Good Generation, install the separate `reference-cloning` capability and
create a Base profile from that candidate. Qwen officially supports Chinese,
English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, and
Italian. Keep voice material outside the skill and require a hash-bound
authorization record.

`fast` uses preset or prebuilt voice profiles. It does not accept arbitrary
reference audio:

- Kokoro is an 82M-parameter Apache-2.0 model with fixed downloadable voices.
- Supertonic 3 is a 99M-parameter ONNX model supporting 31 languages. Its
  sample code is MIT; model weights are OpenRAIL-M. The open local repository
  uses presets or a Voice Builder JSON, not arbitrary zero-shot cloning.

## Managed capabilities and downloads

The runtime manages three independent features:

- `fast`: fastText plus a provider selected by language or by the user.
- `reference-cloning`: Qwen Base only.
- `voice-design`: Qwen VoiceDesign only.

Use `models plan` before every new feature or provider download. It is
read-only. `models ensure --confirm-download` acquires missing packages and
assets without changing the active feature selection. `models select
--confirm-download` acquires missing assets and replaces the active selection
with the supplied list. Always pass every feature that should remain active.

The manager pins these assets:

| Key | Model or source | Revision | Approximate size |
| --- | --- | --- | --- |
| `fasttext-lid` | `https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz` | SHA-256 `8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83` | 938,013 bytes |
| `kokoro` | `hexgrad/Kokoro-82M` | `f3ff3571791e39611d31c381e3a41a3af07b4987` | 347 MiB |
| `supertonic-3` | `Supertone/supertonic-3` | `724fb5abbf5502583fb520898d45929e62f02c0b` | 385 MiB |
| `qwen-base` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `fd4b254389122332181a7c3db7f27e918eec64e3` | 4.23 GiB |
| `qwen-voice-design` | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | `5ecdb67327fd37bb2e042aab12ff7391903235d3` | 4.21 GiB |

Package downloads add to the snapshot estimates. Downloads go to a staging
path, required files are checked, and the final target is promoted only after
validation. A conflicting target is never overwritten. Deselecting a feature
does not delete its model, packages, profile, or recordings.

With Fast provider `auto`, initial setup installs only the fastText classifier
and its small runtime package group. The first target text determines Kokoro
or Supertonic. If the routed provider is missing, generation prints the exact
provider plan and stops. After the user approves it, rerun that same command
with `--confirm-model-download`.

Provider code must use the managed local snapshot. Do not rely on library
defaults that contact Hugging Face. Supertonic must keep `auto_download=False`.

## Language detection

Use the official compressed fastText `lid.176.ftz` model:

- URL:
  `https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz`
- SHA-256:
  `8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83`
- Observed size: 938,013 bytes.

Run it on CPU. For a sub-megabyte classifier, GPU transfer and initialization
overhead would dominate inference. Detect once from the complete target text,
not independently per segment.

## Fast provider routing

With `--fast-provider auto`, use Kokoro for:

`en`, `es`, `fr`, `hi`, `it`, `ja`, `pt`, `zh`.

Use Supertonic for all other languages. Supertonic 3 officially supports:

`ar`, `bg`, `hr`, `cs`, `da`, `nl`, `en`, `et`, `fi`, `fr`, `de`, `el`,
`hi`, `hu`, `id`, `it`, `ja`, `ko`, `lv`, `lt`, `pl`, `pt`, `ro`, `ru`,
`sk`, `sl`, `es`, `sv`, `tr`, `uk`, `vi`.

For a fastText language outside both sets, route to Supertonic with its
language-agnostic `na` mode and retain the detected label in the report.

Kokoro's non-English frontends may require eSpeak NG. If a frontend is not
available, choose Supertonic explicitly rather than passing text through the
wrong Kokoro language code.

## Hardware policy

Good Generation uses Qwen in BF16 on an explicit `cuda:<index>` device. The
production path does not fall back to CPU. Its doctor command must validate
the pinned `qwen-tts` package, Qwen import, CUDA device, and BF16 support.

`--hardware auto` and `--hardware cuda` both prefer GPU and retry on CPU after
initialization or inference failure. `--hardware cpu` never initializes CUDA.

Kokoro uses Torch. Supertonic uses ONNX Runtime with:

1. `CUDAExecutionProvider`
2. `CPUExecutionProvider`

Use heuristic cuDNN convolution search to avoid a long first-run exhaustive
autotune. Import Torch before ONNX Runtime so its matching CUDA/cuDNN libraries
can be preloaded.

Always record the actual device/provider in the generation report.

## Voices and rights

Qwen Base reference audio needs an exact transcript for the default
transcript-bound cloning path. Recommend 10 to 20 seconds of clean,
single-speaker speech and treat 60 seconds as the default maximum. A
VoiceDesign description should specify voice traits without naming an
identifiable person. The selected synthetic candidate, description, preview
script, model provenance, and hashes remain linked in the design report and
profile.

Kokoro voice selection must match its language prefix. `auto` selects a known
language-matched preset. Kokoro does not clone an arbitrary reference file.

Supertonic accepts official presets such as `M1` and an optional Voice Builder
JSON. A Voice Builder file is not equivalent to arbitrary local zero-shot
cloning and has its own account and licensing terms.

Do not imply that open model weights grant publicity, privacy, performance, or
voice rights. Inspect the selected voice's terms before distribution.

## Sources

- Qwen3-TTS:
  <https://github.com/QwenLM/Qwen3-TTS>
- Qwen VoiceDesign:
  <https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign>
- Kokoro:
  <https://github.com/hexgrad/kokoro>
- Kokoro model:
  <https://huggingface.co/hexgrad/Kokoro-82M>
- Supertonic:
  <https://github.com/supertone-inc/supertonic>
- fastText language identification:
  <https://fasttext.cc/docs/en/language-identification.html>
