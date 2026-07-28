#!/usr/bin/env python3
"""Fast local TTS providers and CPU language routing.

The module intentionally keeps all model weights outside the skill. The
compact fastText language identifier and both provider snapshots live in the
managed skill runtime cache. Provider code never initiates its own network
download.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import tempfile
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


FASTTEXT_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
FASTTEXT_SHA256 = "8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83"
DEFAULT_FASTTEXT_MODEL = (
    Path.home() / ".cache" / "generate-voice-audio" / "models" / "lid.176.ftz"
)
TARGET_SAMPLE_RATE = 24000

KOKORO_LANGUAGE_CODES = {
    "en": "a",
    "es": "e",
    "fr": "f",
    "hi": "h",
    "it": "i",
    "ja": "j",
    "pt": "p",
    "zh": "z",
}
KOKORO_DEFAULT_VOICES = {
    "en": "af_heart",
    "es": "ef_dora",
    "fr": "ff_siwis",
    "hi": "hf_alpha",
    "it": "if_sara",
    "ja": "jf_alpha",
    "pt": "pf_dora",
    "zh": "zf_xiaobei",
}
SUPERTONIC_LANGUAGES = {
    "ar",
    "bg",
    "hr",
    "cs",
    "da",
    "nl",
    "en",
    "et",
    "fi",
    "fr",
    "de",
    "el",
    "hi",
    "hu",
    "id",
    "it",
    "ja",
    "ko",
    "lv",
    "lt",
    "pl",
    "pt",
    "ro",
    "ru",
    "sk",
    "sl",
    "es",
    "sv",
    "tr",
    "uk",
    "vi",
}
ALL_FAST_LANGUAGES = frozenset(KOKORO_LANGUAGE_CODES) | frozenset(
    SUPERTONIC_LANGUAGES
)


class FastTTSError(RuntimeError):
    """Raised when fast language detection or synthesis cannot proceed."""


@dataclass(frozen=True)
class FastAudio:
    pcm16: bytes
    sample_rate: int
    duration_seconds: float
    sha256: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_fasttext_model(path: Path, *, allow_download: bool) -> Path:
    """Validate or atomically download the official compressed language model."""

    destination = path.expanduser().resolve()
    if destination.is_file() and _sha256_file(destination) == FASTTEXT_SHA256:
        return destination
    if destination.exists():
        raise FastTTSError(
            f"fastText model exists but failed SHA-256 verification: {destination}"
        )
    if not allow_download:
        raise FastTTSError(
            f"fastText language model is missing: {destination}. "
            "Inspect the download first with `python skill/scripts/run.py models plan "
            "--features fast --fast-provider auto`, then run the matching "
            "`models ensure` command with `--confirm-download`."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}-",
        suffix=".download",
        dir=destination.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    handle.close()
    try:
        urllib.request.urlretrieve(FASTTEXT_URL, temporary)
        observed = _sha256_file(temporary)
        if observed != FASTTEXT_SHA256:
            raise FastTTSError(
                "downloaded fastText model failed SHA-256 verification: "
                f"expected {FASTTEXT_SHA256}, observed {observed}"
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


class LanguageDetector:
    """Lazy CPU-only fastText language detector."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path.expanduser().resolve()
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import fasttext  # type: ignore
        except ImportError as exc:
            raise FastTTSError(
                "fastText packages are not installed. Review `models plan "
                "--features fast --fast-provider auto`, then confirm the "
                "matching `models ensure`."
            ) from exc
        if not self.model_path.is_file():
            raise FastTTSError(f"fastText language model is missing: {self.model_path}")
        if _sha256_file(self.model_path) != FASTTEXT_SHA256:
            raise FastTTSError(
                f"fastText language model failed SHA-256 verification: {self.model_path}"
            )
        fasttext.FastText.eprint = lambda _level, _message: None
        self._model = fasttext.load_model(str(self.model_path))

    def detect(self, text: str) -> tuple[str, float]:
        value = " ".join(text.split())
        if len(value) < 4:
            raise FastTTSError(
                "automatic language detection needs at least four non-whitespace characters"
            )
        self.load()
        try:
            # The native binding avoids the NumPy 2.x incompatibility in the
            # public Python wrapper while returning the same label/probability.
            result = self._model.f.predict(f"{value}\n", 1, 0.0, "strict")
            probability, label = result[0]
        except Exception as exc:
            raise FastTTSError(f"fastText language detection failed: {exc}") from exc
        language = str(label).removeprefix("__label__")
        return language, float(probability)

    def unload(self) -> None:
        self._model = None


def choose_fast_provider(language: str, requested: str) -> str:
    """Resolve the fast provider without pretending unsupported languages exist."""

    if requested == "kokoro":
        if language not in KOKORO_LANGUAGE_CODES:
            return "supertonic"
        return "kokoro"
    if requested == "supertonic":
        return "supertonic"
    if requested != "auto":
        raise FastTTSError(f"unknown fast provider: {requested}")
    return "kokoro" if language in KOKORO_LANGUAGE_CODES else "supertonic"


def _canonical_audio(
    waveform: Any,
    sample_rate: int,
    *,
    target_rate: int = TARGET_SAMPLE_RATE,
) -> FastAudio:
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise FastTTSError("fast TTS requires NumPy") from exc
    array = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if not array.size or not np.isfinite(array).all():
        raise FastTTSError("TTS provider returned invalid audio samples")
    if int(sample_rate) != int(target_rate):
        try:
            from scipy.signal import resample_poly  # type: ignore
        except ImportError as exc:
            raise FastTTSError("sample-rate conversion requires SciPy") from exc
        divisor = math.gcd(int(sample_rate), int(target_rate))
        array = resample_poly(
            array,
            int(target_rate) // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32, copy=False)
        sample_rate = int(target_rate)
    peak = float(np.max(np.abs(array)))
    if peak > 1.0:
        array = array / peak
    pcm = np.clip(array * 32767.0, -32768, 32767).astype("<i2").tobytes()
    return FastAudio(
        pcm16=pcm,
        sample_rate=int(sample_rate),
        duration_seconds=float(array.size) / int(sample_rate),
        sha256=hashlib.sha256(pcm).hexdigest(),
    )


def _write_pcm16_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    if len(pcm) % 2:
        raise FastTTSError("PCM16 payload has an odd byte length")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(int(sample_rate))
        output.writeframes(pcm)


class KokoroProvider:
    provider_id = "kokoro"

    def __init__(
        self,
        *,
        hardware: str,
        voice: str,
        model_path: str | None,
    ) -> None:
        self.hardware = hardware
        self.voice = voice
        self.model_path = (
            Path(model_path).expanduser().resolve() if model_path else None
        )
        self.active_device = "cpu"
        self._pipelines: dict[tuple[str, str], Any] = {}

    def _preferred_device(self) -> str:
        if self.hardware == "cpu":
            return "cpu"
        try:
            import torch  # type: ignore

            return "cuda" if torch.cuda.is_available() else "cpu"
        except (ImportError, RuntimeError):
            return "cpu"

    def _pipeline(self, language: str, device: str) -> Any:
        key = (language, device)
        if key in self._pipelines:
            return self._pipelines[key]
        if self.model_path is None:
            raise FastTTSError(
                "Kokoro is selected but no managed local snapshot is configured. "
                "Run `python <skill-root>/scripts/run.py models plan --features "
                "fast --fast-provider kokoro`, review the plan, then run the "
                "matching `models ensure` command with `--confirm-download`."
            )
        config_path = self.model_path / "config.json"
        weights_path = self.model_path / "kokoro-v1_0.pth"
        for required in (config_path, weights_path):
            if not required.is_file():
                raise FastTTSError(
                    f"managed Kokoro snapshot is incomplete; missing {required}"
                )
        try:
            from kokoro import KModel, KPipeline  # type: ignore
        except ImportError as exc:
            raise FastTTSError(
                "Kokoro packages are not installed. Review `models plan --features "
                "fast --fast-provider kokoro`, then confirm the matching `models ensure`."
            ) from exc
        shared_model = next(iter(self._pipelines.values())).model if self._pipelines else None
        if shared_model is None:
            shared_model = (
                KModel(
                    repo_id="hexgrad/Kokoro-82M",
                    config=str(config_path),
                    model=str(weights_path),
                )
                .to(device)
                .eval()
            )
        pipeline = KPipeline(
            lang_code=KOKORO_LANGUAGE_CODES[language],
            repo_id="hexgrad/Kokoro-82M",
            device=device,
            model=shared_model,
        )
        self._pipelines[key] = pipeline
        return pipeline

    def load(self) -> None:
        self.active_device = self._preferred_device()

    def _generate_once(self, text: str, language: str) -> FastAudio:
        voice = self.voice
        language_prefix = KOKORO_LANGUAGE_CODES[language]
        if voice == "auto" or not voice.startswith(language_prefix):
            voice = KOKORO_DEFAULT_VOICES[language]
        if self.model_path is None:
            raise FastTTSError("managed Kokoro snapshot is not configured")
        voice_path = self.model_path / "voices" / f"{voice}.pt"
        if not voice_path.is_file():
            raise FastTTSError(
                f"Kokoro voice {voice!r} is not installed at {voice_path}. "
                "Use the model manager to add that voice before generation."
            )
        chunks: list[bytes] = []
        for result in self._pipeline(language, self.active_device)(
            text, voice=str(voice_path), speed=1
        ):
            chunks.append(_canonical_audio(result.audio, 24000).pcm16)
        if not chunks:
            raise FastTTSError("Kokoro returned no audio")
        pcm = b"".join(chunks)
        return FastAudio(
            pcm16=pcm,
            sample_rate=TARGET_SAMPLE_RATE,
            duration_seconds=(len(pcm) // 2) / TARGET_SAMPLE_RATE,
            sha256=hashlib.sha256(pcm).hexdigest(),
        )

    def generate(self, text: str, language: str) -> FastAudio:
        if language not in KOKORO_LANGUAGE_CODES:
            raise FastTTSError(f"Kokoro does not support language {language}")
        if not self._pipelines:
            self.load()
        try:
            return self._generate_once(text, language)
        except Exception:
            if self.active_device != "cuda":
                raise
            self._pipelines.clear()
            self.active_device = "cpu"
            gc.collect()
            try:
                import torch  # type: ignore

                torch.cuda.empty_cache()
            except (ImportError, RuntimeError):
                pass
            return self._generate_once(text, language)

    def unload(self) -> None:
        self._pipelines.clear()
        self.active_device = "cpu"
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except (ImportError, RuntimeError):
            pass


class SupertonicProvider:
    provider_id = "supertonic"

    def __init__(
        self,
        *,
        hardware: str,
        voice: str,
        voice_style_path: str | None,
        model_path: str | None,
        steps: int,
        speed: float,
    ) -> None:
        self.hardware = hardware
        self.voice = voice
        self.voice_style_path = voice_style_path
        self.model_path = (
            Path(model_path).expanduser().resolve() if model_path else None
        )
        self.steps = steps
        self.speed = speed
        self.active_device = "cpu"
        self._tts = None
        self._style = None

    @staticmethod
    def _sessions(tts: Any) -> tuple[Any, ...]:
        return (
            tts.model.dp_ort,
            tts.model.text_enc_ort,
            tts.model.vector_est_ort,
            tts.model.vocoder_ort,
        )

    def _load_for_device(self, device: str) -> None:
        if self.model_path is None:
            raise FastTTSError(
                "Supertonic is selected but no managed local snapshot is "
                "configured. Run `python <skill-root>/scripts/run.py models plan "
                "--features fast --fast-provider supertonic`, review the plan, "
                "then run the matching `models ensure` command with "
                "`--confirm-download`."
            )
        if not (self.model_path / "config.json").is_file():
            raise FastTTSError(
                f"managed Supertonic snapshot is incomplete: {self.model_path}"
            )
        if device == "cuda":
            try:
                import torch  # type: ignore  # noqa: F401
            except ImportError:
                device = "cpu"
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise FastTTSError(
                "ONNX Runtime is not installed. Review `models plan --features fast "
                "--fast-provider supertonic`, then confirm the matching `models ensure`."
            ) from exc
        if device == "cuda" and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                device = "cpu"
        if device == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
            device = "cpu"

        try:
            import supertonic.loader as loader  # type: ignore
            from supertonic import TTS  # type: ignore
        except ImportError as exc:
            raise FastTTSError(
                "Supertonic packages are not installed. Review `models plan --features "
                "fast --fast-provider supertonic`, then confirm the matching "
                "`models ensure`."
            ) from exc
        loader.DEFAULT_ONNX_PROVIDERS = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cuda"
            else ["CPUExecutionProvider"]
        )
        tts = TTS(
            model="supertonic-3",
            model_dir=str(self.model_path),
            auto_download=False,
        )
        if device == "cuda":
            providers = [
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "do_copy_in_default_stream": "1",
                    },
                ),
                "CPUExecutionProvider",
            ]
            for session in self._sessions(tts):
                session.set_providers(providers)
            if "CUDAExecutionProvider" not in tts.model.dp_ort.get_providers():
                device = "cpu"
        self._tts = tts
        self.active_device = device
        if self.voice_style_path:
            self._style = tts.get_voice_style_from_path(self.voice_style_path)
        else:
            self._style = tts.get_voice_style(self.voice)

    def load(self) -> None:
        requested = "cpu" if self.hardware == "cpu" else "cuda"
        try:
            self._load_for_device(requested)
        except Exception:
            if requested != "cuda":
                raise
            self._load_for_device("cpu")

    def _generate_once(self, text: str, language: str) -> FastAudio:
        if self._tts is None:
            self.load()
        lang = language if language in SUPERTONIC_LANGUAGES else "na"
        wav, _durations = self._tts.synthesize(
            text,
            self._style,
            total_steps=self.steps,
            speed=self.speed,
            lang=lang,
        )
        return _canonical_audio(wav[0], 44100)

    def generate(self, text: str, language: str) -> FastAudio:
        try:
            return self._generate_once(text, language)
        except Exception:
            if self.active_device != "cuda":
                raise
            self._tts = None
            self._style = None
            self._load_for_device("cpu")
            return self._generate_once(text, language)

    def unload(self) -> None:
        self._style = None
        self._tts = None
        self.active_device = "cpu"
        gc.collect()


class FastProviderSession:
    """One detected language and one warm provider reused for every segment."""

    def __init__(
        self,
        *,
        language: str,
        requested_provider: str,
        hardware: str,
        kokoro_voice: str,
        supertonic_voice: str,
        supertonic_voice_style: str | None,
        kokoro_model_path: str | None,
        supertonic_model_path: str | None,
        supertonic_steps: int,
        supertonic_speed: float,
    ) -> None:
        self.language = language
        self.requested_provider = requested_provider
        self.provider_id = choose_fast_provider(language, requested_provider)
        if self.provider_id == "kokoro":
            self.provider: Any = KokoroProvider(
                hardware=hardware,
                voice=kokoro_voice,
                model_path=kokoro_model_path,
            )
        else:
            self.provider = SupertonicProvider(
                hardware=hardware,
                voice=supertonic_voice,
                voice_style_path=supertonic_voice_style,
                model_path=supertonic_model_path,
                steps=supertonic_steps,
                speed=supertonic_speed,
            )

    @property
    def active_device(self) -> str:
        return str(self.provider.active_device)

    def load(self) -> None:
        self.provider.load()

    def generate_to_wav(self, text: str, output: Path) -> dict[str, Any]:
        audio = self.provider.generate(text, self.language)
        _write_pcm16_wav(output, audio.pcm16, audio.sample_rate)
        return {
            "provider": self.provider_id,
            "language": self.language,
            "device": self.active_device,
            "sample_rate": audio.sample_rate,
            "duration_seconds": audio.duration_seconds,
            "pcm16_sha256": audio.sha256,
        }

    def unload(self) -> None:
        self.provider.unload()


def doctor_document(
    *,
    model_path: Path,
    allow_download: bool,
    requested_provider: str,
    hardware: str,
    kokoro_model_path: str | None = None,
    supertonic_model_path: str | None = None,
) -> dict[str, Any]:
    path = ensure_fasttext_model(model_path, allow_download=allow_download)
    packages: dict[str, str | None] = {}
    for package in (
        "fasttext-wheel",
        "kokoro",
        "supertonic",
        "onnxruntime",
        "onnxruntime-gpu",
        "torch",
    ):
        try:
            from importlib.metadata import version

            packages[package] = version(package)
        except Exception:
            packages[package] = None
    try:
        import onnxruntime as ort  # type: ignore

        providers = list(ort.get_available_providers())
    except ImportError:
        providers = []
    try:
        import torch  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        cuda_device = (
            torch.cuda.get_device_name(0) if cuda_available else None
        )
    except (ImportError, RuntimeError):
        cuda_available = False
        cuda_device = None
    required = ["fasttext-wheel"]
    if requested_provider == "kokoro":
        required.extend(["kokoro", "torch"])
    if requested_provider == "supertonic":
        required.append("supertonic")
    missing = [name for name in required if packages.get(name) is None]
    configured_models = {
        "kokoro": (
            str(Path(kokoro_model_path).expanduser().resolve())
            if kokoro_model_path
            else None
        ),
        "supertonic": (
            str(Path(supertonic_model_path).expanduser().resolve())
            if supertonic_model_path
            else None
        ),
    }
    missing_models: list[str] = []
    if requested_provider == "kokoro" and not (
        configured_models["kokoro"]
        and Path(configured_models["kokoro"]).is_dir()
    ):
        missing_models.append("kokoro")
    if requested_provider == "supertonic" and not (
        configured_models["supertonic"]
        and Path(configured_models["supertonic"]).is_dir()
    ):
        missing_models.append("supertonic-3")
    return {
        "status": "ready" if not missing and not missing_models else "incomplete",
        "mode": "fast",
        "language_detection": {
            "provider": "fastText lid.176.ftz",
            "device": "cpu",
            "path": str(path),
            "sha256": _sha256_file(path),
            "size_bytes": path.stat().st_size,
        },
        "routing": {
            "requested_provider": requested_provider,
            "provider_download_policy": (
                "deferred until language routing"
                if requested_provider == "auto"
                else "managed local snapshot only"
            ),
            "kokoro_languages": sorted(KOKORO_LANGUAGE_CODES),
            "supertonic_languages": sorted(SUPERTONIC_LANGUAGES),
        },
        "hardware": {
            "requested": hardware,
            "cuda_available": cuda_available,
            "cuda_device": cuda_device,
            "onnx_providers": providers,
            "policy": "GPU first with CPU fallback" if hardware != "cpu" else "CPU only",
        },
        "packages": packages,
        "missing_packages": missing,
        "managed_models": configured_models,
        "missing_models": missing_models,
    }
