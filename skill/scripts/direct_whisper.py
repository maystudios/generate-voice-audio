#!/usr/bin/env python3
"""Transcribe local audio with a local Transformers Whisper snapshot.

This runner deliberately has no Voicebox, MCP, REST, or network dependency.
It produces a reproducibility report, not an alignment: word timestamps are
neither requested nor inferred.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any, Sequence


EXIT_OK = 0
EXIT_TRANSCRIPTION_FAILED = 1
EXIT_SETUP_ERROR = 2
TARGET_SAMPLE_RATE = 16_000


class DirectWhisperError(RuntimeError):
    """Raised for a local model, audio, validation, or transcription failure."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_words(value: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    characters = (character if character.isalnum() else " " for character in normalized)
    return " ".join("".join(characters).split()).split()


def _word_error_rate(reference: list[str], hypothesis: list[str]) -> tuple[float, int]:
    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference, start=1):
        current = [row]
        for column, actual in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (expected != actual),
                )
            )
        previous = current
    edits = previous[-1]
    rate = edits / len(reference) if reference else float(bool(hypothesis))
    return rate, edits


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _ensure_output_available(path: Path, *, force: bool) -> None:
    if path.suffix.casefold() != ".json":
        raise DirectWhisperError(f"--output must name a JSON file: {path}")
    if path.is_symlink():
        raise DirectWhisperError(f"refusing symbolic-link output: {path}")
    if path.exists() and not force:
        raise DirectWhisperError(f"output exists; pass --force to replace it: {path}")
    if path.exists() and not path.is_file():
        raise DirectWhisperError(f"output exists and is not a regular file: {path}")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    handle = tempfile.NamedTemporaryFile(
        prefix=f".{path.stem}-",
        suffix=".json",
        dir=path.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        os.replace(temporary, path)
    finally:
        try:
            handle.close()
        except OSError:
            pass
        temporary.unlink(missing_ok=True)


def _model_revision(model_path: Path, config: dict[str, Any]) -> str | None:
    if model_path.parent.name == "snapshots":
        return model_path.name
    value = config.get("_commit_hash")
    return str(value) if value else None


def _resolve_device(torch: Any, requested: str) -> tuple[Any, dict[str, Any]]:
    value = requested.strip().casefold()
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    if value == "cuda":
        value = "cuda:0"
    try:
        device = torch.device(value)
    except (RuntimeError, ValueError) as exc:
        raise DirectWhisperError(f"invalid --device {requested!r}: {exc}") from exc

    if device.type not in {"cpu", "cuda"}:
        raise DirectWhisperError("--device must resolve to cpu, cuda, or cuda:N")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise DirectWhisperError("CUDA was requested but torch.cuda.is_available() is false")
        index = device.index if device.index is not None else 0
        if index < 0 or index >= torch.cuda.device_count():
            raise DirectWhisperError(
                f"CUDA device index {index} is unavailable; detected {torch.cuda.device_count()} device(s)"
            )
        if not torch.cuda.is_bf16_supported():
            raise DirectWhisperError(
                "CUDA BF16 is unavailable on this GPU; use --device cpu instead of silently changing precision"
            )
        properties = torch.cuda.get_device_properties(index)
        dtype = torch.bfloat16
        device_report = {
            "requested": requested,
            "resolved": f"cuda:{index}",
            "precision": "bfloat16",
            "attention_implementation": "sdpa",
            "gpu_name": properties.name,
            "gpu_compute_capability": f"{properties.major}.{properties.minor}",
            "gpu_total_memory_bytes": int(properties.total_memory),
            "cuda_bf16_supported": True,
        }
        return (torch.device(f"cuda:{index}"), dtype), device_report

    return (device, torch.float32), {
        "requested": requested,
        "resolved": "cpu",
        "precision": "float32",
        "attention_implementation": "sdpa",
        "gpu_name": None,
        "gpu_compute_capability": None,
        "gpu_total_memory_bytes": None,
        "cuda_bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    }


def _read_audio(audio_path: Path) -> tuple[Any, dict[str, Any]]:
    try:
        import numpy as np
        import soundfile as sf
    except ImportError as exc:
        raise DirectWhisperError(
            "audio dependencies are missing; install numpy, soundfile, and librosa in the local runtime"
        ) from exc

    try:
        info = sf.info(str(audio_path))
        audio, source_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise DirectWhisperError(f"could not decode audio with soundfile: {exc}") from exc

    if audio.ndim != 2 or audio.shape[0] == 0 or audio.shape[1] == 0:
        raise DirectWhisperError(f"decoded audio is empty or has an invalid shape: {audio.shape}")
    if source_rate <= 0:
        raise DirectWhisperError(f"decoded audio has an invalid sample rate: {source_rate}")
    if not np.isfinite(audio).all():
        raise DirectWhisperError("decoded audio contains NaN or infinite samples")

    mono = np.mean(audio, axis=1, dtype=np.float32)
    if source_rate != TARGET_SAMPLE_RATE:
        try:
            import librosa
        except ImportError as exc:
            raise DirectWhisperError(
                f"audio is {source_rate} Hz; librosa is required to resample it to {TARGET_SAMPLE_RATE} Hz"
            ) from exc
        try:
            mono = librosa.resample(
                mono,
                orig_sr=source_rate,
                target_sr=TARGET_SAMPLE_RATE,
                res_type="soxr_hq",
            ).astype(np.float32, copy=False)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise DirectWhisperError(f"librosa resampling failed: {exc}") from exc

    mono = np.ascontiguousarray(mono, dtype=np.float32)
    if mono.size == 0 or not np.isfinite(mono).all():
        raise DirectWhisperError("resampled mono audio is empty or contains non-finite samples")
    duration = mono.size / TARGET_SAMPLE_RATE
    if not math.isfinite(duration) or duration <= 0:
        raise DirectWhisperError(f"decoded audio duration is invalid: {duration}")
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    if not math.isfinite(peak) or not math.isfinite(rms):
        raise DirectWhisperError("decoded audio metrics are non-finite")

    return mono, {
        "path": str(audio_path),
        "sha256": _sha256(audio_path),
        "size_bytes": audio_path.stat().st_size,
        "container_format": info.format,
        "subtype": info.subtype,
        "source_sample_rate_hz": int(source_rate),
        "source_channels": int(audio.shape[1]),
        "source_frames": int(audio.shape[0]),
        "source_duration_seconds": float(audio.shape[0] / source_rate),
        "decoded_mono_sample_rate_hz": TARGET_SAMPLE_RATE,
        "decoded_mono_samples": int(mono.size),
        "decoded_duration_seconds": float(duration),
        "decoded_peak_absolute": peak,
        "decoded_rms": rms,
        "all_samples_finite": True,
    }


def _quality_report(reference_path: Path | None, transcript: str) -> dict[str, Any] | None:
    if reference_path is None:
        return None
    if not reference_path.is_file():
        raise DirectWhisperError(f"reference text file does not exist: {reference_path}")
    reference = reference_path.read_text(encoding="utf-8-sig").strip()
    if not reference:
        raise DirectWhisperError(f"reference text file is empty: {reference_path}")
    reference_words = _normalized_words(reference)
    hypothesis_words = _normalized_words(transcript)
    if not reference_words:
        raise DirectWhisperError("reference text has no alphanumeric words after naive normalization")
    rate, edits = _word_error_rate(reference_words, hypothesis_words)
    if not math.isfinite(rate):
        raise DirectWhisperError("computed word error rate is non-finite")
    return {
        "method": "naive Unicode-NFKC/casefold/alphanumeric-token Levenshtein WER; not language-aware",
        "reference_path": str(reference_path),
        "reference_file_sha256": _sha256(reference_path),
        "reference_text_sha256": hashlib.sha256(reference.encode("utf-8")).hexdigest(),
        "reference_words": len(reference_words),
        "hypothesis_words": len(hypothesis_words),
        "word_edits": edits,
        "word_error_rate": rate,
        "word_accuracy": max(0.0, 1.0 - rate),
    }


def run(args: argparse.Namespace) -> int:
    # Force every Hugging Face/Transformers lookup into local-only mode before
    # importing either package. from_pretrained also receives local_files_only.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    audio_path = Path(args.audio).expanduser().resolve()
    model_path = Path(args.model_path).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    reference_path = (
        Path(args.reference_text_file).expanduser().resolve() if args.reference_text_file else None
    )
    if not audio_path.is_file():
        raise DirectWhisperError(f"audio file does not exist: {audio_path}")
    if not model_path.is_dir():
        raise DirectWhisperError(f"local model snapshot directory does not exist: {model_path}")
    if audio_path == output_path:
        raise DirectWhisperError("audio input and JSON output must be different files")
    _ensure_output_available(output_path, force=args.force)

    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise DirectWhisperError(f"local model snapshot has no config.json: {config_path}")
    try:
        config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DirectWhisperError(f"could not read model config.json: {exc}") from exc
    if not isinstance(config_payload, dict):
        raise DirectWhisperError("model config.json must contain a JSON object")

    try:
        import numpy as np
        import soundfile
        import torch
        import transformers
        from transformers import AutoProcessor, WhisperForConditionalGeneration, pipeline
    except ImportError as exc:
        raise DirectWhisperError(
            "runtime dependencies are missing; install torch, transformers, numpy, soundfile, and librosa"
        ) from exc

    (device, dtype), device_report = _resolve_device(torch, args.device)
    audio, audio_report = _read_audio(audio_path)
    started = time.perf_counter()
    try:
        processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(
            str(model_path),
            local_files_only=True,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
        model.to(device)
        model.eval()
        recognizer = pipeline(
            task="automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=dtype,
            device=device,
        )
        with torch.inference_mode():
            result = recognizer(
                {"array": audio, "sampling_rate": TARGET_SAMPLE_RATE},
                chunk_length_s=30,
                stride_length_s=(5, 5),
                batch_size=1,
                return_timestamps=False,
                generate_kwargs={
                    "language": args.language,
                    "task": "transcribe",
                    "do_sample": False,
                    "num_beams": 1,
                },
            )
    except Exception as exc:
        raise DirectWhisperError(
            f"local Whisper inference failed (network access is disabled): {type(exc).__name__}: {exc}"
        ) from exc
    elapsed = time.perf_counter() - started
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise DirectWhisperError(f"inference elapsed time is invalid: {elapsed}")
    if not isinstance(result, dict):
        raise DirectWhisperError(f"Whisper pipeline returned {type(result).__name__}, expected an object")
    raw_transcript = result.get("text")
    if not isinstance(raw_transcript, str):
        raise DirectWhisperError("Whisper result has no string transcript")
    transcript = " ".join(raw_transcript.split())
    if not transcript:
        raise DirectWhisperError("Whisper returned an empty transcript")

    quality = _quality_report(reference_path, transcript)
    generation_config_path = model_path / "generation_config.json"
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "completed",
        "runner": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__).resolve()),
            "network_policy": "offline; HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, local_files_only=True",
        },
        "model": {
            "label": args.model_label,
            "path": str(model_path),
            "revision": _model_revision(model_path, config_payload),
            "config_path": str(config_path),
            "config_sha256": _sha256(config_path),
            "generation_config_sha256": (
                _sha256(generation_config_path) if generation_config_path.is_file() else None
            ),
            "architectures": config_payload.get("architectures"),
            "model_type": config_payload.get("model_type"),
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "numpy": np.__version__,
                "soundfile": getattr(soundfile, "__version__", _package_version("soundfile")),
                "librosa": _package_version("librosa"),
            },
            "cuda_runtime": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "device": device_report,
        },
        "audio": audio_report,
        "request": {
            "language": args.language,
            "task": "transcribe",
            "chunk_length_seconds": 30,
            "stride_length_seconds": [5, 5],
            "sampling": False,
            "word_timestamps_requested": False,
        },
        "transcript": transcript,
        "transcript_sha256": hashlib.sha256(transcript.encode("utf-8")).hexdigest(),
        "elapsed_seconds": elapsed,
        "quality": quality,
        "alignment": {
            "word_timestamps": None,
            "claim": "No word-level timestamps were requested, computed, inferred, or claimed.",
            "suitable_as_word_alignment": False,
        },
    }
    _write_json_atomic(output_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return EXIT_OK


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe audio with a local Transformers Whisper snapshot (no Voicebox or downloads)."
    )
    parser.add_argument("audio", help="Local audio file readable by libsndfile.")
    parser.add_argument("--model-path", required=True, help="Local Whisper snapshot directory.")
    parser.add_argument("--model-label", choices=("turbo", "large"), required=True)
    parser.add_argument(
        "--language",
        required=True,
        help="ISO 639-1 language code accepted by the selected Whisper model.",
    )
    parser.add_argument("--reference-text-file", help="Optional UTF-8 reference for naive normalized WER.")
    parser.add_argument("--output", required=True, help="Atomic JSON report output.")
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, cuda, or cuda:N; CUDA requires BF16 support and uses SDPA.",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing regular JSON output.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run(parse_args(argv))
    except DirectWhisperError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_TRANSCRIPTION_FAILED
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_SETUP_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
