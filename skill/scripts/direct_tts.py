#!/usr/bin/env python3
"""Generate reproducible local TTS without Voicebox, REST, MCP, or shell calls.

The providers are imported only after all common inputs have passed validation:

* ``qwen`` uses the official qwen-tts 0.1.1 ``Qwen3TTSModel`` API with a
  local Qwen3-TTS 12 Hz 1.7B Base snapshot.
* ``tada`` uses the official hume-tada ``Encoder`` / ``TadaForCausalLM``
  API with explicit local model, codec, and tokenizer snapshots.

Both providers require an explicit consent record and a transcript-bound
reference recording. Outputs are mono 16-bit PCM WAV files committed
atomically. This runner intentionally exposes no personality or style prompt:
Qwen Base and TADA inherit delivery from the authorized reference audio.
Qwen VoiceDesign setup is handled separately by ``qwen_voice_setup.py`` and
materializes a reviewed synthetic reference before this runner is used.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
import wave
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence


SCHEMA_VERSION = "1.0"
EXIT_OK = 0
EXIT_GENERATION_ERROR = 1
EXIT_SETUP_ERROR = 2
MAX_REFERENCE_BYTES = 200 * 1024 * 1024
QWEN_PACKAGE_VERSION = "0.1.1"
QWEN_DEFAULT_DYNAMIC_CAP = 512
QWEN_ABSOLUTE_CAP = 1024
QWEN_DEFAULT_FRAMES_PER_SECOND = 13.0
QWEN_REFERENCE_RECOMMENDED_MIN_SECONDS = 10.0
QWEN_REFERENCE_RECOMMENDED_MAX_SECONDS = 20.0
QWEN_REFERENCE_DEFAULT_MAX_SECONDS = 60.0
MAX_MANIFEST_BEATS = 256
MANIFEST_REPORT_NAME = "direct-tts-manifest-report.json"
TADA_TIMING_HZ = 50
TADA_ALIGNER_TOKENIZER_ID = "meta-llama/Llama-3.2-1B"
LANGUAGE_NAMES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
}


class DirectTTSError(RuntimeError):
    """Raised for a validation, provider, or output-integrity failure."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _json_document(path: Path, *, label: str) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DirectTTSError(f"invalid {label} JSON {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise DirectTTSError(f"{label} must be a JSON object: {path}")
    return document


def _safe_destination(path: Path, *, force: bool, label: str, create_parent: bool = True) -> None:
    if path.is_symlink():
        raise DirectTTSError(f"refusing symbolic-link {label}: {path}")
    if path.exists() and not force:
        raise DirectTTSError(f"{label} exists; pass --force to replace it: {path}")
    if path.exists() and not path.is_file():
        raise DirectTTSError(f"{label} is not a regular file: {path}")
    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)


def _commit_temporary(temporary: Path, destination: Path, *, force: bool) -> None:
    """Commit a same-directory temporary file atomically.

    Without ``force``, a hard-link provides atomic create-if-absent semantics
    and closes the usual preflight/replace race. With ``force``, ``os.replace``
    is the explicit atomic replacement operation.
    """

    try:
        if force:
            os.replace(temporary, destination)
        else:
            try:
                os.link(temporary, destination)
            except FileExistsError as exc:
                raise DirectTTSError(
                    f"destination appeared during generation; refusing overwrite: {destination}"
                ) from exc
            temporary.unlink()
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_json(path: Path, document: dict[str, Any], *, force: bool) -> None:
    _safe_destination(path, force=force, label="report")
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        prefix=f".{path.stem}-",
        suffix=".json",
        dir=path.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(document, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _commit_temporary(temporary, path, force=force)
    finally:
        temporary.unlink(missing_ok=True)


def _read_text_argument(
    direct_value: str | None,
    file_value: str | None,
    *,
    label: str,
) -> tuple[str, dict[str, Any]]:
    if file_value is not None:
        source_path = Path(file_value).expanduser().resolve()
        if not source_path.is_file():
            raise DirectTTSError(f"{label} file does not exist: {source_path}")
        try:
            value = source_path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            raise DirectTTSError(f"cannot read {label} file {source_path}: {exc}") from exc
        source = {
            "kind": "file",
            "path": str(source_path),
            "file_sha256": _sha256_file(source_path),
        }
    else:
        value = direct_value or ""
        source = {"kind": "argument", "path": None, "file_sha256": None}
    value = value.strip()
    if not value:
        raise DirectTTSError(f"{label} must not be empty")
    source["utf8_sha256"] = _sha256_text(value)
    source["characters"] = len(value)
    return value, source


def _resolve_local_directory(value: str, *, label: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise DirectTTSError(f"{label} must be an existing local directory: {path}")
    return path


def _metadata_sha_entries(root: Path) -> list[dict[str, Any]]:
    names = (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "model.safetensors.index.json",
    )
    entries: list[dict[str, Any]] = []
    for name in names:
        for candidate in sorted(root.rglob(name), key=lambda item: item.as_posix().casefold()):
            if not candidate.is_file():
                continue
            entries.append(
                {
                    "path": candidate.relative_to(root).as_posix(),
                    "bytes": candidate.stat().st_size,
                    "sha256": _sha256_file(candidate),
                }
            )
    return entries


def _weight_entries(root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    extensions = {".safetensors", ".bin", ".pt", ".pth"}
    for candidate in sorted(root.rglob("*"), key=lambda item: item.as_posix().casefold()):
        if not candidate.is_file() or candidate.suffix.casefold() not in extensions:
            continue
        resolved_name = candidate.resolve().name
        blob_id = resolved_name if re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", resolved_name) else None
        entries.append(
            {
                "path": candidate.relative_to(root).as_posix(),
                "bytes": candidate.stat().st_size,
                "resolved_blob_id": blob_id,
                "content_hash_status": "huggingface_blob_id" if blob_id else "not_computed",
            }
        )
    return entries


def _directory_provenance(root: Path) -> dict[str, Any]:
    metadata_entries = _metadata_sha_entries(root)
    weight_entries = _weight_entries(root)
    canonical = json.dumps(
        {"metadata": metadata_entries, "weights": weight_entries},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return {
        "path": str(root),
        "metadata_files": metadata_entries,
        "weight_files": weight_entries,
        "manifest_sha256": _sha256_text(canonical),
        "manifest_note": (
            "Metadata files are content-hashed. Hugging Face weight symlinks record their immutable blob id; "
            "ordinary weight files are size-recorded and explicitly marked not_computed."
        ),
    }


def _validate_model_config(
    model_path: Path,
    provider: str,
    *,
    qwen_model_type: str = "base",
) -> dict[str, Any]:
    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise DirectTTSError(
            f"--model-path must point to a resolved snapshot containing config.json, not a cache repo root: {model_path}"
        )
    config = _json_document(config_path, label="model config")
    if provider == "qwen":
        if config.get("model_type") != "qwen3_tts":
            raise DirectTTSError("Qwen provider requires model_type=qwen3_tts")
        if qwen_model_type not in {"base", "voice_design"}:
            raise DirectTTSError(
                f"unsupported expected Qwen model type: {qwen_model_type}"
            )
        if config.get("tts_model_type") != qwen_model_type:
            raise DirectTTSError(
                f"Qwen operation requires tts_model_type={qwen_model_type}; "
                f"found {config.get('tts_model_type')!r}"
            )
        if str(config.get("tts_model_size", "")).casefold() not in {"1b7", "1.7b", "1_7b"}:
            raise DirectTTSError("Qwen provider is intentionally restricted to 1.7B models")
    else:
        architectures = config.get("architectures", [])
        if "TadaForCausalLM" not in architectures and "acoustic_dim" not in config:
            raise DirectTTSError("TADA provider requires a TadaForCausalLM model snapshot")
    return config


def _validate_consent(path: Path, reference_sha256: str) -> dict[str, Any]:
    if not path.is_file():
        raise DirectTTSError(f"consent record does not exist: {path}")
    document = _json_document(path, label="consent record")
    for field in ("record_id", "authorization"):
        if not isinstance(document.get(field), str) or not document[field].strip():
            raise DirectTTSError(f"consent record requires a non-empty {field!r}")
    if document.get("direct_inference_authorized") is not True:
        raise DirectTTSError("consent record must set direct_inference_authorized=true")
    scopes = document.get("authorized_scope")
    if not isinstance(scopes, list) or not scopes or not all(isinstance(item, str) and item.strip() for item in scopes):
        raise DirectTTSError("consent record requires a non-empty authorized_scope string list")
    if document.get("identifiable_person_imitation_requested") is not False:
        raise DirectTTSError(
            "consent record must explicitly set identifiable_person_imitation_requested=false"
        )

    bound_hashes: set[str] = set()
    root_hash = document.get("reference_audio_sha256")
    if isinstance(root_hash, str) and root_hash:
        bound_hashes.add(root_hash.casefold())
    for field in ("reference_audio", "derived_reference"):
        item = document.get(field)
        if isinstance(item, dict) and isinstance(item.get("sha256"), str):
            bound_hashes.add(item["sha256"].casefold())
    if not bound_hashes:
        raise DirectTTSError(
            "consent record must bind the supplied voice reference by SHA-256"
        )
    if reference_sha256.casefold() not in bound_hashes:
        raise DirectTTSError(
            "reference audio hash is not bound by this consent record; update the record for the supplied voice reference"
        )

    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "schema_version": document.get("schema_version"),
        "record_id": document["record_id"],
        "authorization": document["authorization"],
        "authorized_scope": scopes,
        "direct_inference_authorized": True,
        "identifiable_person_imitation_requested": False,
        "reference_hash_binding_present": True,
    }


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _package_inventory() -> dict[str, Any]:
    distributions = (
        "qwen-tts",
        "hume-tada",
        "torch",
        "torchaudio",
        "transformers",
        "accelerate",
        "numpy",
        "soundfile",
    )
    return {name: _package_version(name) for name in distributions}


def _torch_runtime(torch: Any, device: str) -> dict[str, Any]:
    cuda_available = bool(torch.cuda.is_available())
    document: dict[str, Any] = {
        "torch_version": str(torch.__version__),
        "cuda_runtime_version": getattr(torch.version, "cuda", None),
        "cuda_available": cuda_available,
        "cudnn_version": torch.backends.cudnn.version() if cuda_available else None,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if cuda_available else False,
        "requested_device": device,
    }
    if cuda_available:
        try:
            index = torch.device(device).index
            index = torch.cuda.current_device() if index is None else index
            properties = torch.cuda.get_device_properties(index)
            document["device"] = {
                "index": index,
                "name": properties.name,
                "compute_capability": list(torch.cuda.get_device_capability(index)),
                "total_memory_bytes": int(properties.total_memory),
            }
        except (RuntimeError, ValueError, AssertionError) as exc:
            document["device_error"] = str(exc)
    return document


def _preflight_document() -> dict[str, Any]:
    modules = {
        "qwen_tts": importlib.util.find_spec("qwen_tts") is not None,
        "tada": importlib.util.find_spec("tada") is not None,
        "torch": importlib.util.find_spec("torch") is not None,
        "soundfile": importlib.util.find_spec("soundfile") is not None,
    }
    torch_info: dict[str, Any] | None = None
    if modules["torch"]:
        try:
            import torch  # type: ignore

            torch_info = _torch_runtime(torch, "cuda:0")
        except Exception as exc:  # pragma: no cover - broken native installs vary
            torch_info = {"import_error": f"{type(exc).__name__}: {exc}"}
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": _utc_now(),
        "mode": "direct-local-no-voicebox",
        "python": {"executable": sys.executable, "version": sys.version},
        "platform": platform.platform(),
        "modules_present": modules,
        "package_versions": _package_inventory(),
        "torch_runtime": torch_info,
        "provider_modules_imported_by_preflight": [],
        "qwen_api_requirement": f"qwen-tts=={QWEN_PACKAGE_VERSION}",
        "network_used": False,
        "model_loaded": False,
    }


def _inspect_reference_audio(path: Path) -> tuple[Any, int, dict[str, Any]]:
    if not path.is_file():
        raise DirectTTSError(f"reference audio does not exist: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise DirectTTSError(f"reference audio is empty: {path}")
    if size > MAX_REFERENCE_BYTES:
        raise DirectTTSError(
            f"reference audio exceeds the {MAX_REFERENCE_BYTES // (1024 * 1024)} MB safety ceiling: {path}"
        )
    try:
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore
    except ImportError as exc:
        raise DirectTTSError("reference validation requires numpy and soundfile") from exc
    try:
        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
        info = sf.info(str(path))
    except Exception as exc:
        raise DirectTTSError(f"cannot decode reference audio {path}: {exc}") from exc
    if data.size == 0 or data.shape[0] == 0 or sample_rate <= 0:
        raise DirectTTSError("reference audio decodes to no samples")
    if not bool(np.isfinite(data).all()):
        raise DirectTTSError("reference audio contains NaN or infinite samples")
    mono = data.mean(axis=1, dtype=np.float32)
    peak = float(np.max(np.abs(mono)))
    if not math.isfinite(peak) or peak <= 1e-6:
        raise DirectTTSError("reference audio is silent or numerically invalid")
    duration = mono.shape[0] / int(sample_rate)
    if not math.isfinite(duration) or duration <= 0:
        raise DirectTTSError("reference audio duration is invalid")
    return mono, int(sample_rate), {
        "path": str(path),
        "sha256": _sha256_file(path),
        "bytes": size,
        "duration_seconds": duration,
        "sample_rate": int(sample_rate),
        "frames": int(data.shape[0]),
        "channels": int(data.shape[1]),
        "format": info.format,
        "subtype": info.subtype,
        "mono_conversion": "none" if data.shape[1] == 1 else "arithmetic_channel_mean",
        "mono_peak_absolute": peak,
    }


def _qwen_reference_length_policy(duration_seconds: float, allow_long_experiment: bool) -> dict[str, Any]:
    """Validate and describe the conservative Qwen reference-length policy."""
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise DirectTTSError("Qwen reference audio duration is invalid")
    exceeds_default = duration_seconds > QWEN_REFERENCE_DEFAULT_MAX_SECONDS
    if exceeds_default and not allow_long_experiment:
        raise DirectTTSError(
            f"Qwen reference duration {duration_seconds:.6f}s exceeds the default "
            f"{QWEN_REFERENCE_DEFAULT_MAX_SECONDS:.1f}s safety maximum. Prefer a clean, representative "
            f"{QWEN_REFERENCE_RECOMMENDED_MIN_SECONDS:.0f}-"
            f"{QWEN_REFERENCE_RECOMMENDED_MAX_SECONDS:.0f}s excerpt when practical. To run an explicitly "
            "reviewed long-reference experiment, pass --allow-long-reference-experiment; qwen-tts 0.1.1 "
            "processes the full reference without truncating it and long references can degrade or run away."
        )
    return {
        "policy_version": "qwen-reference-length-v1",
        "observed_duration_seconds": duration_seconds,
        "recommended_range_seconds": {
            "minimum": QWEN_REFERENCE_RECOMMENDED_MIN_SECONDS,
            "maximum": QWEN_REFERENCE_RECOMMENDED_MAX_SECONDS,
        },
        "recommendation_note": (
            "Operational starting range for clean, authorized reference performances; "
            "not a claim that this range is universally optimal."
        ),
        "default_max_seconds": QWEN_REFERENCE_DEFAULT_MAX_SECONDS,
        "within_recommended_range": (
            QWEN_REFERENCE_RECOMMENDED_MIN_SECONDS
            <= duration_seconds
            <= QWEN_REFERENCE_RECOMMENDED_MAX_SECONDS
        ),
        "within_default_max": not exceeds_default,
        "experimental_override_requested": bool(allow_long_experiment),
        "experimental_override_used": bool(exceeds_default and allow_long_experiment),
        "long_reference_processing_note": (
            "qwen-tts 0.1.1 processes the full reference; this policy does not silently trim audio."
        ),
    }


def _validate_generation_paths(output: Path, report: Path, *, force: bool) -> None:
    if output == report:
        raise DirectTTSError("--output and --report must be different files")
    if output.suffix.casefold() != ".wav":
        raise DirectTTSError("--output must end in .wav")
    if report.suffix.casefold() != ".json":
        raise DirectTTSError("--report must end in .json")
    _safe_destination(output, force=force, label="audio output", create_parent=False)
    _safe_destination(report, force=force, label="report", create_parent=False)


def _is_within(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


def _reject_destructive_path_collisions(
    *,
    output: Path,
    report: Path,
    input_files: Sequence[Path],
    protected_directories: Sequence[Path],
    prompt_cache: Path | None,
) -> None:
    targets = {output, report}
    for source in input_files:
        if source in targets:
            raise DirectTTSError(f"output/report must not overwrite an input file: {source}")
    for directory in protected_directories:
        for target in targets:
            if _is_within(target, directory):
                raise DirectTTSError(f"output/report must not be written inside model/runtime input directory: {target}")
    if prompt_cache is not None:
        sidecar = _prompt_cache_sidecar(prompt_cache)
        if prompt_cache in targets or sidecar in targets:
            raise DirectTTSError("TADA prompt cache and sidecar must differ from --output and --report")
        if prompt_cache in input_files or sidecar in input_files:
            raise DirectTTSError("TADA prompt cache and sidecar must not overwrite an input file")
        for directory in protected_directories:
            if _is_within(prompt_cache, directory) or _is_within(sidecar, directory):
                raise DirectTTSError("TADA prompt cache must not be written inside a model/runtime input directory")


def _validate_device(torch: Any, device: str) -> None:
    if not re.fullmatch(r"cuda:\d+", device):
        raise DirectTTSError("this BF16 production runner requires --device cuda:<index>")
    if not torch.cuda.is_available():
        raise DirectTTSError("CUDA is not available; Qwen 1.7B/TADA BF16 generation requires a CUDA GPU")
    try:
        index = torch.device(device).index
        assert index is not None
        torch.cuda.get_device_properties(index)
    except (RuntimeError, ValueError, AssertionError) as exc:
        raise DirectTTSError(f"invalid CUDA device {device}: {exc}") from exc
    if not torch.cuda.is_bf16_supported():
        raise DirectTTSError(f"{device} does not report BF16 support")


def _seed_everything(torch: Any, np: Any, seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _qwen_token_budget(text: str, override: int | None, frames_per_second: float) -> dict[str, Any]:
    normalized = " ".join(text.split())
    words = re.findall(r"\w+", normalized, flags=re.UNICODE)
    estimated_seconds = max(1.0, len(words) / 2.35, len(normalized) / 13.5)
    minimum = max(32, math.ceil((estimated_seconds + 0.5) * 12.0))
    dynamic = max(48, math.ceil((estimated_seconds * 1.35 + 1.0) * frames_per_second))
    if override is None:
        if dynamic > QWEN_DEFAULT_DYNAMIC_CAP:
            raise DirectTTSError(
                "Qwen request is too long for the safe automatic beat-take budget "
                f"({dynamic}>{QWEN_DEFAULT_DYNAMIC_CAP} codec tokens). Split it into semantic beats, "
                "or pass an explicit --max-new-tokens value after reviewing the hard cap."
            )
        selected = dynamic
        source = "dynamic"
    else:
        if override < minimum:
            raise DirectTTSError(
                f"--max-new-tokens {override} is below the text-derived safety floor {minimum}; truncation is likely"
            )
        if override > QWEN_ABSOLUTE_CAP:
            raise DirectTTSError(
                f"--max-new-tokens exceeds the hard safety ceiling {QWEN_ABSOLUTE_CAP}; split into beat takes"
            )
        selected = override
        source = "explicit_override"
    return {
        "frames_per_second_assumption": frames_per_second,
        "estimated_speech_seconds": estimated_seconds,
        "minimum_nontruncating_tokens": minimum,
        "dynamic_recommended_tokens": dynamic,
        "selected_max_new_tokens": selected,
        "selection_source": source,
        "default_dynamic_cap": QWEN_DEFAULT_DYNAMIC_CAP,
        "absolute_hard_cap": QWEN_ABSOLUTE_CAP,
    }


@contextmanager
def _offline_environment() -> Iterator[None]:
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    previous = {key: os.environ.get(key) for key in keys}
    for key in keys:
        os.environ[key] = "1"
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _qwen_frames_per_second(model_config: dict[str, Any]) -> float:
    frames_per_second = float(
        model_config.get("talker_config", {}).get("position_id_per_seconds", QWEN_DEFAULT_FRAMES_PER_SECOND)
    )
    if not 11.5 <= frames_per_second <= 13.5:
        raise DirectTTSError(
            f"unexpected Qwen codec clock {frames_per_second}; this runner is audited for the 12/13 Hz model"
        )
    return frames_per_second


def _qwen_sampling(args: argparse.Namespace, text: str, frames_per_second: float) -> tuple[dict[str, Any], dict[str, Any]]:
    budget = _qwen_token_budget(text, args.max_new_tokens, frames_per_second)
    sampling = {
        "do_sample": True,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "temperature": args.temperature,
        "repetition_penalty": args.repetition_penalty,
        "subtalker_dosample": True,
        "subtalker_top_k": args.subtalker_top_k,
        "subtalker_top_p": args.subtalker_top_p,
        "subtalker_temperature": args.subtalker_temperature,
        "max_new_tokens": budget["selected_max_new_tokens"],
    }
    return sampling, budget


def _load_qwen_model_and_prompt(
    args: argparse.Namespace,
    *,
    reference_text: str,
    reference_waveform: Any,
    reference_sample_rate: int,
    model_path: Path,
    model_config: dict[str, Any],
    torch: Any,
    np: Any,
) -> tuple[Any, Any, float, dict[str, Any]]:
    installed = _package_version("qwen-tts")
    if installed != QWEN_PACKAGE_VERSION:
        raise DirectTTSError(
            f"Qwen provider requires the audited qwen-tts=={QWEN_PACKAGE_VERSION} API; found {installed!r}"
        )
    try:
        from qwen_tts import Qwen3TTSModel  # type: ignore
    except ImportError as exc:
        raise DirectTTSError("cannot import the official qwen_tts package") from exc

    frames_per_second = _qwen_frames_per_second(model_config)
    load_started = time.perf_counter()
    with _offline_environment():
        model = Qwen3TTSModel.from_pretrained(
            str(model_path),
            device_map=args.device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
    model_load_seconds = time.perf_counter() - load_started

    # Prompt extraction is performed once and is deliberately separated from
    # per-take RNG state. In manifest mode this object is reused for every beat.
    _seed_everything(torch, np, args.seed)
    prompt_started = time.perf_counter()
    with _offline_environment():
        prompt = model.create_voice_clone_prompt(
            ref_audio=(reference_waveform, reference_sample_rate),
            ref_text=reference_text,
            x_vector_only_mode=args.x_vector_only,
        )
    prompt_seconds = time.perf_counter() - prompt_started
    if not isinstance(prompt, list) or len(prompt) != 1:
        raise DirectTTSError(
            f"Qwen returned {len(prompt) if isinstance(prompt, list) else 'invalid'} reusable voice prompts"
        )
    return model, prompt, frames_per_second, {
        "provider": "qwen",
        "api": "qwen_tts.Qwen3TTSModel.generate_voice_clone",
        "package_requirement": f"qwen-tts=={QWEN_PACKAGE_VERSION}",
        "model_load": {
            "dtype": "torch.bfloat16",
            "attention_implementation": "sdpa",
            "device_map": args.device,
            "local_files_only": True,
            "seconds": model_load_seconds,
        },
        "voice_prompt": {
            "api": "qwen_tts.Qwen3TTSModel.create_voice_clone_prompt",
            "created_once": True,
            "seconds": prompt_seconds,
        },
        "clone_mode": "x_vector_only" if args.x_vector_only else "icl_reference_audio_plus_transcript",
        "reference_text_used_by_model": not args.x_vector_only,
        "personality_or_style_instruction": None,
    }


def _generate_qwen_take(
    args: argparse.Namespace,
    *,
    model: Any,
    prompt: Any,
    text: str,
    seed: int,
    frames_per_second: float,
    torch: Any,
    np: Any,
) -> tuple[Any, int, dict[str, Any]]:
    sampling, budget = _qwen_sampling(args, text, frames_per_second)
    _seed_everything(torch, np, seed)
    generation_started = time.perf_counter()
    with _offline_environment():
        wavs, sample_rate = model.generate_voice_clone(
            text=text,
            language=LANGUAGE_NAMES[args.language],
            voice_clone_prompt=prompt,
            non_streaming_mode=False,
            **sampling,
        )
    generation_seconds = time.perf_counter() - generation_started
    if not isinstance(wavs, list) or len(wavs) != 1:
        raise DirectTTSError(f"Qwen returned {len(wavs) if isinstance(wavs, list) else 'invalid'} waveforms")
    waveform = np.asarray(wavs[0], dtype=np.float32).squeeze()
    duration = waveform.size / int(sample_rate) if int(sample_rate) > 0 else math.inf
    theoretical_budget_seconds = budget["selected_max_new_tokens"] / frames_per_second
    cap_utilization = duration / theoretical_budget_seconds
    if cap_utilization >= 0.97:
        raise DirectTTSError(
            "Qwen output reached at least 97% of its codec-token budget; refusing a potentially truncated take. "
            "Split the narration beat or use a reviewed larger --max-new-tokens value."
        )
    return waveform, int(sample_rate), {
        "seed": seed,
        "sampling": sampling,
        "token_budget": budget,
        "observed_budget_utilization": cap_utilization,
        "generation_seconds": generation_seconds,
        "native_timing": None,
    }


def _generate_qwen(
    args: argparse.Namespace,
    *,
    text: str,
    reference_text: str,
    reference_waveform: Any,
    reference_sample_rate: int,
    model_path: Path,
    model_config: dict[str, Any],
    torch: Any,
    np: Any,
) -> tuple[Any, int, dict[str, Any]]:
    model, prompt, frames_per_second, common_report = _load_qwen_model_and_prompt(
        args,
        reference_text=reference_text,
        reference_waveform=reference_waveform,
        reference_sample_rate=reference_sample_rate,
        model_path=model_path,
        model_config=model_config,
        torch=torch,
        np=np,
    )
    waveform, sample_rate, take_report = _generate_qwen_take(
        args,
        model=model,
        prompt=prompt,
        text=text,
        seed=args.seed,
        frames_per_second=frames_per_second,
        torch=torch,
        np=np,
    )
    return waveform, sample_rate, {**common_report, **take_report}


def _prompt_cache_sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".json")


def _cache_binding(
    *,
    reference_sha256: str,
    reference_text_sha256: str,
    language: str,
    codec_path: Path,
    codec_manifest_sha256: str,
    tokenizer_path: Path,
    tokenizer_manifest_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "reference_audio_sha256": reference_sha256,
        "reference_text_utf8_sha256": reference_text_sha256,
        "language": language,
        "encoder_language": "de" if language == "de" else None,
        "codec_path": str(codec_path),
        "codec_manifest_sha256": codec_manifest_sha256,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_manifest_sha256": tokenizer_manifest_sha256,
    }


@contextmanager
def _redirect_tada_aligner_tokenizer(auto_tokenizer: Any, tokenizer_path: Path) -> Iterator[None]:
    """Redirect only TADA's audited aligner tokenizer id to a local snapshot.

    ``Aligner.__init__`` currently hard-codes ``meta-llama/Llama-3.2-1B``.
    The caller already supplied an explicit compatible local tokenizer, so the
    nested loader must use that path without opening a network fallback. Any
    different repo id is a dependency/API change and fails closed.
    """

    from unittest.mock import patch

    original_loader = auto_tokenizer.from_pretrained

    def local_loader(cls: Any, requested_path: str | os.PathLike[str], *values: Any, **kwargs: Any) -> Any:
        del cls
        requested = os.fspath(requested_path)
        is_authorized_local_path = False
        candidate = Path(requested).expanduser()
        if candidate.is_absolute():
            is_authorized_local_path = candidate.resolve() == tokenizer_path
        if requested != TADA_ALIGNER_TOKENIZER_ID and not is_authorized_local_path:
            raise DirectTTSError(
                "TADA aligner requested an unexpected tokenizer "
                f"{requested!r}; only {TADA_ALIGNER_TOKENIZER_ID!r} may be redirected to the explicit "
                "--tada-tokenizer-path. Refusing network or implicit repo resolution."
            )
        kwargs["local_files_only"] = True
        return original_loader(str(tokenizer_path), *values, **kwargs)

    with patch.object(auto_tokenizer, "from_pretrained", classmethod(local_loader)):
        yield


def _load_or_create_tada_prompt(
    args: argparse.Namespace,
    *,
    reference_waveform: Any,
    reference_sample_rate: int,
    reference_text: str,
    reference_sha256: str,
    reference_text_sha256: str,
    codec_path: Path,
    codec_provenance: dict[str, Any],
    tokenizer_path: Path,
    tokenizer_provenance: dict[str, Any],
    torch: Any,
) -> tuple[Any, dict[str, Any]]:
    try:
        import tada.modules.encoder as tada_encoder_module  # type: ignore
        from tada.modules.encoder import Encoder, EncoderOutput  # type: ignore
    except ImportError as exc:
        raise DirectTTSError("cannot import official hume-tada encoder API") from exc

    cache_path = Path(args.prompt_cache).expanduser().resolve() if args.prompt_cache else None
    expected = _cache_binding(
        reference_sha256=reference_sha256,
        reference_text_sha256=reference_text_sha256,
        language=args.language,
        codec_path=codec_path,
        codec_manifest_sha256=codec_provenance["manifest_sha256"],
        tokenizer_path=tokenizer_path,
        tokenizer_manifest_sha256=tokenizer_provenance["manifest_sha256"],
    )
    if cache_path is not None:
        sidecar = _prompt_cache_sidecar(cache_path)
        if cache_path.exists() and sidecar.exists():
            actual = _json_document(sidecar, label="TADA prompt-cache sidecar")
            mismatch = {key: (actual.get(key), value) for key, value in expected.items() if actual.get(key) != value}
            if not mismatch:
                cache_sha = _sha256_file(cache_path)
                prompt = EncoderOutput.load(str(cache_path), device=args.device)
                return prompt, {
                    "mode": "loaded",
                    "path": str(cache_path),
                    "sha256": cache_sha,
                    "sidecar": str(sidecar),
                    "binding": expected,
                    "warning": "Prompt caches use torch serialization; load only a cache created by this trusted local workflow.",
                }
            if not args.force:
                raise DirectTTSError(
                    f"TADA prompt cache binding differs from this reference; pass --force to regenerate: {mismatch}"
                )
        elif cache_path.exists() or sidecar.exists():
            if not args.force:
                raise DirectTTSError(
                    "TADA prompt cache and its binding sidecar must either both exist or both be absent; pass --force to rebuild"
                )

    encoder_language = "de" if args.language == "de" else None
    with _offline_environment(), _redirect_tada_aligner_tokenizer(
        tada_encoder_module.AutoTokenizer,
        tokenizer_path,
    ):
        encoder = Encoder.from_pretrained(
            str(codec_path),
            subfolder="encoder",
            language=encoder_language,
            local_files_only=True,
        ).to(args.device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    audio = torch.from_numpy(reference_waveform).unsqueeze(0).to(args.device)
    with torch.no_grad():
        prompt = encoder(audio, text=[reference_text], sample_rate=reference_sample_rate)
    del encoder, audio
    torch.cuda.empty_cache()

    cache_report: dict[str, Any] = {"mode": "disabled", "binding": expected}
    if cache_path is not None:
        sidecar = _prompt_cache_sidecar(cache_path)
        _safe_destination(cache_path, force=args.force, label="TADA prompt cache")
        _safe_destination(sidecar, force=args.force, label="TADA prompt-cache sidecar")
        handle = tempfile.NamedTemporaryFile(
            prefix=f".{cache_path.stem}-",
            suffix=cache_path.suffix or ".pt",
            dir=cache_path.parent,
            delete=False,
        )
        temporary = Path(handle.name)
        handle.close()
        try:
            prompt.save(str(temporary))
            _commit_temporary(temporary, cache_path, force=args.force)
        finally:
            temporary.unlink(missing_ok=True)
        _atomic_write_json(sidecar, expected, force=args.force)
        cache_report = {
            "mode": "created",
            "path": str(cache_path),
            "sha256": _sha256_file(cache_path),
            "sidecar": str(sidecar),
            "binding": expected,
            "warning": "Prompt caches use torch serialization; load only a cache created by this trusted local workflow.",
        }
    return prompt, cache_report


def _native_tada_timing(output: Any, model: Any) -> dict[str, Any]:
    raw_frames: list[int] = []
    token_ids: list[int] = []
    if getattr(output, "time_before", None) is not None:
        values = output.time_before[0].detach().to("cpu").reshape(-1).tolist()
        raw_frames = [int(value) for value in values]
    if getattr(output, "output_text_ids", None) is not None:
        values = output.output_text_ids[0].detach().to("cpu").reshape(-1).tolist()
        token_ids = [int(value) for value in values]
    token_pieces: list[str] = []
    for token_id in token_ids:
        try:
            token_pieces.append(model.tokenizer.decode([token_id], skip_special_tokens=False))
        except Exception:
            token_pieces.append("")
    return {
        "clock_hz": TADA_TIMING_HZ,
        "time_before_frames": raw_frames,
        "time_before_seconds": [frame / TADA_TIMING_HZ for frame in raw_frames],
        "output_text_token_ids": token_ids,
        "output_text_token_pieces": token_pieces,
        "leading_silence_frames_trimmed_by_upstream_decoder": raw_frames[0] if raw_frames else None,
        "semantics": (
            "Raw native 50 Hz time_before values returned by TADA. They are model token/acoustic timing evidence, "
            "not force-aligned word timestamps."
        ),
    }


def _generate_tada(
    args: argparse.Namespace,
    *,
    text: str,
    reference_text: str,
    reference_waveform: Any,
    reference_sample_rate: int,
    reference_info: dict[str, Any],
    reference_text_info: dict[str, Any],
    model_path: Path,
    torch: Any,
    np: Any,
) -> tuple[Any, int, dict[str, Any], dict[str, Any]]:
    codec_path = _resolve_local_directory(args.tada_codec_path, label="--tada-codec-path")
    tokenizer_path = _resolve_local_directory(args.tada_tokenizer_path, label="--tada-tokenizer-path")
    codec_provenance = _directory_provenance(codec_path)
    tokenizer_provenance = _directory_provenance(tokenizer_path)
    try:
        from tada.modules.decoder import Decoder  # type: ignore
        from tada.modules.tada import InferenceOptions, TadaConfig, TadaForCausalLM  # type: ignore
    except ImportError as exc:
        raise DirectTTSError("cannot import official hume-tada generation API") from exc

    prompt_started = time.perf_counter()
    prompt, cache_report = _load_or_create_tada_prompt(
        args,
        reference_waveform=reference_waveform,
        reference_sample_rate=reference_sample_rate,
        reference_text=reference_text,
        reference_sha256=reference_info["sha256"],
        reference_text_sha256=reference_text_info["utf8_sha256"],
        codec_path=codec_path,
        codec_provenance=codec_provenance,
        tokenizer_path=tokenizer_path,
        tokenizer_provenance=tokenizer_provenance,
        torch=torch,
    )
    prompt_seconds = time.perf_counter() - prompt_started

    config = TadaConfig.from_pretrained(str(model_path), local_files_only=True)
    config.tokenizer_name = str(tokenizer_path)
    original_decoder_loader = Decoder.from_pretrained

    def local_decoder_loader(cls: Any, ignored_path: str, *values: Any, **kwargs: Any) -> Any:
        del cls, ignored_path
        kwargs["local_files_only"] = True
        return original_decoder_loader(str(codec_path), *values, **kwargs)

    from unittest.mock import patch

    load_started = time.perf_counter()
    with _offline_environment(), patch.object(Decoder, "from_pretrained", classmethod(local_decoder_loader)):
        model = TadaForCausalLM.from_pretrained(
            str(model_path),
            config=config,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).to(args.device)
    model.eval()
    model_load_seconds = time.perf_counter() - load_started

    inference_options = InferenceOptions(speed_up_factor=args.speed_up_factor)
    option_fields = {
        name: getattr(inference_options, name)
        for name in getattr(inference_options, "__dataclass_fields__", {})
    }
    # Keep generation repeatable whether the prompt was freshly encoded or
    # loaded from cache; prompt construction has its own deterministic seed.
    _seed_everything(torch, np, args.seed)
    generation_started = time.perf_counter()
    output = model.generate(
        prompt=prompt,
        text=text,
        inference_options=inference_options,
        normalize_text=args.normalize_text,
    )
    generation_seconds = time.perf_counter() - generation_started
    if not getattr(output, "audio", None) or output.audio[0] is None:
        raise DirectTTSError("TADA returned no decodable audio")
    waveform = output.audio[0].detach().to("cpu", dtype=torch.float32).numpy().squeeze()
    timing = _native_tada_timing(output, model)
    return waveform, 24000, {
        "provider": "tada",
        "api": "tada.modules.tada.TadaForCausalLM.generate",
        "package_requirement": "hume-tada (official HumeAI package)",
        "model_load": {
            "dtype": "torch.bfloat16",
            "device": args.device,
            "local_files_only": True,
            "seconds": model_load_seconds,
        },
        "encoder": {
            "language": "de" if args.language == "de" else None,
            "english_default_aligner": args.language == "en",
            "reference_transcript_supplied": True,
            "seconds_including_cache_resolution": prompt_seconds,
        },
        "prompt_cache": cache_report,
        "inference_options": option_fields,
        "normalize_text": args.normalize_text,
        "generation_seconds": generation_seconds,
        "native_timing": timing,
        "personality_or_style_instruction": None,
    }, {
        "codec": codec_provenance,
        "tokenizer": tokenizer_provenance,
    }


def _canonicalize_output(waveform: Any, sample_rate: int) -> tuple[bytes, dict[str, Any]]:
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise DirectTTSError("output validation requires numpy") from exc
    values = np.asarray(waveform, dtype=np.float32).squeeze()
    if values.ndim != 1:
        raise DirectTTSError(f"provider output must be mono; received shape {values.shape}")
    if values.size == 0 or sample_rate <= 0:
        raise DirectTTSError("provider output contains no audio samples")
    if not bool(np.isfinite(values).all()):
        raise DirectTTSError("provider output contains NaN or infinite samples")
    input_peak = float(np.max(np.abs(values)))
    if not math.isfinite(input_peak) or input_peak <= 1e-7:
        raise DirectTTSError("provider output is silent or numerically invalid")
    clipped_count = int(np.count_nonzero((values > 1.0) | (values < -1.0)))
    clipped = np.clip(values, -1.0, 1.0)
    pcm = np.rint(clipped * 32767.0).astype("<i2", copy=False)
    return pcm.tobytes(), {
        "sample_rate": int(sample_rate),
        "channels": 1,
        "sample_width_bytes": 2,
        "encoding": "PCM_S16LE",
        "frames": int(values.size),
        "duration_seconds": values.size / int(sample_rate),
        "provider_float_peak_absolute": input_peak,
        "samples_clipped_to_pcm_range": clipped_count,
    }


def _write_pcm16_wav(path: Path, pcm: bytes, sample_rate: int, *, force: bool) -> None:
    _safe_destination(path, force=force, label="audio output")
    handle = tempfile.NamedTemporaryFile(
        prefix=f".{path.stem}-",
        suffix=".wav",
        dir=path.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    handle.close()
    try:
        with wave.open(str(temporary), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(sample_rate)
            writer.writeframes(pcm)
        # Windows rejects fsync on a read-only descriptor; rb+ preserves the
        # already-written bytes while giving fsync a flush-capable handle.
        with temporary.open("rb+") as stream:
            os.fsync(stream.fileno())
        _commit_temporary(temporary, path, force=force)
    finally:
        temporary.unlink(missing_ok=True)


def _inspect_pcm16_wav(path: Path) -> dict[str, Any]:
    try:
        with wave.open(str(path), "rb") as reader:
            channels = reader.getnchannels()
            width = reader.getsampwidth()
            sample_rate = reader.getframerate()
            frames = reader.getnframes()
            compression = reader.getcomptype()
    except (OSError, wave.Error) as exc:
        raise DirectTTSError(f"written WAV failed validation: {exc}") from exc
    if channels != 1 or width != 2 or sample_rate <= 0 or frames <= 0 or compression != "NONE":
        raise DirectTTSError(
            "written WAV is not non-empty mono uncompressed PCM16 "
            f"(channels={channels}, width={width}, rate={sample_rate}, frames={frames}, compression={compression})"
        )
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "bytes": path.stat().st_size,
        "channels": channels,
        "sample_width_bytes": width,
        "sample_rate": sample_rate,
        "frames": frames,
        "duration_seconds": frames / sample_rate,
        "compression": compression,
    }


def cmd_preflight(args: argparse.Namespace) -> int:
    document = _preflight_document()
    if args.report:
        _atomic_write_json(Path(args.report).expanduser().resolve(), document, force=args.force)
    print(json.dumps(document, ensure_ascii=False, indent=2))
    return EXIT_OK


def _validate_seed(seed: int) -> None:
    if seed < 0 or seed > 2**63 - 1:
        raise DirectTTSError("--seed must be between 0 and 2^63-1")


def _derived_beat_seed(base_seed: int, beat_id: str) -> dict[str, Any]:
    namespace = "generate-voice-audio/direct-tts/qwen-beat-seed/v1"
    payload = b"\0".join((namespace.encode("ascii"), str(base_seed).encode("ascii"), beat_id.encode("utf-8")))
    digest = hashlib.sha256(payload).hexdigest()
    derived = int.from_bytes(bytes.fromhex(digest[:16]), "big") & (2**63 - 1)
    return {
        "algorithm": "sha256-first-63-bits",
        "namespace": namespace,
        "base_seed": base_seed,
        "beat_id": beat_id,
        "derivation_sha256": digest,
        "derived_seed": derived,
    }


def _manifest_beat_id(value: Any, *, index: int) -> str:
    if not isinstance(value, str) or not value:
        raise DirectTTSError(f"beats[{index}].id must be a non-empty string")
    if len(value) > 120 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) or value.endswith("."):
        raise DirectTTSError(
            f"beats[{index}].id must be a safe ASCII filename stem (letters, digits, dot, underscore, hyphen): {value!r}"
        )
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{number}" for number in range(1, 10)), *(f"LPT{number}" for number in range(1, 10))}
    if value.split(".", 1)[0].upper() in reserved:
        raise DirectTTSError(f"beats[{index}].id is a reserved Windows filename: {value!r}")
    if f"{value}.json".casefold() == MANIFEST_REPORT_NAME.casefold():
        raise DirectTTSError(f"beats[{index}].id collides with the manifest report name: {value!r}")
    return value


def _load_qwen_beat_manifest(path: Path, *, language: str, base_seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not path.is_file():
        raise DirectTTSError(f"beat manifest does not exist: {path}")
    document = _json_document(path, label="beat manifest")
    manifest_language = document.get("language")
    if manifest_language is not None and manifest_language != language:
        raise DirectTTSError(
            f"beat manifest language {manifest_language!r} differs from --language {language!r}"
        )
    raw_beats = document.get("beats")
    if not isinstance(raw_beats, list) or not raw_beats:
        raise DirectTTSError("beat manifest requires a non-empty beats list")
    if len(raw_beats) > MAX_MANIFEST_BEATS:
        raise DirectTTSError(f"beat manifest exceeds the safety ceiling of {MAX_MANIFEST_BEATS} beats")

    manifest_root = path.parent.resolve()
    seen_ids: set[str] = set()
    seen_seeds: set[int] = set()
    beats: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_beats):
        if not isinstance(raw, dict):
            raise DirectTTSError(f"beats[{index}] must be an object")
        beat_id = _manifest_beat_id(raw.get("id"), index=index)
        folded = beat_id.casefold()
        if folded in seen_ids:
            raise DirectTTSError(f"duplicate case-insensitive beat id: {beat_id!r}")
        seen_ids.add(folded)

        supplied_tts_file = raw.get("tts_file")
        if not isinstance(supplied_tts_file, str) or not supplied_tts_file.strip():
            raise DirectTTSError(f"beats[{index}].tts_file must be a non-empty relative path")
        relative = Path(supplied_tts_file)
        if relative.is_absolute():
            raise DirectTTSError(f"beats[{index}].tts_file must be relative to the manifest: {supplied_tts_file}")
        source_path = (manifest_root / relative).resolve()
        if not _is_within(source_path, manifest_root):
            raise DirectTTSError(f"beats[{index}].tts_file escapes the manifest directory: {supplied_tts_file}")
        text, text_info = _read_text_argument(None, str(source_path), label=f"beat {beat_id!r} speech text")
        seed_info = _derived_beat_seed(base_seed, beat_id)
        derived_seed = int(seed_info["derived_seed"])
        if derived_seed in seen_seeds:
            raise DirectTTSError(f"derived seed collision for beat {beat_id!r}; change a beat id or base seed")
        seen_seeds.add(derived_seed)
        beats.append(
            {
                "index": index,
                "id": beat_id,
                "tts_file": supplied_tts_file,
                "text": text,
                "text_source": text_info,
                "seed": seed_info,
            }
        )
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "schema_version": document.get("schema_version"),
        "language": manifest_language,
        "beat_count": len(beats),
    }, beats


def _output_directory(value: str, *, label: str) -> Path:
    supplied = Path(value).expanduser()
    if supplied.is_symlink():
        raise DirectTTSError(f"refusing symbolic-link {label}: {supplied}")
    resolved = supplied.resolve()
    if resolved.exists() and not resolved.is_dir():
        raise DirectTTSError(f"{label} exists but is not a directory: {resolved}")
    return resolved


def _new_staging_path(parent: Path, *, suffix: str) -> Path:
    descriptor, name = tempfile.mkstemp(prefix=".direct-tts-batch-", suffix=suffix, dir=parent)
    os.close(descriptor)
    path = Path(name)
    path.unlink()
    return path


def _validate_manifest_destinations(
    *,
    beats: list[dict[str, Any]],
    output_dir: Path,
    report_dir: Path,
    summary_report: Path,
    input_files: Sequence[Path],
    model_path: Path,
    force: bool,
) -> None:
    destinations: list[Path] = [summary_report]
    for beat in beats:
        destinations.extend((output_dir / f"{beat['id']}.wav", report_dir / f"{beat['id']}.json"))
    folded: set[str] = set()
    inputs = set(input_files)
    for destination in destinations:
        key = str(destination).casefold()
        if key in folded:
            raise DirectTTSError(f"manifest output paths collide case-insensitively: {destination}")
        folded.add(key)
        if destination in inputs:
            raise DirectTTSError(f"manifest output must not overwrite an input file: {destination}")
        if _is_within(destination, model_path):
            raise DirectTTSError(f"manifest output must not be written inside the model snapshot: {destination}")
        _safe_destination(destination, force=force, label="manifest output", create_parent=False)


def cmd_generate_manifest(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    _validate_seed(args.seed)
    manifest_path = Path(args.manifest).expanduser().resolve()
    reference_text, reference_text_info = _read_text_argument(
        args.reference_text,
        args.reference_text_file,
        label="reference transcript",
    )
    reference_path = Path(args.reference_audio).expanduser().resolve()
    reference_waveform, reference_sample_rate, reference_info = _inspect_reference_audio(reference_path)
    reference_length_policy = _qwen_reference_length_policy(
        reference_info["duration_seconds"], args.allow_long_reference_experiment
    )
    consent_path = Path(args.consent_record).expanduser().resolve()
    consent_info = _validate_consent(consent_path, reference_info["sha256"])
    model_path = _resolve_local_directory(args.model_path, label="--model-path")
    model_config = _validate_model_config(model_path, "qwen")
    model_provenance = _directory_provenance(model_path)
    manifest_info, beats = _load_qwen_beat_manifest(manifest_path, language=args.language, base_seed=args.seed)
    frames_per_second = _qwen_frames_per_second(model_config)
    for beat in beats:
        # Fail every oversized or under-budget beat before allocating the GPU.
        sampling, budget = _qwen_sampling(args, beat["text"], frames_per_second)
        beat["preflight_sampling"] = sampling
        beat["preflight_token_budget"] = budget

    output_dir = _output_directory(args.output_dir, label="--output-dir")
    report_dir = _output_directory(args.report_dir, label="--report-dir")
    summary_report = report_dir / MANIFEST_REPORT_NAME
    input_files = [manifest_path, reference_path, consent_path]
    if isinstance(reference_text_info.get("path"), str):
        input_files.append(Path(reference_text_info["path"]).resolve())
    input_files.extend(Path(beat["text_source"]["path"]).resolve() for beat in beats)
    _validate_manifest_destinations(
        beats=beats,
        output_dir=output_dir,
        report_dir=report_dir,
        summary_report=summary_report,
        input_files=input_files,
        model_path=model_path,
        force=args.force,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
    except ImportError as exc:
        raise DirectTTSError("direct generation requires numpy and torch") from exc
    _validate_device(torch, args.device)
    _seed_everything(torch, np, args.seed)
    runtime_info = _torch_runtime(torch, args.device)
    model, prompt, loaded_fps, qwen_common = _load_qwen_model_and_prompt(
        args,
        reference_text=reference_text,
        reference_waveform=reference_waveform,
        reference_sample_rate=reference_sample_rate,
        model_path=model_path,
        model_config=model_config,
        torch=torch,
        np=np,
    )
    qwen_common["reference_length_policy"] = reference_length_policy
    if loaded_fps != frames_per_second:
        raise DirectTTSError("Qwen codec clock changed between manifest preflight and model load")

    runner_path = Path(__file__).resolve()
    shared_provenance = {
        "runner": {"path": str(runner_path), "sha256": _sha256_file(runner_path)},
        "model": model_provenance,
        "package_versions": _package_inventory(),
        "python": {"executable": sys.executable, "version": sys.version},
        "platform": platform.platform(),
        "torch_runtime": runtime_info,
        "network_used": False,
        "voicebox_used": False,
    }
    staged_paths: list[Path] = []
    staged_commits: list[tuple[Path, Path]] = []
    summary_staging: Path | None = None
    summary_beats: list[dict[str, Any]] = []
    try:
        for beat in beats:
            beat_started = time.perf_counter()
            derived_seed = int(beat["seed"]["derived_seed"])
            waveform, sample_rate, take_report = _generate_qwen_take(
                args,
                model=model,
                prompt=prompt,
                text=beat["text"],
                seed=derived_seed,
                frames_per_second=frames_per_second,
                torch=torch,
                np=np,
            )
            if take_report["sampling"] != beat["preflight_sampling"]:
                raise DirectTTSError(f"Qwen sampling changed after manifest preflight for beat {beat['id']!r}")
            final_audio = output_dir / f"{beat['id']}.wav"
            final_report = report_dir / f"{beat['id']}.json"
            pcm, canonical_audio = _canonicalize_output(waveform, sample_rate)
            staged_audio = _new_staging_path(output_dir, suffix=".wav")
            staged_paths.append(staged_audio)
            _write_pcm16_wav(staged_audio, pcm, sample_rate, force=False)
            staged_audio_info = _inspect_pcm16_wav(staged_audio)
            if staged_audio_info["frames"] != canonical_audio["frames"]:
                raise DirectTTSError(f"written WAV frame count differs for beat {beat['id']!r}")
            output_audio = {**staged_audio_info, "path": str(final_audio)}
            provider_result = {
                **qwen_common,
                **take_report,
                "model_instance_reused_for_manifest": True,
                "voice_prompt_reused_for_manifest": True,
            }
            beat_report = {
                "schema_version": SCHEMA_VERSION,
                "created_at": _utc_now(),
                "status": "completed",
                "mode": "direct-local-no-voicebox-manifest-beat",
                "manifest": manifest_info,
                "exact_request": {
                    "provider": "qwen",
                    "beat_index": beat["index"],
                    "beat_id": beat["id"],
                    "text": beat["text"],
                    "text_source": beat["text_source"],
                    "reference_audio": reference_info,
                    "reference_length_policy": reference_length_policy,
                    "reference_text": reference_text,
                    "reference_text_source": reference_text_info,
                    "language": args.language,
                    "model_path": str(model_path),
                    "seed": beat["seed"],
                    "consent_record": consent_info,
                    "output": str(final_audio),
                    "report": str(final_report),
                    "force": args.force,
                    "device": args.device,
                    "qwen": {
                        "x_vector_only": args.x_vector_only,
                        "allow_long_reference_experiment": args.allow_long_reference_experiment,
                        "max_new_tokens_override": args.max_new_tokens,
                        "sampling": take_report["sampling"],
                    },
                },
                "provider_result": provider_result,
                "canonical_audio_before_write": canonical_audio,
                "output_audio": output_audio,
                "provenance": shared_provenance,
                "elapsed_seconds": time.perf_counter() - beat_started,
            }
            staged_report = _new_staging_path(report_dir, suffix=".json")
            staged_paths.append(staged_report)
            _atomic_write_json(staged_report, beat_report, force=False)
            staged_commits.extend(((staged_audio, final_audio), (staged_report, final_report)))
            summary_beats.append(
                {
                    "index": beat["index"],
                    "id": beat["id"],
                    "tts_file": beat["tts_file"],
                    "text_utf8_sha256": beat["text_source"]["utf8_sha256"],
                    "seed": beat["seed"],
                    "sampling": take_report["sampling"],
                    "token_budget": take_report["token_budget"],
                    "generation_seconds": take_report["generation_seconds"],
                    "output_audio": output_audio,
                    "report": {"path": str(final_report), "sha256": _sha256_file(staged_report)},
                }
            )

        summary = {
            "schema_version": SCHEMA_VERSION,
            "created_at": _utc_now(),
            "status": "completed",
            "mode": "direct-local-no-voicebox-qwen-manifest",
            "exact_request": {
                "provider": "qwen",
                "manifest": manifest_info,
                "reference_audio": reference_info,
                "reference_length_policy": reference_length_policy,
                "reference_text": reference_text,
                "reference_text_source": reference_text_info,
                "language": args.language,
                "model_path": str(model_path),
                "base_seed": args.seed,
                "seed_derivation": "sha256-first-63-bits over namespace, base seed, and stable beat id",
                "consent_record": consent_info,
                "output_dir": str(output_dir),
                "report_dir": str(report_dir),
                "summary_report": str(summary_report),
                "force": args.force,
                "device": args.device,
                "qwen": {
                    "x_vector_only": args.x_vector_only,
                    "allow_long_reference_experiment": args.allow_long_reference_experiment,
                    "max_new_tokens_override": args.max_new_tokens,
                    "top_k": args.top_k,
                    "top_p": args.top_p,
                    "temperature": args.temperature,
                    "repetition_penalty": args.repetition_penalty,
                    "subtalker_top_k": args.subtalker_top_k,
                    "subtalker_top_p": args.subtalker_top_p,
                    "subtalker_temperature": args.subtalker_temperature,
                },
            },
            "provider_session": {
                **qwen_common,
                "model_instances_loaded": 1,
                "voice_prompts_created": 1,
                "completed_takes": len(summary_beats),
            },
            "beats": summary_beats,
            "provenance": shared_provenance,
            "elapsed_seconds_before_commit": time.perf_counter() - started,
        }
        summary_staging = _new_staging_path(report_dir, suffix=".json")
        staged_paths.append(summary_staging)
        _atomic_write_json(summary_staging, summary, force=False)

        # Recheck every final destination after the potentially long GPU run.
        # The summary is committed last and therefore marks a complete batch.
        for _, destination in staged_commits:
            _safe_destination(destination, force=args.force, label="manifest output", create_parent=False)
        _safe_destination(summary_report, force=args.force, label="manifest summary report", create_parent=False)
        for staged, destination in staged_commits:
            _commit_temporary(staged, destination, force=args.force)
        _commit_temporary(summary_staging, summary_report, force=args.force)
    finally:
        for staged in staged_paths:
            staged.unlink(missing_ok=True)

    print(
        json.dumps(
            {
                "summary_report": str(summary_report),
                "completed_beats": len(summary_beats),
                "output_dir": str(output_dir),
                "report_dir": str(report_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return EXIT_OK


def cmd_generate(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    output_path = Path(args.output).expanduser().resolve()
    report_path = Path(args.report).expanduser().resolve()
    _validate_generation_paths(output_path, report_path, force=args.force)
    text, text_info = _read_text_argument(args.text, args.text_file, label="speech text")
    reference_text, reference_text_info = _read_text_argument(
        args.reference_text,
        args.reference_text_file,
        label="reference transcript",
    )
    reference_path = Path(args.reference_audio).expanduser().resolve()
    reference_waveform, reference_sample_rate, reference_info = _inspect_reference_audio(reference_path)
    reference_length_policy: dict[str, Any] | None = None
    if args.provider == "qwen":
        reference_length_policy = _qwen_reference_length_policy(
            reference_info["duration_seconds"], args.allow_long_reference_experiment
        )
    consent_path = Path(args.consent_record).expanduser().resolve()
    consent_info = _validate_consent(consent_path, reference_info["sha256"])
    model_path = _resolve_local_directory(args.model_path, label="--model-path")
    model_config = _validate_model_config(model_path, args.provider)
    model_provenance = _directory_provenance(model_path)

    input_files = [reference_path, consent_path]
    for source in (text_info.get("path"), reference_text_info.get("path")):
        if isinstance(source, str):
            input_files.append(Path(source).resolve())
    protected_directories = [model_path]
    prompt_cache: Path | None = None
    if args.provider == "tada":
        codec_path_for_safety = _resolve_local_directory(args.tada_codec_path, label="--tada-codec-path")
        tokenizer_path_for_safety = _resolve_local_directory(args.tada_tokenizer_path, label="--tada-tokenizer-path")
        protected_directories.extend((codec_path_for_safety, tokenizer_path_for_safety))
        if args.prompt_cache:
            prompt_cache = Path(args.prompt_cache).expanduser().resolve()
    _reject_destructive_path_collisions(
        output=output_path,
        report=report_path,
        input_files=input_files,
        protected_directories=protected_directories,
        prompt_cache=prompt_cache,
    )

    _validate_seed(args.seed)
    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
    except ImportError as exc:
        raise DirectTTSError("direct generation requires numpy and torch") from exc
    _validate_device(torch, args.device)
    _seed_everything(torch, np, args.seed)
    runtime_info = _torch_runtime(torch, args.device)

    provider_extra_provenance: dict[str, Any] = {}
    if args.provider == "qwen":
        waveform, sample_rate, provider_report = _generate_qwen(
            args,
            text=text,
            reference_text=reference_text,
            reference_waveform=reference_waveform,
            reference_sample_rate=reference_sample_rate,
            model_path=model_path,
            model_config=model_config,
            torch=torch,
            np=np,
        )
        provider_report["reference_length_policy"] = reference_length_policy
    else:
        waveform, sample_rate, provider_report, provider_extra_provenance = _generate_tada(
            args,
            text=text,
            reference_text=reference_text,
            reference_waveform=reference_waveform,
            reference_sample_rate=reference_sample_rate,
            reference_info=reference_info,
            reference_text_info=reference_text_info,
            model_path=model_path,
            torch=torch,
            np=np,
        )

    pcm, canonical_audio = _canonicalize_output(waveform, sample_rate)
    _write_pcm16_wav(output_path, pcm, sample_rate, force=args.force)
    written_audio = _inspect_pcm16_wav(output_path)
    if written_audio["frames"] != canonical_audio["frames"]:
        raise DirectTTSError("written WAV frame count differs from the validated provider output")

    request_document: dict[str, Any] = {
        "provider": args.provider,
        "text": text,
        "text_source": text_info,
        "reference_audio": reference_info,
        "reference_text": reference_text,
        "reference_text_source": reference_text_info,
        "language": args.language,
        "model_path": str(model_path),
        "seed": args.seed,
        "consent_record": consent_info,
        "output": str(output_path),
        "force": args.force,
        "device": args.device,
    }
    if args.provider == "qwen":
        request_document["reference_length_policy"] = reference_length_policy
        request_document["qwen"] = {
            "x_vector_only": args.x_vector_only,
            "allow_long_reference_experiment": args.allow_long_reference_experiment,
            "max_new_tokens_override": args.max_new_tokens,
            "sampling": provider_report["sampling"],
        }
    else:
        request_document["tada"] = {
            "codec_path": str(Path(args.tada_codec_path).expanduser().resolve()),
            "tokenizer_path": str(Path(args.tada_tokenizer_path).expanduser().resolve()),
            "prompt_cache": str(Path(args.prompt_cache).expanduser().resolve()) if args.prompt_cache else None,
            "speed_up_factor": args.speed_up_factor,
            "normalize_text": args.normalize_text,
        }

    runner_path = Path(__file__).resolve()
    report = {
        "schema_version": SCHEMA_VERSION,
        "created_at": _utc_now(),
        "status": "completed",
        "mode": "direct-local-no-voicebox",
        "exact_request": request_document,
        "provider_result": provider_report,
        "canonical_audio_before_write": canonical_audio,
        "output_audio": written_audio,
        "provenance": {
            "runner": {"path": str(runner_path), "sha256": _sha256_file(runner_path)},
            "model": model_provenance,
            **provider_extra_provenance,
            "package_versions": _package_inventory(),
            "python": {"executable": sys.executable, "version": sys.version},
            "platform": platform.platform(),
            "torch_runtime": runtime_info,
            "network_used": False,
            "voicebox_used": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    _atomic_write_json(report_path, report, force=args.force)
    print(json.dumps({"output_audio": written_audio, "report": str(report_path)}, ensure_ascii=False, indent=2))
    return EXIT_OK


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be finite")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Direct local Qwen 1.7B Base or TADA voice cloning; never uses Voicebox, REST, MCP, or shell commands."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    preflight = subparsers.add_parser(
        "preflight",
        help="Report package and CUDA readiness without importing a TTS provider or loading a model.",
    )
    preflight.add_argument("--report", help="Optional JSON report path.")
    preflight.add_argument("--force", action="store_true", help="Atomically replace an existing report.")
    preflight.set_defaults(func=cmd_preflight)

    generate = subparsers.add_parser("generate", help="Generate one transcript-bound narration beat.")
    generate.add_argument("--provider", choices=("qwen", "tada"), required=True)
    text_group = generate.add_mutually_exclusive_group(required=True)
    text_group.add_argument("--text", help="Exact text to speak.")
    text_group.add_argument("--text-file", help="UTF-8 file containing exact text to speak.")
    generate.add_argument("--reference-audio", required=True, help="Authorized local reference recording.")
    reference_text_group = generate.add_mutually_exclusive_group(required=True)
    reference_text_group.add_argument("--reference-text", help="Exact transcript of --reference-audio.")
    reference_text_group.add_argument("--reference-text-file", help="UTF-8 reference transcript file.")
    generate.add_argument("--language", choices=("de", "en"), required=True)
    generate.add_argument("--model-path", required=True, help="Resolved local model snapshot containing config.json.")
    generate.add_argument("--seed", type=int, required=True)
    generate.add_argument("--consent-record", required=True, help="Validated JSON authorization bound to the reference hash.")
    generate.add_argument("--output", required=True, help="Destination mono PCM16 .wav path.")
    generate.add_argument("--report", required=True, help="Destination provenance .json path.")
    generate.add_argument("--force", action="store_true", help="Atomically replace existing output/report/cache files.")
    generate.add_argument("--device", default="cuda:0", help="CUDA device; default: cuda:0.")

    qwen = generate.add_argument_group("Qwen 1.7B Base options")
    qwen.add_argument("--x-vector-only", action="store_true", help="Use speaker embedding only; default is higher-fidelity ICL.")
    qwen.add_argument(
        "--allow-long-reference-experiment",
        action="store_true",
        help=(
            f"Explicitly allow a Qwen reference longer than {QWEN_REFERENCE_DEFAULT_MAX_SECONDS:.1f}s; "
            "experimental and recorded in the report."
        ),
    )
    qwen.add_argument("--max-new-tokens", type=int, help=f"Reviewed override; hard maximum {QWEN_ABSOLUTE_CAP}.")
    qwen.add_argument("--top-k", type=int, default=50)
    qwen.add_argument("--top-p", type=_finite_float, default=1.0)
    qwen.add_argument("--temperature", type=_finite_float, default=0.9)
    qwen.add_argument("--repetition-penalty", type=_finite_float, default=1.05)
    qwen.add_argument("--subtalker-top-k", type=int, default=50)
    qwen.add_argument("--subtalker-top-p", type=_finite_float, default=1.0)
    qwen.add_argument("--subtalker-temperature", type=_finite_float, default=0.9)

    tada = generate.add_argument_group("TADA options")
    tada.add_argument("--tada-codec-path", help="Required for TADA: local HumeAI/tada-codec snapshot.")
    tada.add_argument("--tada-tokenizer-path", help="Required for TADA: local compatible Llama 3.2 tokenizer snapshot.")
    tada.add_argument("--prompt-cache", help="Optional trusted EncoderOutput cache; a hash-binding sidecar is enforced.")
    tada.add_argument("--speed-up-factor", type=_finite_float, help="Optional TADA duration scaling factor (0.5 to 2.0).")
    tada.add_argument(
        "--normalize-text",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use TADA text normalization (default: enabled).",
    )
    generate.set_defaults(func=cmd_generate)

    manifest = subparsers.add_parser(
        "generate-manifest",
        help="Generate every Qwen beat from a manifest while loading the model and ICL prompt exactly once.",
    )
    manifest.add_argument("--provider", choices=("qwen",), required=True)
    manifest.add_argument("--manifest", required=True, help="JSON manifest with unique beats[].id and relative beats[].tts_file.")
    manifest.add_argument("--reference-audio", required=True, help="Authorized local reference recording.")
    manifest_reference_text = manifest.add_mutually_exclusive_group(required=True)
    manifest_reference_text.add_argument("--reference-text", help="Exact transcript of --reference-audio.")
    manifest_reference_text.add_argument("--reference-text-file", help="UTF-8 reference transcript file.")
    manifest.add_argument("--language", choices=("de", "en"), required=True)
    manifest.add_argument("--model-path", required=True, help="Resolved local Qwen 1.7B Base snapshot.")
    manifest.add_argument("--seed", type=int, required=True, help="Base seed; each beat receives a stable derived seed.")
    manifest.add_argument("--consent-record", required=True, help="Validated JSON authorization bound to the reference hash.")
    manifest.add_argument("--output-dir", required=True, help="Destination directory for <beat-id>.wav files.")
    manifest.add_argument("--report-dir", required=True, help=f"Destination for <beat-id>.json and {MANIFEST_REPORT_NAME}.")
    manifest.add_argument("--force", action="store_true", help="Replace the complete destination set only after all takes pass.")
    manifest.add_argument("--device", default="cuda:0", help="CUDA device; default: cuda:0.")
    manifest.add_argument("--x-vector-only", action="store_true", help="Use speaker embedding only; default is higher-fidelity ICL.")
    manifest.add_argument(
        "--allow-long-reference-experiment",
        action="store_true",
        help=(
            f"Explicitly allow a Qwen reference longer than {QWEN_REFERENCE_DEFAULT_MAX_SECONDS:.1f}s; "
            "experimental and recorded in every report."
        ),
    )
    manifest.add_argument("--max-new-tokens", type=int, help=f"Reviewed per-beat override; hard maximum {QWEN_ABSOLUTE_CAP}.")
    manifest.add_argument("--top-k", type=int, default=50)
    manifest.add_argument("--top-p", type=_finite_float, default=1.0)
    manifest.add_argument("--temperature", type=_finite_float, default=0.9)
    manifest.add_argument("--repetition-penalty", type=_finite_float, default=1.05)
    manifest.add_argument("--subtalker-top-k", type=int, default=50)
    manifest.add_argument("--subtalker-top-p", type=_finite_float, default=1.0)
    manifest.add_argument("--subtalker-temperature", type=_finite_float, default=0.9)
    manifest.set_defaults(func=cmd_generate_manifest)
    return parser


def _validate_qwen_arguments(args: argparse.Namespace) -> None:
    if args.top_k < 1 or args.subtalker_top_k < 1:
        raise DirectTTSError("Qwen top-k values must be positive")
    for name in ("top_p", "subtalker_top_p"):
        if not 0.0 < getattr(args, name) <= 1.0:
            raise DirectTTSError(f"--{name.replace('_', '-')} must be in (0, 1]")
    for name in ("temperature", "subtalker_temperature", "repetition_penalty"):
        if getattr(args, name) <= 0:
            raise DirectTTSError(f"--{name.replace('_', '-')} must be positive")


def _validate_provider_arguments(args: argparse.Namespace) -> None:
    if args.command == "generate-manifest":
        if args.provider != "qwen":
            raise DirectTTSError("generate-manifest currently supports only --provider qwen")
        _validate_qwen_arguments(args)
        return
    if args.command != "generate":
        return
    if args.provider == "tada":
        if args.allow_long_reference_experiment:
            raise DirectTTSError("--allow-long-reference-experiment is a Qwen-only safety override")
        if not args.tada_codec_path or not args.tada_tokenizer_path:
            raise DirectTTSError("TADA requires --tada-codec-path and --tada-tokenizer-path for offline reproducibility")
        if args.speed_up_factor is not None and not 0.5 <= args.speed_up_factor <= 2.0:
            raise DirectTTSError("--speed-up-factor must be between 0.5 and 2.0")
    else:
        if args.prompt_cache or args.speed_up_factor is not None or args.tada_codec_path or args.tada_tokenizer_path:
            raise DirectTTSError("TADA-specific arguments cannot be used with --provider qwen")
        _validate_qwen_arguments(args)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _validate_provider_arguments(args)
        return int(args.func(args))
    except DirectTTSError as exc:
        print(f"direct_tts: {exc}", file=sys.stderr)
        return EXIT_SETUP_ERROR
    except KeyboardInterrupt:
        print("direct_tts: interrupted; no running model job was cancelled externally", file=sys.stderr)
        return EXIT_GENERATION_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
