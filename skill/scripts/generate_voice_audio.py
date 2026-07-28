#!/usr/bin/env python3
"""Turn exact UTF-8 text into one local spoken-word WAV.

This is the high-level entry point for the generate-voice-audio skill. It
supports a high-quality Qwen voice-clone path and a fast preset-voice path
routed by a compact CPU fastText detector. Both paths segment text without
rewriting it, assemble on an integer sample clock, and optionally check the
finished WAV with a local Whisper snapshot. Setup commands can create the
Qwen Base profile from either an authorized recording or a reviewed synthetic
reference generated once with Qwen VoiceDesign.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

# Keep the globally installed skill tree free of runtime bytecode artifacts.
sys.dont_write_bytecode = True

import direct_tts as core
import fast_tts
import model_manager
import qwen_voice_setup


SCHEMA_VERSION = "2.0"
DEFAULT_PROFILE = Path(
    os.environ.get(
        "GENERATE_VOICE_AUDIO_PROFILE",
        str(
            Path.home()
            / ".config"
            / "generate-voice-audio"
            / "profile.json"
        ),
    )
)
DEFAULT_TARGET_SECONDS = 10.0
DEFAULT_MIN_SECONDS = 4.0
DEFAULT_MAX_SECONDS = 18.0
DEFAULT_CHARS_PER_SECOND = 13.5
DEFAULT_WORDS_PER_SECOND = 2.35
DEFAULT_INTER_SEGMENT_MS = 80
DEFAULT_PARAGRAPH_MS = 220
MAX_SEGMENTS = 4096
LANGUAGES = {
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
BOUNDARY_PENALTY = {
    "paragraph": 0.0,
    "sentence": 0.05,
    "clause": 0.35,
    "comma": 0.75,
    "whitespace": 1.50,
    "hard": 3.00,
    "end": 0.0,
}


def _managed_model_path(
    asset_key: str,
    explicit_path: str | None,
) -> str | None:
    """Resolve a provider snapshot without allowing an implicit network call."""

    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.is_dir():
            raise VoiceAudioError(
                f"configured {asset_key} snapshot does not exist: {path}"
            )
        return str(path)
    path = model_manager.managed_model_path(asset_key)
    return str(path) if path is not None else None


def _emit_model_event(event: dict[str, Any]) -> None:
    print(
        json.dumps(event, ensure_ascii=False, sort_keys=True),
        file=sys.stderr,
        flush=True,
    )


def _ensure_routed_fast_provider(
    args: argparse.Namespace,
    *,
    language: str,
    provider: str,
) -> tuple[str | None, str | None]:
    kokoro = (
        _managed_model_path("kokoro", args.kokoro_model_path)
        if provider == "kokoro"
        else None
    )
    supertonic = (
        _managed_model_path("supertonic-3", args.supertonic_model_path)
        if provider == "supertonic"
        else None
    )
    if kokoro or supertonic:
        return kokoro, supertonic

    plan = model_manager.plan_document(
        ("fast",),
        fast_provider=provider,
    )
    if not args.confirm_model_download:
        print(
            json.dumps(
                {
                    "status": "model_download_confirmation_required",
                    "detected_language": language,
                    "routed_provider": provider,
                    "plan": plan,
                    "next": (
                        "Show this plan to the user. If approved, repeat the "
                        "same generation command with --confirm-model-download."
                    ),
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        raise VoiceAudioError(
            f"{provider} is required for detected language {language!r} but is "
            "not installed"
        )

    model_manager.apply_features(
        ("fast",),
        fast_provider=provider,
        select=False,
        confirm_download=True,
        emit=_emit_model_event,
    )
    return (
        _managed_model_path("kokoro", args.kokoro_model_path)
        if provider == "kokoro"
        else None,
        _managed_model_path("supertonic-3", args.supertonic_model_path)
        if provider == "supertonic"
        else None,
    )
ABBREVIATIONS = {
    "abb.",
    "abs.",
    "b.",
    "bsp.",
    "bzw.",
    "ca.",
    "d.",
    "dr.",
    "etc.",
    "ggf.",
    "inkl.",
    "jan.",
    "max.",
    "min.",
    "nr.",
    "prof.",
    "s.",
    "sog.",
    "str.",
    "u.",
    "usw.",
    "vgl.",
    "z.",
}


class VoiceAudioError(RuntimeError):
    """Raised for profile, segmentation, generation, or QA failures."""


@dataclass(frozen=True)
class Segment:
    index: int
    segment_id: str
    text: str
    source_start: int
    source_end: int
    boundary: str
    estimated_seconds: float


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise VoiceAudioError(f"invalid {label} JSON {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise VoiceAudioError(f"{label} must be a JSON object: {path}")
    return document


def _resolve_profile_path(profile_path: Path, value: Any, *, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise VoiceAudioError(f"profile requires a non-empty {label}")
    supplied = Path(value).expanduser()
    if not supplied.is_absolute():
        supplied = profile_path.parent / supplied
    return supplied.resolve()


def _profile_file(
    profile_path: Path,
    section: dict[str, Any],
    *,
    label: str,
    require_hash: bool,
) -> tuple[Path, str]:
    path = _resolve_profile_path(profile_path, section.get("path"), label=f"{label}.path")
    if not path.is_file():
        raise VoiceAudioError(f"{label} does not exist: {path}")
    observed = _sha256_file(path)
    expected = section.get("sha256")
    if require_hash and (not isinstance(expected, str) or not expected):
        raise VoiceAudioError(f"profile requires {label}.sha256")
    if isinstance(expected, str) and expected and observed.casefold() != expected.casefold():
        raise VoiceAudioError(
            f"{label} hash differs from the selected profile: expected {expected}, observed {observed}"
        )
    return path, observed


def load_profile(path: Path, *, distribution: str) -> dict[str, Any]:
    profile_path = path.expanduser().resolve()
    if not profile_path.is_file():
        raise VoiceAudioError(f"voice profile does not exist: {profile_path}")
    document = _read_json(profile_path, label="voice profile")
    if document.get("provider") != "qwen":
        raise VoiceAudioError("this skill requires a Qwen voice profile")
    if document.get("model_id") != "Qwen/Qwen3-TTS-12Hz-1.7B-Base":
        raise VoiceAudioError("profile must select Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    language = document.get("language")
    if language not in LANGUAGES:
        raise VoiceAudioError(
            "profile language must be one of: " + ", ".join(sorted(LANGUAGES))
        )

    reference_section = document.get("reference_audio")
    transcript_section = document.get("reference_transcript")
    consent_section = document.get("consent_record")
    if not isinstance(reference_section, dict):
        raise VoiceAudioError("profile requires reference_audio")
    if not isinstance(transcript_section, dict):
        raise VoiceAudioError("profile requires reference_transcript")
    if not isinstance(consent_section, dict):
        raise VoiceAudioError("profile requires consent_record")
    reference_path, reference_sha = _profile_file(
        profile_path, reference_section, label="reference audio", require_hash=True
    )
    transcript_path, transcript_sha = _profile_file(
        profile_path, transcript_section, label="reference transcript", require_hash=True
    )
    consent_path = _resolve_profile_path(
        profile_path, consent_section.get("path"), label="consent_record.path"
    )
    if not consent_path.is_file():
        raise VoiceAudioError(f"consent record does not exist: {consent_path}")
    model_path = _resolve_profile_path(
        profile_path, document.get("model_path"), label="model_path"
    )
    if not model_path.is_dir():
        raise VoiceAudioError(f"model snapshot does not exist: {model_path}")

    distribution_policy = document.get("distribution")
    if not isinstance(distribution_policy, dict):
        raise VoiceAudioError("profile requires a distribution policy")
    permission_field = {
        "private": "private_use",
        "public": "public_distribution",
        "commercial": "commercial_use",
    }[distribution]
    if distribution_policy.get(permission_field) is not True:
        raise VoiceAudioError(
            f"profile does not authorize {distribution!r} use; required {permission_field}=true"
        )

    defaults = document.get("generation_defaults")
    if not isinstance(defaults, dict):
        defaults = {}
    return {
        "path": profile_path,
        "sha256": _sha256_file(profile_path),
        "document": document,
        "language": language,
        "model_path": model_path,
        "reference_audio": reference_path,
        "reference_audio_sha256": reference_sha,
        "reference_transcript": transcript_path,
        "reference_transcript_sha256": transcript_sha,
        "consent_record": consent_path,
        "voice_origin": (
            document.get("voice_origin")
            if isinstance(document.get("voice_origin"), dict)
            else {
                "kind": "external_authorized_reference",
                "identifiable_person_imitation_requested": False,
            }
        ),
        "defaults": defaults,
        "distribution": distribution,
    }


def read_target_text(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    if args.text_file:
        path = Path(args.text_file).expanduser().resolve()
        if not path.is_file():
            raise VoiceAudioError(f"text file does not exist: {path}")
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            raise VoiceAudioError(f"cannot read UTF-8 text file {path}: {exc}") from exc
        source = {"kind": "file", "path": str(path), "file_sha256": _sha256_file(path)}
    else:
        raw = args.text or ""
        source = {"kind": "argument", "path": None, "file_sha256": None}
    text = raw.strip()
    if not text:
        raise VoiceAudioError("target text must not be empty")
    source.update(
        {
            "utf8_sha256": _sha256_text(text),
            "characters": len(text),
            "words": len(re.findall(r"\w+", text, flags=re.UNICODE)),
        }
    )
    return text, source


def estimate_seconds(text: str) -> float:
    normalized = " ".join(text.split())
    words = re.findall(r"\w+", normalized, flags=re.UNICODE)
    return max(0.5, len(words) / DEFAULT_WORDS_PER_SECOND, len(normalized) / DEFAULT_CHARS_PER_SECOND)


def _is_abbreviation(text: str, punctuation_end: int) -> bool:
    prefix = text[:punctuation_end].rstrip("”\"’')]} ")
    match = re.search(r"([\wÄÖÜäöüß]+)\.$", prefix, flags=re.UNICODE)
    if not match:
        return False
    token = f"{match.group(1).casefold()}."
    if token in ABBREVIATIONS:
        return True
    return len(match.group(1)) == 1 and match.group(1).isupper()


def _boundary_candidates(text: str) -> dict[int, str]:
    candidates: dict[int, str] = {len(text): "end"}

    def add(position: int, kind: str) -> None:
        if position <= 0 or position > len(text):
            return
        current = candidates.get(position)
        if current is None or BOUNDARY_PENALTY[kind] < BOUNDARY_PENALTY[current]:
            candidates[position] = kind

    for match in re.finditer(r"\n[ \t]*\n+", text):
        add(match.end(), "paragraph")
    for match in re.finditer(r"[.!?…]+[”\"’')\]]*", text):
        end = match.end()
        if end < len(text) and not text[end].isspace():
            continue
        if match.group(0).startswith(".") and _is_abbreviation(text, end):
            continue
        add(end, "sentence")
    for match in re.finditer(r"[;:][”\"’')\]]*(?=\s|$)", text):
        add(match.end(), "clause")
    for match in re.finditer(r",(?=\s|$)|\s+[—–-]\s+", text):
        add(match.end(), "comma")
    for match in re.finditer(r"\s+", text):
        add(match.start(), "whitespace")
    return candidates


def segment_text(
    text: str,
    *,
    target_seconds: float,
    min_seconds: float,
    max_seconds: float,
) -> list[Segment]:
    if not 1.0 <= min_seconds <= target_seconds <= max_seconds <= 45.0:
        raise VoiceAudioError(
            "segmentation requires 1 <= min-seconds <= target-seconds <= max-seconds <= 45"
        )
    candidates = _boundary_candidates(text)
    ordered = sorted(candidates)
    segments: list[Segment] = []
    start = 0
    while start < len(text):
        while start < len(text) and text[start].isspace():
            start += 1
        if start >= len(text):
            break
        remaining_text = text[start:].strip()
        if estimate_seconds(remaining_text) <= max_seconds:
            end = len(text)
            kind = "end"
        else:
            viable: list[tuple[float, int, str, float]] = []
            for position in ordered:
                if position <= start:
                    continue
                candidate_text = text[start:position].strip()
                if not candidate_text:
                    continue
                duration = estimate_seconds(candidate_text)
                if duration > max_seconds:
                    if position - start > int(max_seconds * DEFAULT_CHARS_PER_SECOND * 1.4):
                        break
                    continue
                remaining = text[position:].strip()
                remaining_duration = estimate_seconds(remaining) if remaining else 0.0
                short_penalty = (
                    2.5 * ((min_seconds - duration) / min_seconds) ** 2
                    if duration < min_seconds
                    else 0.0
                )
                tail_penalty = (
                    2.0 * ((min_seconds - remaining_duration) / min_seconds) ** 2
                    if remaining and remaining_duration < min_seconds
                    else 0.0
                )
                kind_at_position = candidates[position]
                score = (
                    abs(duration - target_seconds) / target_seconds
                    + BOUNDARY_PENALTY[kind_at_position]
                    + short_penalty
                    + tail_penalty
                )
                viable.append((score, position, kind_at_position, duration))
            if viable:
                _, end, kind, _ = min(viable, key=lambda item: (item[0], -item[1]))
            else:
                approximate = min(
                    len(text),
                    start + max(1, int(max_seconds * DEFAULT_CHARS_PER_SECOND)),
                )
                whitespace = [
                    match.start()
                    for match in re.finditer(r"\s+", text[start:approximate])
                    if match.start() > 0
                ]
                end = start + (whitespace[-1] if whitespace else approximate - start)
                kind = "hard"
                if end <= start:
                    raise VoiceAudioError("could not find a safe segmentation boundary")

        segment_value = text[start:end].strip()
        if not segment_value:
            raise VoiceAudioError("segmentation produced an empty segment")
        actual_start = text.find(segment_value, start, end + 1)
        actual_end = actual_start + len(segment_value)
        segments.append(
            Segment(
                index=len(segments) + 1,
                segment_id=f"segment-{len(segments) + 1:04d}",
                text=segment_value,
                source_start=actual_start,
                source_end=actual_end,
                boundary=kind,
                estimated_seconds=estimate_seconds(segment_value),
            )
        )
        if len(segments) > MAX_SEGMENTS:
            raise VoiceAudioError(f"text exceeds the safety ceiling of {MAX_SEGMENTS} segments")
        start = end

    if not segments:
        raise VoiceAudioError("segmentation produced no text")
    reconstructed = " ".join(segment.text for segment in segments)
    if " ".join(reconstructed.split()) != " ".join(text.split()):
        raise VoiceAudioError("segmentation changed non-whitespace target text")
    return segments


def _segment_document(text: str, source: dict[str, Any], segments: list[Segment]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "target_text": {
            **source,
            "exact_text": text,
            "normalized_whitespace_sha256": _sha256_text(" ".join(text.split())),
        },
        "segmentation": {
            "method": "deterministic punctuation-aware greedy scoring; no language-model rewriting",
            "segments": [
                {
                    "index": item.index,
                    "id": item.segment_id,
                    "text": item.text,
                    "text_utf8_sha256": _sha256_text(item.text),
                    "source_start": item.source_start,
                    "source_end_exclusive": item.source_end,
                    "boundary": item.boundary,
                    "estimated_seconds": item.estimated_seconds,
                }
                for item in segments
            ],
        },
    }


def _derived_seed(base_seed: int, segment_id: str) -> dict[str, Any]:
    namespace = "generate-voice-audio/qwen-segment-seed/v1"
    payload = b"\0".join(
        (namespace.encode("ascii"), str(base_seed).encode("ascii"), segment_id.encode("ascii"))
    )
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "algorithm": "sha256-first-63-bits",
        "namespace": namespace,
        "base_seed": base_seed,
        "segment_id": segment_id,
        "derivation_sha256": digest,
        "derived_seed": int.from_bytes(bytes.fromhex(digest[:16]), "big") & (2**63 - 1),
    }


def _new_staging_file(parent: Path, suffix: str) -> Path:
    descriptor, value = tempfile.mkstemp(prefix=".generate-voice-audio-", suffix=suffix, dir=parent)
    os.close(descriptor)
    path = Path(value)
    path.unlink()
    return path


def _check_output(path: Path, *, suffix: str, force: bool, label: str) -> None:
    if path.suffix.casefold() != suffix:
        raise VoiceAudioError(f"{label} must end in {suffix}: {path}")
    if path.is_symlink():
        raise VoiceAudioError(f"refusing symbolic-link {label}: {path}")
    if path.exists() and not force:
        raise VoiceAudioError(f"{label} exists; pass --force to replace it: {path}")
    if path.exists() and not path.is_file():
        raise VoiceAudioError(f"{label} is not a regular file: {path}")


def _resolve_whisper_snapshot(value: str | None) -> Path:
    if value:
        path = Path(value).expanduser().resolve()
        if not (path / "config.json").is_file():
            raise VoiceAudioError(f"Whisper model snapshot is invalid: {path}")
        return path
    snapshots = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--openai--whisper-large-v3-turbo"
        / "snapshots"
    )
    matches = sorted(
        (path for path in snapshots.iterdir() if path.is_dir() and (path / "config.json").is_file()),
        key=lambda path: path.name,
    ) if snapshots.is_dir() else []
    if len(matches) != 1:
        raise VoiceAudioError(
            "verification is enabled but exactly one local Whisper large-v3-turbo snapshot "
            "could not be discovered; pass --whisper-model-path or --no-verify"
        )
    return matches[0].resolve()


def _write_assembled_wav(
    destination: Path,
    part_paths: list[Path],
    segments: list[Segment],
    *,
    sample_rate: int,
    inter_samples: int,
    paragraph_samples: int,
) -> tuple[int, list[dict[str, Any]]]:
    part_frames: list[int] = []
    for part in part_paths:
        with wave.open(str(part), "rb") as reader:
            if (
                reader.getnchannels() != 1
                or reader.getsampwidth() != 2
                or reader.getframerate() != sample_rate
                or reader.getcomptype() != "NONE"
            ):
                raise VoiceAudioError(f"segment WAV has an unexpected format: {part}")
            frames = reader.getnframes()
            if frames <= 0:
                raise VoiceAudioError(f"segment WAV is empty: {part}")
            part_frames.append(frames)
    silence_after = [
        0 if index + 1 == len(segments)
        else paragraph_samples if segment.boundary == "paragraph"
        else inter_samples
        for index, segment in enumerate(segments)
    ]
    total_samples = sum(part_frames) + sum(silence_after)
    if total_samples * 2 > 0xFFFFFFFF - 36:
        raise VoiceAudioError("assembled PCM exceeds the classic RIFF/WAV size limit")

    zero_chunk = b"\0" * (65536 * 2)
    cues: list[dict[str, Any]] = []
    cursor = 0
    with wave.open(str(destination), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        for segment, part, frames, pause in zip(segments, part_paths, part_frames, silence_after):
            start = cursor
            with wave.open(str(part), "rb") as reader:
                while data := reader.readframes(524288):
                    writer.writeframesraw(data)
            cursor += frames
            cues.append(
                {
                    "index": segment.index,
                    "id": segment.segment_id,
                    "start_sample": start,
                    "end_sample_exclusive": cursor,
                    "duration_samples": frames,
                    "start_seconds": start / sample_rate,
                    "end_seconds": cursor / sample_rate,
                    "duration_seconds": frames / sample_rate,
                    "silence_after_samples": pause,
                    "text": segment.text,
                    "text_utf8_sha256": _sha256_text(segment.text),
                }
            )
            remaining = pause
            while remaining:
                count = min(remaining, 65536)
                writer.writeframesraw(zero_chunk[: count * 2])
                remaining -= count
            cursor += pause
    if cursor != total_samples:
        raise VoiceAudioError("internal assembled sample-count mismatch")
    return total_samples, cues


def _run_verification(
    *,
    audio_path: Path,
    text: str,
    language: str,
    model_path: Path,
    temporary_directory: Path,
) -> tuple[dict[str, Any], Path]:
    source_text = temporary_directory / "exact-target.txt"
    source_text.write_text(text, encoding="utf-8", newline="\n")
    verification_path = temporary_directory / "whisper-verification.json"
    verifier = Path(__file__).resolve().with_name("direct_whisper.py")
    command = [
        sys.executable,
        str(verifier),
        str(audio_path),
        "--model-path",
        str(model_path),
        "--model-label",
        "turbo",
        "--language",
        language,
        "--reference-text-file",
        str(source_text),
        "--output",
        str(verification_path),
        "--device",
        "auto",
    ]
    result = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        shell=False,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "no diagnostic output"
        raise VoiceAudioError(f"Whisper verification failed: {detail}")
    return _read_json(verification_path, label="Whisper verification"), verification_path


def _generation_namespace(args: argparse.Namespace, profile: dict[str, Any]) -> argparse.Namespace:
    defaults = profile["defaults"]

    def choose(name: str, fallback: Any) -> Any:
        value = getattr(args, name)
        return defaults.get(name, fallback) if value is None else value

    return argparse.Namespace(
        language=(
            profile["language"]
            if not args.language or args.language == "auto"
            else args.language
        ),
        device=args.device,
        seed=int(choose("seed", 421337)),
        x_vector_only=bool(choose("x_vector_only", False)),
        allow_long_reference_experiment=bool(
            choose("allow_long_reference_experiment", False)
        ),
        max_new_tokens=args.max_new_tokens,
        top_k=int(choose("top_k", 50)),
        top_p=float(choose("top_p", 1.0)),
        temperature=float(choose("temperature", 0.9)),
        repetition_penalty=float(choose("repetition_penalty", 1.05)),
        subtalker_top_k=int(choose("subtalker_top_k", 50)),
        subtalker_top_p=float(choose("subtalker_top_p", 1.0)),
        subtalker_temperature=float(choose("subtalker_temperature", 0.9)),
    )


def cmd_plan(args: argparse.Namespace) -> int:
    text, source = read_target_text(args)
    segments = segment_text(
        text,
        target_seconds=args.target_seconds,
        min_seconds=args.min_seconds,
        max_seconds=args.max_seconds,
    )
    document = _segment_document(text, source, segments)
    document["segmentation"].update(
        {
            "target_seconds": args.target_seconds,
            "min_seconds": args.min_seconds,
            "max_seconds": args.max_seconds,
            "segment_count": len(segments),
        }
    )
    encoded = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        output = Path(args.output).expanduser().resolve()
        _check_output(output, suffix=".json", force=args.force, label="plan output")
        core._atomic_write_json(output, document, force=args.force)
    print(encoded, end="")
    return 0


def _cmd_doctor_good(args: argparse.Namespace) -> int:
    profile = load_profile(
        Path(args.profile or DEFAULT_PROFILE), distribution=args.distribution
    )
    reference_waveform, reference_rate, reference_info = core._inspect_reference_audio(
        profile["reference_audio"]
    )
    del reference_waveform
    reference_policy = core._qwen_reference_length_policy(
        reference_info["duration_seconds"], args.allow_long_reference_experiment
    )
    model_config = core._validate_model_config(profile["model_path"], "qwen")
    consent = core._validate_consent(
        profile["consent_record"], profile["reference_audio_sha256"]
    )
    whisper = None
    whisper_error = None
    try:
        whisper = str(_resolve_whisper_snapshot(args.whisper_model_path))
    except VoiceAudioError as exc:
        whisper_error = str(exc)
    runtime_errors: list[str] = []
    installed_qwen = core._package_version("qwen-tts")
    if installed_qwen != core.QWEN_PACKAGE_VERSION:
        runtime_errors.append(
            f"qwen-tts=={core.QWEN_PACKAGE_VERSION} is required; "
            f"found {installed_qwen!r}"
        )
    try:
        import qwen_tts  # type: ignore  # noqa: F401
    except Exception as exc:
        runtime_errors.append(f"cannot import qwen_tts: {exc}")
    torch_runtime = None
    try:
        import torch  # type: ignore

        core._validate_device(torch, args.device)
        torch_runtime = core._torch_runtime(torch, args.device)
    except Exception as exc:
        runtime_errors.append(f"CUDA/BF16 device validation failed: {exc}")
    ready = not runtime_errors and bool(whisper or args.no_require_whisper)
    document = {
        "schema_version": SCHEMA_VERSION,
        "status": "ready" if ready else "incomplete",
        "runtime": core._preflight_document(),
        "runtime_validation_errors": runtime_errors,
        "requested_device": args.device,
        "torch_runtime": torch_runtime,
        "profile": {
            "path": str(profile["path"]),
            "sha256": profile["sha256"],
            "profile_id": profile["document"].get("profile_id"),
            "language": profile["language"],
            "distribution": args.distribution,
            "voice_origin": profile["voice_origin"],
        },
        "reference_audio": reference_info,
        "reference_sample_rate": reference_rate,
        "reference_length_policy": reference_policy,
        "model": {
            "path": str(profile["model_path"]),
            "model_type": model_config.get("model_type"),
            "tts_model_type": model_config.get("tts_model_type"),
            "tts_model_size": model_config.get("tts_model_size"),
        },
        "consent": consent,
        "whisper_model_path": whisper,
        "whisper_error": whisper_error,
    }
    print(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if document["status"] == "ready" else 2


def _cmd_doctor_fast(args: argparse.Namespace) -> int:
    kokoro_model_path = (
        _managed_model_path("kokoro", args.kokoro_model_path)
        if args.fast_provider == "kokoro"
        else None
    )
    supertonic_model_path = (
        _managed_model_path("supertonic-3", args.supertonic_model_path)
        if args.fast_provider == "supertonic"
        else None
    )
    document = fast_tts.doctor_document(
        model_path=Path(args.fasttext_model),
        allow_download=False,
        requested_provider=args.fast_provider,
        hardware=args.hardware,
        kokoro_model_path=kokoro_model_path,
        supertonic_model_path=supertonic_model_path,
    )
    whisper = None
    whisper_error = None
    try:
        whisper = str(_resolve_whisper_snapshot(args.whisper_model_path))
    except VoiceAudioError as exc:
        whisper_error = str(exc)
    document.update(
        {
            "schema_version": SCHEMA_VERSION,
            "whisper_model_path": whisper,
            "whisper_error": whisper_error,
        }
    )
    if not whisper and not args.no_require_whisper:
        document["status"] = "incomplete"
    print(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if document["status"] == "ready" else 2


def cmd_doctor(args: argparse.Namespace) -> int:
    return (
        _cmd_doctor_fast(args)
        if args.quality == "fast"
        else _cmd_doctor_good(args)
    )


def _cmd_generate_good(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    output = Path(args.output).expanduser().resolve()
    report = (
        Path(args.report).expanduser().resolve()
        if args.report
        else output.with_suffix(".json")
    )
    verification_output = (
        Path(args.verification_report).expanduser().resolve()
        if args.verification_report
        else output.with_name(f"{output.stem}.verification.json")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    _check_output(output, suffix=".wav", force=args.force, label="audio output")
    _check_output(report, suffix=".json", force=args.force, label="generation report")
    if output == report:
        raise VoiceAudioError("audio output and generation report must differ")
    if args.verify:
        verification_output.parent.mkdir(parents=True, exist_ok=True)
        _check_output(
            verification_output,
            suffix=".json",
            force=args.force,
            label="verification report",
        )
        if verification_output in {output, report}:
            raise VoiceAudioError("verification report must differ from all other outputs")

    parts_destination = output.with_name(f"{output.stem}.parts") if args.keep_parts else None
    if parts_destination is not None and parts_destination.exists():
        raise VoiceAudioError(
            f"parts directory already exists and is never replaced recursively: {parts_destination}"
        )

    profile = load_profile(
        Path(args.profile or DEFAULT_PROFILE), distribution=args.distribution
    )
    generation_args = _generation_namespace(args, profile)
    core._validate_seed(generation_args.seed)
    core._validate_qwen_arguments(generation_args)
    if generation_args.language not in LANGUAGES:
        raise VoiceAudioError(
            "language must be one of: " + ", ".join(sorted(LANGUAGES))
        )

    text, source = read_target_text(args)
    segments = segment_text(
        text,
        target_seconds=args.target_seconds,
        min_seconds=args.min_seconds,
        max_seconds=args.max_seconds,
    )
    segment_document = _segment_document(text, source, segments)

    reference_text = profile["reference_transcript"].read_text(
        encoding="utf-8-sig"
    ).strip()
    if not reference_text:
        raise VoiceAudioError("reference transcript is empty")
    reference_waveform, reference_rate, reference_info = core._inspect_reference_audio(
        profile["reference_audio"]
    )
    reference_policy = core._qwen_reference_length_policy(
        reference_info["duration_seconds"],
        generation_args.allow_long_reference_experiment,
    )
    consent = core._validate_consent(
        profile["consent_record"], reference_info["sha256"]
    )
    model_config = core._validate_model_config(profile["model_path"], "qwen")
    model_provenance = core._directory_provenance(profile["model_path"])

    whisper_path = _resolve_whisper_snapshot(args.whisper_model_path) if args.verify else None
    temporary_root = Path(tempfile.mkdtemp(prefix="generate-voice-audio-"))
    staged_output = _new_staging_file(output.parent, ".wav")
    staged_report = _new_staging_file(report.parent, ".json")
    staged_verification: Path | None = None
    staged_parts: Path | None = None
    model = None
    prompt = None
    segment_results: list[dict[str, Any]] = []
    verification: dict[str, Any] | None = None
    status = "completed"
    exit_code = 0
    try:
        try:
            import numpy as np  # type: ignore
            import torch  # type: ignore
        except ImportError as exc:
            raise VoiceAudioError("generation requires numpy and torch") from exc
        core._validate_device(torch, generation_args.device)
        core._seed_everything(torch, np, generation_args.seed)
        runtime_info = core._torch_runtime(torch, generation_args.device)
        model, prompt, frames_per_second, common_report = core._load_qwen_model_and_prompt(
            generation_args,
            reference_text=reference_text,
            reference_waveform=reference_waveform,
            reference_sample_rate=reference_rate,
            model_path=profile["model_path"],
            model_config=model_config,
            torch=torch,
            np=np,
        )
        common_report["reference_length_policy"] = reference_policy
        part_paths: list[Path] = []
        sample_rate: int | None = None
        for segment in segments:
            seed_info = _derived_seed(generation_args.seed, segment.segment_id)
            waveform, observed_rate, take_report = core._generate_qwen_take(
                generation_args,
                model=model,
                prompt=prompt,
                text=segment.text,
                seed=int(seed_info["derived_seed"]),
                frames_per_second=frames_per_second,
                torch=torch,
                np=np,
            )
            if sample_rate is None:
                sample_rate = observed_rate
            elif observed_rate != sample_rate:
                raise VoiceAudioError(
                    f"Qwen sample rate changed between segments: {sample_rate} -> {observed_rate}"
                )
            pcm, canonical = core._canonicalize_output(waveform, observed_rate)
            part = temporary_root / f"{segment.segment_id}.wav"
            core._write_pcm16_wav(part, pcm, observed_rate, force=False)
            part_info = core._inspect_pcm16_wav(part)
            if part_info["frames"] != canonical["frames"]:
                raise VoiceAudioError(f"WAV frame mismatch for {segment.segment_id}")
            part_paths.append(part)
            segment_results.append(
                {
                    "id": segment.segment_id,
                    "text": segment.text,
                    "text_utf8_sha256": _sha256_text(segment.text),
                    "source_start": segment.source_start,
                    "source_end_exclusive": segment.source_end,
                    "boundary": segment.boundary,
                    "estimated_seconds": segment.estimated_seconds,
                    "seed": seed_info,
                    "provider_result": take_report,
                    "audio": {
                        **part_info,
                        "path": (
                            str(parts_destination / part.name)
                            if parts_destination is not None
                            else None
                        ),
                    },
                }
            )
        if sample_rate is None:
            raise VoiceAudioError("Qwen produced no segments")
        inter_samples = round(args.inter_segment_ms * sample_rate / 1000)
        paragraph_samples = round(args.paragraph_ms * sample_rate / 1000)
        total_samples, cues = _write_assembled_wav(
            staged_output,
            part_paths,
            segments,
            sample_rate=sample_rate,
            inter_samples=inter_samples,
            paragraph_samples=paragraph_samples,
        )
        assembled_info = core._inspect_pcm16_wav(staged_output)
        if assembled_info["frames"] != total_samples:
            raise VoiceAudioError("assembled WAV frame count differs from the computed clock")

        if parts_destination is not None:
            staged_parts = Path(
                tempfile.mkdtemp(prefix=f".{parts_destination.name}-", dir=parts_destination.parent)
            )
            for part in part_paths:
                shutil.copy2(part, staged_parts / part.name)

        del model, prompt, reference_waveform
        model = None
        prompt = None
        gc.collect()
        torch.cuda.empty_cache()

        if args.verify and whisper_path is not None:
            verification, verification_temp = _run_verification(
                audio_path=staged_output,
                text=text,
                language=generation_args.language,
                model_path=whisper_path,
                temporary_directory=temporary_root,
            )
            quality = verification.get("quality")
            accuracy = quality.get("word_accuracy") if isinstance(quality, dict) else None
            if not isinstance(accuracy, (int, float)) or not math.isfinite(float(accuracy)):
                raise VoiceAudioError("Whisper verification returned no finite word accuracy")
            if float(accuracy) < args.minimum_word_accuracy:
                status = "needs_review"
                exit_code = 3
            staged_verification = _new_staging_file(verification_output.parent, ".json")
            shutil.copy2(verification_temp, staged_verification)

        final_audio_info = {
            **assembled_info,
            "path": str(output),
        }
        report_document = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "mode": "qwen-exact-text-segmented-voice-clone",
            "target": segment_document["target_text"],
            "segmentation": {
                **segment_document["segmentation"],
                "target_seconds": args.target_seconds,
                "min_seconds": args.min_seconds,
                "max_seconds": args.max_seconds,
                "segment_count": len(segments),
                "inter_segment_silence_ms": args.inter_segment_ms,
                "paragraph_silence_ms": args.paragraph_ms,
                "text_rewritten": False,
            },
            "profile": {
                "path": str(profile["path"]),
                "sha256": profile["sha256"],
                "profile_id": profile["document"].get("profile_id"),
                "distribution": args.distribution,
                "voice_origin": profile["voice_origin"],
            },
            "request": {
                "language": generation_args.language,
                "model_path": str(profile["model_path"]),
                "reference_audio": reference_info,
                "reference_transcript": {
                    "path": str(profile["reference_transcript"]),
                    "sha256": profile["reference_transcript_sha256"],
                    "utf8_sha256": _sha256_text(reference_text),
                },
                "reference_length_policy": reference_policy,
                "consent_record": consent,
                "base_seed": generation_args.seed,
                "device": generation_args.device,
                "sampling": {
                    "top_k": generation_args.top_k,
                    "top_p": generation_args.top_p,
                    "temperature": generation_args.temperature,
                    "repetition_penalty": generation_args.repetition_penalty,
                    "subtalker_top_k": generation_args.subtalker_top_k,
                    "subtalker_top_p": generation_args.subtalker_top_p,
                    "subtalker_temperature": generation_args.subtalker_temperature,
                    "max_new_tokens_override": generation_args.max_new_tokens,
                },
            },
            "provider_session": {
                **common_report,
                "model_instances_loaded": 1,
                "voice_prompts_created": 1,
                "completed_takes": len(segment_results),
            },
            "segments": segment_results,
            "audio_clock": {
                "sample_rate": sample_rate,
                "channels": 1,
                "sample_width_bytes": 2,
                "end_sample_semantics": "exclusive",
                "total_samples": total_samples,
                "cues": cues,
            },
            "output_audio": final_audio_info,
            "verification": {
                "enabled": args.verify,
                "minimum_word_accuracy": args.minimum_word_accuracy if args.verify else None,
                "model_path": str(whisper_path) if whisper_path else None,
                "report_path": str(verification_output) if args.verify else None,
                "result": verification,
            },
            "provenance": {
                "runner": {
                    "path": str(Path(__file__).resolve()),
                    "sha256": _sha256_file(Path(__file__).resolve()),
                },
                "direct_tts_runner": {
                    "path": str(Path(core.__file__).resolve()),
                    "sha256": _sha256_file(Path(core.__file__).resolve()),
                },
                "model": model_provenance,
                "package_versions": core._package_inventory(),
                "python": {"executable": sys.executable, "version": sys.version},
                "torch_runtime": runtime_info,
                "network_used": False,
                "voicebox_used": False,
            },
            "elapsed_seconds_before_commit": time.perf_counter() - started,
        }
        core._atomic_write_json(staged_report, report_document, force=False)

        _check_output(output, suffix=".wav", force=args.force, label="audio output")
        _check_output(report, suffix=".json", force=args.force, label="generation report")
        if args.verify:
            _check_output(
                verification_output,
                suffix=".json",
                force=args.force,
                label="verification report",
            )
        core._commit_temporary(staged_output, output, force=args.force)
        if staged_verification is not None:
            core._commit_temporary(
                staged_verification, verification_output, force=args.force
            )
            staged_verification = None
        if staged_parts is not None and parts_destination is not None:
            if parts_destination.exists():
                raise VoiceAudioError(
                    f"parts destination appeared during generation: {parts_destination}"
                )
            os.rename(staged_parts, parts_destination)
            staged_parts = None
        core._commit_temporary(staged_report, report, force=args.force)
        result = {
            "status": status,
            "output_audio": str(output),
            "generation_report": str(report),
            "verification_report": str(verification_output) if args.verify else None,
            "segments": len(segments),
            "duration_seconds": total_samples / sample_rate,
            "word_accuracy": (
                verification.get("quality", {}).get("word_accuracy")
                if verification is not None
                else None
            ),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return exit_code
    finally:
        if model is not None:
            del model
        if prompt is not None:
            del prompt
        for staged in (staged_output, staged_report, staged_verification):
            if staged is not None:
                staged.unlink(missing_ok=True)
        if staged_parts is not None:
            try:
                staged_parts.rmdir()
            except OSError:
                pass
        shutil.rmtree(temporary_root, ignore_errors=True)


def _cmd_generate_fast(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    output = Path(args.output).expanduser().resolve()
    report = (
        Path(args.report).expanduser().resolve()
        if args.report
        else output.with_suffix(".json")
    )
    verification_output = (
        Path(args.verification_report).expanduser().resolve()
        if args.verification_report
        else output.with_name(f"{output.stem}.verification.json")
    )
    _check_output(output, suffix=".wav", force=args.force, label="audio output")
    _check_output(report, suffix=".json", force=args.force, label="generation report")
    if output == report:
        raise VoiceAudioError("audio output and generation report must differ")
    if args.verify:
        _check_output(
            verification_output,
            suffix=".json",
            force=args.force,
            label="verification report",
        )
        if verification_output in {output, report}:
            raise VoiceAudioError("verification report must differ from all other outputs")

    parts_destination = output.with_name(f"{output.stem}.parts") if args.keep_parts else None
    if parts_destination is not None and parts_destination.exists():
        raise VoiceAudioError(
            f"parts directory already exists and is never replaced recursively: {parts_destination}"
        )

    text, source = read_target_text(args)
    segments = segment_text(
        text,
        target_seconds=args.target_seconds,
        min_seconds=args.min_seconds,
        max_seconds=args.max_seconds,
    )
    segment_document = _segment_document(text, source, segments)

    fasttext_path = fast_tts.ensure_fasttext_model(
        Path(args.fasttext_model),
        allow_download=False,
    )
    detected_confidence = 1.0
    detector = None
    if args.language and args.language != "auto":
        language = args.language
        language_source = "explicit"
    else:
        detector = fast_tts.LanguageDetector(fasttext_path)
        language, detected_confidence = detector.detect(text)
        language_source = "fastText lid.176.ftz on CPU"
    if language not in fast_tts.ALL_FAST_LANGUAGES:
        # Supertonic supports a language-agnostic mode. Preserve the detected
        # code in the report while passing `na` inside the provider.
        requested_provider = "supertonic"
    else:
        requested_provider = args.fast_provider
    resolved_provider = fast_tts.choose_fast_provider(language, requested_provider)
    kokoro_model_path, supertonic_model_path = _ensure_routed_fast_provider(
        args,
        language=language,
        provider=resolved_provider,
    )

    whisper_path = _resolve_whisper_snapshot(args.whisper_model_path) if args.verify else None
    # Do not create user output directories until every model/provider
    # preflight and any explicit first-use download confirmation has passed.
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    if args.verify:
        verification_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(tempfile.mkdtemp(prefix="generate-voice-audio-fast-"))
    staged_output = _new_staging_file(output.parent, ".wav")
    staged_report = _new_staging_file(report.parent, ".json")
    staged_verification: Path | None = None
    staged_parts: Path | None = None
    session = fast_tts.FastProviderSession(
        language=language,
        requested_provider=requested_provider,
        hardware=args.hardware,
        kokoro_voice=args.kokoro_voice,
        supertonic_voice=args.supertonic_voice,
        supertonic_voice_style=args.supertonic_voice_style,
        kokoro_model_path=kokoro_model_path,
        supertonic_model_path=supertonic_model_path,
        supertonic_steps=args.supertonic_steps,
        supertonic_speed=args.supertonic_speed,
    )
    segment_results: list[dict[str, Any]] = []
    verification: dict[str, Any] | None = None
    status = "completed"
    exit_code = 0
    try:
        session.load()
        part_paths: list[Path] = []
        sample_rate = fast_tts.TARGET_SAMPLE_RATE
        for segment in segments:
            part = temporary_root / f"{segment.segment_id}.wav"
            provider_result = session.generate_to_wav(segment.text, part)
            part_info = core._inspect_pcm16_wav(part)
            if int(part_info["sample_rate"]) != sample_rate:
                raise VoiceAudioError(
                    f"fast provider returned unexpected sample rate: {part_info['sample_rate']}"
                )
            part_paths.append(part)
            segment_results.append(
                {
                    "id": segment.segment_id,
                    "text": segment.text,
                    "text_utf8_sha256": _sha256_text(segment.text),
                    "source_start": segment.source_start,
                    "source_end_exclusive": segment.source_end,
                    "boundary": segment.boundary,
                    "estimated_seconds": segment.estimated_seconds,
                    "seed": None,
                    "provider_result": provider_result,
                    "audio": {
                        **part_info,
                        "path": (
                            str(parts_destination / part.name)
                            if parts_destination is not None
                            else None
                        ),
                    },
                }
            )
        inter_samples = round(args.inter_segment_ms * sample_rate / 1000)
        paragraph_samples = round(args.paragraph_ms * sample_rate / 1000)
        total_samples, cues = _write_assembled_wav(
            staged_output,
            part_paths,
            segments,
            sample_rate=sample_rate,
            inter_samples=inter_samples,
            paragraph_samples=paragraph_samples,
        )
        assembled_info = core._inspect_pcm16_wav(staged_output)
        if assembled_info["frames"] != total_samples:
            raise VoiceAudioError("assembled WAV frame count differs from the computed clock")

        if parts_destination is not None:
            staged_parts = Path(
                tempfile.mkdtemp(
                    prefix=f".{parts_destination.name}-",
                    dir=parts_destination.parent,
                )
            )
            for part in part_paths:
                shutil.copy2(part, staged_parts / part.name)

        hardware_used = session.active_device
        session.unload()
        if detector is not None:
            detector.unload()

        if args.verify and whisper_path is not None:
            verification, verification_temp = _run_verification(
                audio_path=staged_output,
                text=text,
                language=language,
                model_path=whisper_path,
                temporary_directory=temporary_root,
            )
            quality = verification.get("quality")
            accuracy = quality.get("word_accuracy") if isinstance(quality, dict) else None
            if not isinstance(accuracy, (int, float)) or not math.isfinite(float(accuracy)):
                raise VoiceAudioError("Whisper verification returned no finite word accuracy")
            if float(accuracy) < args.minimum_word_accuracy:
                status = "needs_review"
                exit_code = 3
            staged_verification = _new_staging_file(verification_output.parent, ".json")
            shutil.copy2(verification_temp, staged_verification)

        fast_runtime = fast_tts.doctor_document(
            model_path=fasttext_path,
            allow_download=False,
            requested_provider=resolved_provider,
            hardware=args.hardware,
            kokoro_model_path=kokoro_model_path,
            supertonic_model_path=supertonic_model_path,
        )
        report_document = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "mode": "fast-exact-text-preset-voice",
            "target": segment_document["target_text"],
            "segmentation": {
                **segment_document["segmentation"],
                "target_seconds": args.target_seconds,
                "min_seconds": args.min_seconds,
                "max_seconds": args.max_seconds,
                "segment_count": len(segments),
                "inter_segment_silence_ms": args.inter_segment_ms,
                "paragraph_silence_ms": args.paragraph_ms,
                "text_rewritten": False,
            },
            "request": {
                "quality": "fast",
                "language": language,
                "language_source": language_source,
                "language_confidence": detected_confidence,
                "fast_provider_requested": args.fast_provider,
                "fast_provider_selected": session.provider_id,
                "hardware_requested": args.hardware,
                "hardware_used": hardware_used,
                "kokoro_voice": args.kokoro_voice,
                "supertonic_voice": args.supertonic_voice,
                "supertonic_voice_style": args.supertonic_voice_style,
                "supertonic_steps": args.supertonic_steps,
                "supertonic_speed": args.supertonic_speed,
            },
            "provider_session": {
                "provider": session.provider_id,
                "managed_model_path": (
                    kokoro_model_path
                    if session.provider_id == "kokoro"
                    else supertonic_model_path
                ),
                "model_instances_loaded": 1,
                "completed_takes": len(segment_results),
                "language_detection": fast_runtime["language_detection"],
                "hardware": fast_runtime["hardware"],
            },
            "segments": segment_results,
            "audio_clock": {
                "sample_rate": sample_rate,
                "channels": 1,
                "sample_width_bytes": 2,
                "end_sample_semantics": "exclusive",
                "total_samples": total_samples,
                "cues": cues,
            },
            "output_audio": {**assembled_info, "path": str(output)},
            "verification": {
                "enabled": args.verify,
                "minimum_word_accuracy": args.minimum_word_accuracy if args.verify else None,
                "model_path": str(whisper_path) if whisper_path else None,
                "report_path": str(verification_output) if args.verify else None,
                "result": verification,
            },
            "provenance": {
                "runner": {
                    "path": str(Path(__file__).resolve()),
                    "sha256": _sha256_file(Path(__file__).resolve()),
                },
                "fast_tts_runner": {
                    "path": str(Path(fast_tts.__file__).resolve()),
                    "sha256": _sha256_file(Path(fast_tts.__file__).resolve()),
                },
                "packages": fast_runtime["packages"],
                "python": {"executable": sys.executable, "version": sys.version},
                "weights_bundled_with_skill": False,
                "network_policy": (
                    "providers load managed local snapshots only; any missing "
                    "asset requires a disclosed ModelManager plan and explicit "
                    "confirmation"
                ),
            },
            "elapsed_seconds_before_commit": time.perf_counter() - started,
        }
        core._atomic_write_json(staged_report, report_document, force=False)

        _check_output(output, suffix=".wav", force=args.force, label="audio output")
        _check_output(report, suffix=".json", force=args.force, label="generation report")
        if args.verify:
            _check_output(
                verification_output,
                suffix=".json",
                force=args.force,
                label="verification report",
            )
        core._commit_temporary(staged_output, output, force=args.force)
        if staged_verification is not None:
            core._commit_temporary(
                staged_verification,
                verification_output,
                force=args.force,
            )
            staged_verification = None
        if staged_parts is not None and parts_destination is not None:
            if parts_destination.exists():
                raise VoiceAudioError(
                    f"parts destination appeared during generation: {parts_destination}"
                )
            os.rename(staged_parts, parts_destination)
            staged_parts = None
        core._commit_temporary(staged_report, report, force=args.force)
        print(
            json.dumps(
                {
                    "status": status,
                    "quality": "fast",
                    "provider": session.provider_id,
                    "language": language,
                    "language_confidence": detected_confidence,
                    "hardware": hardware_used,
                    "output_audio": str(output),
                    "generation_report": str(report),
                    "verification_report": (
                        str(verification_output) if args.verify else None
                    ),
                    "segments": len(segments),
                    "duration_seconds": total_samples / sample_rate,
                    "word_accuracy": (
                        verification.get("quality", {}).get("word_accuracy")
                        if verification is not None
                        else None
                    ),
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
        return exit_code
    finally:
        session.unload()
        if detector is not None:
            detector.unload()
        for staged in (staged_output, staged_report, staged_verification):
            if staged is not None:
                staged.unlink(missing_ok=True)
        if staged_parts is not None:
            try:
                staged_parts.rmdir()
            except OSError:
                pass
        shutil.rmtree(temporary_root, ignore_errors=True)


def cmd_generate(args: argparse.Namespace) -> int:
    return _cmd_generate_fast(args) if args.quality == "fast" else _cmd_generate_good(args)


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be finite")
    return parsed


def _add_text_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Exact text to speak.")
    group.add_argument("--text-file", help="UTF-8 file containing the exact text to speak.")


def _add_segmentation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target-seconds", type=_finite_float, default=DEFAULT_TARGET_SECONDS)
    parser.add_argument("--min-seconds", type=_finite_float, default=DEFAULT_MIN_SECONDS)
    parser.add_argument("--max-seconds", type=_finite_float, default=DEFAULT_MAX_SECONDS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate one finished WAV from exact text using either high-quality "
            "Qwen voice cloning or fast language-routed preset voices, and "
            "configure Qwen from an authorized or designed reference."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    design_voice = subparsers.add_parser(
        "design-voice",
        help=(
            "Generate up to three Qwen VoiceDesign reference candidates for "
            "listening review."
        ),
    )
    qwen_voice_setup.add_design_parser(design_voice)

    create_qwen_profile = subparsers.add_parser(
        "create-qwen-profile",
        help=(
            "Create a hash-bound Qwen Base clone profile from an authorized or "
            "designed reference."
        ),
    )
    qwen_voice_setup.add_profile_parser(create_qwen_profile)

    doctor = subparsers.add_parser("doctor", help="Validate runtime, profile, model, consent, and Whisper.")
    doctor.add_argument("--quality", choices=("good", "fast"), default="good")
    doctor.add_argument("--profile")
    doctor.add_argument("--distribution", choices=("private", "public", "commercial"), default="private")
    doctor.add_argument("--whisper-model-path")
    doctor.add_argument("--no-require-whisper", action="store_true")
    doctor.add_argument("--allow-long-reference-experiment", action="store_true")
    doctor.add_argument(
        "--device",
        default="cuda:0",
        help="CUDA BF16 device used by Good Generation; default: cuda:0.",
    )
    doctor.add_argument(
        "--fast-provider",
        choices=("auto", "kokoro", "supertonic"),
        default="auto",
    )
    doctor.add_argument("--hardware", choices=("auto", "cuda", "cpu"), default="auto")
    doctor.add_argument(
        "--fasttext-model",
        default=str(fast_tts.DEFAULT_FASTTEXT_MODEL),
    )
    doctor.add_argument("--kokoro-model-path")
    doctor.add_argument("--supertonic-model-path")
    doctor.add_argument(
        "--download-missing",
        action="store_true",
        help=(
            "Deprecated. Use `run.py models plan` followed by `models ensure "
            "--confirm-download` so downloads are disclosed before they start."
        ),
    )
    doctor.set_defaults(func=cmd_doctor)

    plan = subparsers.add_parser("plan", help="Preview deterministic text segmentation without loading a model.")
    _add_text_arguments(plan)
    _add_segmentation_arguments(plan)
    plan.add_argument("--output", help="Optional JSON plan output.")
    plan.add_argument("--force", action="store_true")
    plan.set_defaults(func=cmd_plan)

    generate = subparsers.add_parser("generate", help="Generate, assemble, and verify one finished WAV.")
    _add_text_arguments(generate)
    _add_segmentation_arguments(generate)
    generate.add_argument(
        "--quality",
        choices=("good", "fast"),
        default="good",
        help="good = Qwen 1.7B voice clone; fast = fastText-routed Kokoro/Supertonic.",
    )
    generate.add_argument("--profile")
    generate.add_argument("--output", required=True)
    generate.add_argument("--report")
    generate.add_argument("--verification-report")
    generate.add_argument("--distribution", choices=("private", "public", "commercial"), default="private")
    generate.add_argument(
        "--language",
        choices=("auto", *sorted(set(LANGUAGES) | set(fast_tts.ALL_FAST_LANGUAGES))),
        default="auto",
    )
    generate.add_argument("--device", default="cuda:0")
    generate.add_argument(
        "--fast-provider",
        choices=("auto", "kokoro", "supertonic"),
        default="auto",
    )
    generate.add_argument(
        "--hardware",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Fast mode only. auto/cuda prefer GPU and fall back to CPU.",
    )
    generate.add_argument(
        "--fasttext-model",
        default=str(fast_tts.DEFAULT_FASTTEXT_MODEL),
    )
    generate.add_argument(
        "--download-missing",
        action="store_true",
        help=(
            "Deprecated. Provider downloads are managed by the `models` command."
        ),
    )
    generate.add_argument(
        "--confirm-model-download",
        action="store_true",
        help=(
            "After reviewing the emitted Fast provider plan, allow the routed "
            "Kokoro or Supertonic packages and snapshot to be installed."
        ),
    )
    generate.add_argument(
        "--kokoro-model-path",
        help="Optional explicit managed Kokoro snapshot; defaults to runtime.json.",
    )
    generate.add_argument(
        "--supertonic-model-path",
        help="Optional explicit managed Supertonic snapshot; defaults to runtime.json.",
    )
    generate.add_argument("--kokoro-voice", default="auto")
    generate.add_argument("--supertonic-voice", default="M1")
    generate.add_argument("--supertonic-voice-style")
    generate.add_argument("--supertonic-steps", type=int, default=8)
    generate.add_argument("--supertonic-speed", type=_finite_float, default=1.05)
    generate.add_argument("--seed", type=int)
    generate.add_argument("--temperature", type=_finite_float)
    generate.add_argument("--top-k", type=int)
    generate.add_argument("--top-p", type=_finite_float)
    generate.add_argument("--repetition-penalty", type=_finite_float)
    generate.add_argument("--subtalker-top-k", type=int)
    generate.add_argument("--subtalker-top-p", type=_finite_float)
    generate.add_argument("--subtalker-temperature", type=_finite_float)
    generate.add_argument("--max-new-tokens", type=int)
    generate.add_argument("--x-vector-only", action=argparse.BooleanOptionalAction, default=None)
    generate.add_argument(
        "--allow-long-reference-experiment",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    generate.add_argument("--inter-segment-ms", type=int, default=DEFAULT_INTER_SEGMENT_MS)
    generate.add_argument("--paragraph-ms", type=int, default=DEFAULT_PARAGRAPH_MS)
    generate.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    generate.add_argument("--whisper-model-path")
    generate.add_argument("--minimum-word-accuracy", type=_finite_float, default=0.98)
    generate.add_argument("--keep-parts", action="store_true")
    generate.add_argument("--force", action="store_true")
    generate.set_defaults(func=cmd_generate)
    return parser


def _validate_cli(args: argparse.Namespace) -> None:
    if getattr(args, "download_missing", False):
        raise VoiceAudioError(
            "--download-missing no longer performs an undisclosed provider "
            "download. Run `python <skill-root>/scripts/run.py models plan ...`, "
            "show the plan to the user, then use `models ensure ... "
            "--confirm-download`."
        )
    if args.command != "generate":
        return
    if args.inter_segment_ms < 0 or args.inter_segment_ms > 2000:
        raise VoiceAudioError("--inter-segment-ms must be between 0 and 2000")
    if args.paragraph_ms < 0 or args.paragraph_ms > 5000:
        raise VoiceAudioError("--paragraph-ms must be between 0 and 5000")
    if not 0.0 <= args.minimum_word_accuracy <= 1.0:
        raise VoiceAudioError("--minimum-word-accuracy must be between 0 and 1")
    if not 5 <= args.supertonic_steps <= 12:
        raise VoiceAudioError("--supertonic-steps must be between 5 and 12")
    if not 0.7 <= args.supertonic_speed <= 2.0:
        raise VoiceAudioError("--supertonic-speed must be between 0.7 and 2.0")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _validate_cli(args)
        return int(args.func(args))
    except (VoiceAudioError, core.DirectTTSError, fast_tts.FastTTSError) as exc:
        print(f"generate_voice_audio: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("generate_voice_audio: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
