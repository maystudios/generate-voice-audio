"""Create safe Qwen voice references and local clone profiles.

VoiceDesign is used only during setup. The selected synthetic candidate then
becomes a hash-bound reference for the stable 1.7B Base clone path.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import direct_tts as core
import model_manager


VOICE_DESIGN_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
BASE_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
RUNTIME_CONFIG = Path.home() / ".cache" / "generate-voice-audio" / "runtime.json"
DEFAULT_GERMAN_VOICE_DESCRIPTION = (
    "A calm, composed middle-aged male German narrator with a warm, deep and "
    "resonant baritone, medium-low pitch, a steady medium speaking pace, clear "
    "and precise articulation, restrained natural emotion, and a confident, "
    "trustworthy delivery, suited for technical explanations, audiobook "
    "reading, and documentary narration."
)
DEFAULT_PREVIEW_TEXT = {
    "de": (
        "Technik wird verständlich, wenn Begriffe klar erklärt und Gedanken "
        "ruhig miteinander verbunden werden. Eine gute Erzählstimme gibt jedem "
        "Satz genug Raum, betont wichtige Zusammenhänge und bleibt auch bei "
        "längeren Passagen natürlich, präzise und angenehm zurückhaltend."
    ),
    "en": (
        "Technology becomes easier to understand when terms are explained "
        "clearly and ideas are connected at a steady pace. A good narrator "
        "gives each sentence room, emphasizes the important relationships, "
        "and remains natural and precise through longer passages."
    ),
}


def _read_text(
    direct_value: str | None,
    file_value: str | None,
    *,
    label: str,
    default: str | None = None,
) -> tuple[str, dict[str, Any]]:
    if file_value:
        path = Path(file_value).expanduser().resolve()
        if not path.is_file():
            raise core.DirectTTSError(f"{label} file does not exist: {path}")
        try:
            value = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            raise core.DirectTTSError(
                f"cannot read UTF-8 {label} file {path}: {exc}"
            ) from exc
        source = {
            "kind": "file",
            "path": str(path),
            "file_sha256": core._sha256_file(path),
        }
    else:
        value = direct_value if direct_value is not None else default or ""
        source = {"kind": "argument" if direct_value is not None else "default"}
    value = value.strip()
    if not value:
        raise core.DirectTTSError(f"{label} must not be empty")
    source.update(
        {
            "utf8_sha256": core._sha256_text(value),
            "characters": len(value),
        }
    )
    return value, source


def _candidate_paths(output: Path, count: int) -> list[Path]:
    if output.suffix.casefold() != ".wav":
        raise core.DirectTTSError("--output must end in .wav")
    if count == 1:
        return [output]
    width = max(2, len(str(count)))
    return [
        output.with_name(f"{output.stem}-{index:0{width}d}.wav")
        for index in range(1, count + 1)
    ]


def _atomic_write_text(path: Path, value: str, *, force: bool) -> None:
    core._safe_destination(path, force=force, label="reference transcript")
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        prefix=f".{path.stem}-",
        suffix=".txt",
        dir=path.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(value)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        core._commit_temporary(temporary, path, force=force)
    finally:
        temporary.unlink(missing_ok=True)


def _load_voice_design_model(
    args: argparse.Namespace,
    *,
    model_path: Path,
    model_config: dict[str, Any],
    torch: Any,
) -> tuple[Any, float, dict[str, Any]]:
    installed = core._package_version("qwen-tts")
    if installed != core.QWEN_PACKAGE_VERSION:
        raise core.DirectTTSError(
            f"Qwen voice setup requires qwen-tts=={core.QWEN_PACKAGE_VERSION}; "
            f"found {installed!r}"
        )
    try:
        from qwen_tts import Qwen3TTSModel  # type: ignore
    except ImportError as exc:
        raise core.DirectTTSError("cannot import the official qwen_tts package") from exc

    frames_per_second = core._qwen_frames_per_second(model_config)
    started = time.perf_counter()
    with core._offline_environment():
        model = Qwen3TTSModel.from_pretrained(
            str(model_path),
            device_map=args.device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
    return model, frames_per_second, {
        "seconds": time.perf_counter() - started,
        "dtype": "torch.bfloat16",
        "attention_implementation": "sdpa",
        "device_map": args.device,
        "local_files_only": True,
    }


def _generate_voice_design_candidate(
    args: argparse.Namespace,
    *,
    model: Any,
    preview_text: str,
    description: str,
    seed: int,
    frames_per_second: float,
    torch: Any,
    np: Any,
) -> tuple[Any, int, dict[str, Any]]:
    core._validate_seed(seed)
    core._seed_everything(torch, np, seed)
    sampling, budget = core._qwen_sampling(
        args,
        preview_text,
        frames_per_second,
    )
    generation_started = time.perf_counter()
    with core._offline_environment():
        wavs, sample_rate = model.generate_voice_design(
            text=preview_text,
            instruct=description,
            language=core.LANGUAGE_NAMES[args.language],
            non_streaming_mode=True,
            **sampling,
        )
    generation_seconds = time.perf_counter() - generation_started
    if not isinstance(wavs, list) or len(wavs) != 1:
        raise core.DirectTTSError(
            "Qwen VoiceDesign did not return exactly one waveform"
        )
    waveform = np.asarray(wavs[0], dtype=np.float32).squeeze()
    duration = (
        waveform.size / int(sample_rate)
        if int(sample_rate) > 0
        else math.inf
    )
    budget_seconds = budget["selected_max_new_tokens"] / frames_per_second
    utilization = duration / budget_seconds
    if utilization >= 0.97:
        raise core.DirectTTSError(
            "Qwen VoiceDesign output reached at least 97% of its token budget; "
            "shorten the preview text or review --max-new-tokens"
        )
    return waveform, int(sample_rate), {
        "seed": seed,
        "generation_seconds": generation_seconds,
        "sampling": sampling,
        "token_budget": budget,
        "observed_budget_utilization": utilization,
    }


def cmd_design_voice(args: argparse.Namespace) -> int:
    if not 1 <= args.candidates <= 3:
        raise core.DirectTTSError("--candidates must be between 1 and 3")
    if not args.confirm_no_identifiable_imitation:
        raise core.DirectTTSError(
            "voice design requires --confirm-no-identifiable-imitation before "
            "any candidate is generated"
        )
    if args.language not in core.LANGUAGE_NAMES:
        raise core.DirectTTSError(
            "voice design language must be one of: "
            + ", ".join(sorted(core.LANGUAGE_NAMES))
        )
    if args.voice_description or args.voice_description_file:
        description_default = None
    elif args.use_default_description and args.language == "de":
        description_default = DEFAULT_GERMAN_VOICE_DESCRIPTION
    elif args.use_default_description:
        raise core.DirectTTSError(
            "the bundled default description is German; supply --voice-description "
            "for another language"
        )
    else:
        raise core.DirectTTSError(
            "supply --voice-description, --voice-description-file, or "
            "--use-default-description"
        )
    description, description_source = _read_text(
        args.voice_description,
        args.voice_description_file,
        label="voice description",
        default=description_default,
    )
    if len(description) > 2000:
        raise core.DirectTTSError("voice description exceeds 2000 characters")
    preview_default = DEFAULT_PREVIEW_TEXT.get(args.language)
    if not (args.preview_text or args.preview_text_file or preview_default):
        raise core.DirectTTSError(
            "supply --preview-text or --preview-text-file for this language"
        )
    preview_text, preview_source = _read_text(
        args.preview_text,
        args.preview_text_file,
        label="preview text",
        default=preview_default,
    )

    output = Path(args.output).expanduser().resolve()
    report = (
        Path(args.report).expanduser().resolve()
        if args.report
        else output.with_name(f"{output.stem}.design.json")
    )
    transcript = output.with_name(f"{output.stem}.reference.txt")
    candidates = _candidate_paths(output, args.candidates)
    if report.suffix.casefold() != ".json":
        raise core.DirectTTSError("--report must end in .json")
    if report in candidates:
        raise core.DirectTTSError("voice-design report must differ from audio outputs")
    input_paths = {
        Path(source["path"]).resolve()
        for source in (description_source, preview_source)
        if isinstance(source.get("path"), str)
    }
    for path in [*candidates, transcript, report]:
        if path in input_paths:
            raise core.DirectTTSError(
                f"voice-design output must not overwrite an input file: {path}"
            )
        core._safe_destination(
            path,
            force=args.force,
            label="voice-design output",
        )

    configured_model = args.voice_design_model_path
    if not configured_model:
        managed = model_manager.managed_model_path("qwen-voice-design")
        configured_model = str(managed) if managed is not None else None
    if not configured_model:
        raise core.DirectTTSError(
            "Qwen VoiceDesign is not installed. Run `python <skill-root>/scripts/"
            "run.py models plan --features voice-design`, review the source, "
            "revision, target, and size, then use `models ensure --features "
            "voice-design --confirm-download`."
        )
    model_path = Path(configured_model).expanduser().resolve()
    if not model_path.is_dir():
        raise core.DirectTTSError(
            f"VoiceDesign model path is not a directory: {model_path}"
        )
    for path in [*candidates, transcript, report]:
        if core._is_within(path, model_path):
            raise core.DirectTTSError(
                "voice-design outputs must not be written inside the model snapshot"
            )
    model_config = core._validate_model_config(
        model_path,
        "qwen",
        qwen_model_type="voice_design",
    )
    model_provenance = core._directory_provenance(model_path)
    core._validate_seed(args.seed)
    core._validate_qwen_arguments(args)

    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
    except ImportError as exc:
        raise core.DirectTTSError(
            "Qwen voice design requires numpy and torch"
        ) from exc

    core._validate_device(torch, args.device)
    runtime_info = core._torch_runtime(torch, args.device)
    model = None
    temporary_paths: list[Path] = []
    candidate_documents: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        model, frames_per_second, model_load = _load_voice_design_model(
            args,
            model_path=model_path,
            model_config=model_config,
            torch=torch,
        )
        for index, destination in enumerate(candidates):
            seed = args.seed + index
            waveform, sample_rate, generation = _generate_voice_design_candidate(
                args,
                model=model,
                preview_text=preview_text,
                description=description,
                seed=seed,
                frames_per_second=frames_per_second,
                torch=torch,
                np=np,
            )
            pcm, canonical = core._canonicalize_output(waveform, int(sample_rate))
            handle = tempfile.NamedTemporaryFile(
                prefix=f".{destination.stem}-",
                suffix=".wav",
                dir=destination.parent,
                delete=False,
            )
            temporary = Path(handle.name)
            handle.close()
            temporary.unlink(missing_ok=True)
            core._write_pcm16_wav(
                temporary,
                pcm,
                int(sample_rate),
                force=False,
            )
            temporary_paths.append(temporary)
            audio_info = core._inspect_pcm16_wav(temporary)
            audio_info["path"] = str(destination)
            candidate_documents.append(
                {
                    "index": index + 1,
                    "output": audio_info,
                    **generation,
                    "canonicalization": canonical,
                }
            )

        del model
        model = None
        gc.collect()
        torch.cuda.empty_cache()
        for temporary, destination in zip(temporary_paths, candidates):
            core._commit_temporary(temporary, destination, force=args.force)
        temporary_paths.clear()
        _atomic_write_text(transcript, preview_text, force=args.force)

        document = {
            "schema_version": "1.0",
            "status": "candidates_ready_for_listening_review",
            "mode": "qwen_voice_design_reference_candidates",
            "model_id": VOICE_DESIGN_MODEL_ID,
            "model_identity": {
                "expected_model_id": VOICE_DESIGN_MODEL_ID,
                "verified_config_fields": {
                    "model_type": "qwen3_tts",
                    "tts_model_type": "voice_design",
                    "tts_model_size": "1.7B",
                },
                "note": (
                    "The local snapshot passed family, type, and size validation. "
                    "Its exact repository identity is represented by model provenance."
                ),
            },
            "model": model_provenance,
            "model_load": model_load,
            "language": args.language,
            "voice_description": {
                "text": description,
                "source": description_source,
                "identifiable_person_imitation_requested": False,
                "user_confirmed_no_identifiable_imitation": True,
            },
            "preview_text": {
                "text": preview_text,
                "source": preview_source,
                "transcript_file": {
                    "path": str(transcript),
                    "sha256": core._sha256_file(transcript),
                },
            },
            "candidates": candidate_documents,
            "next_step": (
                "Listen to every candidate. Pass the selected WAV and this report "
                "to create-qwen-profile with --source-kind qwen_voice_design."
            ),
            "provenance": {
                "runner": str(Path(__file__).resolve()),
                "qwen_package": core._package_version("qwen-tts"),
                "python": {
                    "executable": os.sys.executable,
                    "version": os.sys.version,
                },
                "torch_runtime": runtime_info,
                "network_used": False,
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        core._atomic_write_json(report, document, force=args.force)
        print(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    finally:
        if model is not None:
            del model
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)


def _load_design_origin(
    report_path: Path,
    reference_sha256: str,
    *,
    reference_text: str,
    reference_text_path: Path,
) -> dict[str, Any]:
    if not report_path.is_file():
        raise core.DirectTTSError(
            f"VoiceDesign report does not exist: {report_path}"
        )
    document = core._json_document(report_path, label="VoiceDesign report")
    if document.get("mode") != "qwen_voice_design_reference_candidates":
        raise core.DirectTTSError("selected report is not a VoiceDesign candidate report")
    if document.get("model_id") != VOICE_DESIGN_MODEL_ID:
        raise core.DirectTTSError(
            f"VoiceDesign report must identify {VOICE_DESIGN_MODEL_ID}"
        )
    candidates = document.get("candidates")
    if not isinstance(candidates, list):
        raise core.DirectTTSError("VoiceDesign report contains no candidate list")
    selected = None
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        output = candidate.get("output")
        if (
            isinstance(output, dict)
            and str(output.get("sha256", "")).casefold()
            == reference_sha256.casefold()
        ):
            selected = candidate
            break
    if selected is None:
        raise core.DirectTTSError(
            "selected reference WAV hash is not present in the VoiceDesign report"
        )
    voice_description = document.get("voice_description")
    if not isinstance(voice_description, dict):
        raise core.DirectTTSError("VoiceDesign report contains no voice description")
    text = voice_description.get("text")
    if not isinstance(text, str) or not text.strip():
        raise core.DirectTTSError("VoiceDesign report contains an empty description")
    if voice_description.get("identifiable_person_imitation_requested") is not False:
        raise core.DirectTTSError(
            "VoiceDesign report must explicitly record no identifiable-person imitation"
        )
    if voice_description.get("user_confirmed_no_identifiable_imitation") is not True:
        raise core.DirectTTSError(
            "VoiceDesign report lacks the required non-imitation confirmation"
        )
    preview = document.get("preview_text")
    if not isinstance(preview, dict):
        raise core.DirectTTSError("VoiceDesign report contains no preview text")
    reported_preview = preview.get("text")
    if not isinstance(reported_preview, str) or not reported_preview.strip():
        raise core.DirectTTSError("VoiceDesign report contains an empty preview text")
    if reported_preview.strip() != reference_text:
        raise core.DirectTTSError(
            "reference transcript text does not match the VoiceDesign preview text"
        )
    transcript_file = preview.get("transcript_file")
    if not isinstance(transcript_file, dict):
        raise core.DirectTTSError(
            "VoiceDesign report contains no generated transcript-file binding"
        )
    expected_transcript_sha256 = transcript_file.get("sha256")
    if (
        not isinstance(expected_transcript_sha256, str)
        or core._sha256_file(reference_text_path).casefold()
        != expected_transcript_sha256.casefold()
    ):
        raise core.DirectTTSError(
            "reference transcript file hash does not match the VoiceDesign report"
        )
    model = document.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("path"), str):
        raise core.DirectTTSError(
            "VoiceDesign report contains no local model-snapshot path"
        )
    voice_design_model_path = Path(model["path"]).expanduser().resolve()
    return {
        "kind": "qwen_voice_design",
        "voice_design_model_id": document.get("model_id"),
        "voice_design_model_path": str(voice_design_model_path),
        "design_report": {
            "path": str(report_path),
            "sha256": core._sha256_file(report_path),
        },
        "selected_candidate_index": selected.get("index"),
        "selected_candidate_seed": selected.get("seed"),
        "voice_description": text,
        "voice_description_utf8_sha256": core._sha256_text(text),
        "identifiable_person_imitation_requested": False,
    }


def _runtime_config_for_update() -> dict[str, Any]:
    if not RUNTIME_CONFIG.is_file():
        raise core.DirectTTSError(
            f"runtime configuration does not exist: {RUNTIME_CONFIG}"
        )
    return core._json_document(RUNTIME_CONFIG, label="runtime configuration")


def _set_default_profile(
    profile_path: Path,
    runtime_config: dict[str, Any],
) -> None:
    document = dict(runtime_config)
    document["default_profile"] = str(profile_path)
    core._atomic_write_json(RUNTIME_CONFIG, document, force=True)


def cmd_create_qwen_profile(args: argparse.Namespace) -> int:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,79}", args.profile_id):
        raise core.DirectTTSError(
            "--profile-id must contain 2-80 letters, digits, dots, underscores, or hyphens"
        )
    reference_audio = Path(args.reference_audio).expanduser().resolve()
    _, reference_rate, reference_info = core._inspect_reference_audio(reference_audio)
    reference_policy = core._qwen_reference_length_policy(
        reference_info["duration_seconds"],
        args.allow_long_reference_experiment,
    )
    reference_text, reference_text_source = _read_text(
        None,
        args.reference_text_file,
        label="reference transcript",
    )
    reference_text_path = reference_text_source.get("path")
    if not isinstance(reference_text_path, str):
        raise core.DirectTTSError(
            "create-qwen-profile requires --reference-text-file so the exact "
            "transcript remains available to the installed profile"
        )

    configured_base = args.base_model_path
    if not configured_base:
        managed = model_manager.managed_model_path("qwen-base")
        configured_base = str(managed) if managed is not None else None
    if not configured_base:
        raise core.DirectTTSError(
            "Qwen Base is not installed. Run `python <skill-root>/scripts/run.py "
            "models plan --features reference-cloning`, review the source, "
            "revision, target, and size, then use `models ensure --features "
            "reference-cloning --confirm-download`."
        )
    base_model_path = Path(configured_base).expanduser().resolve()
    if not base_model_path.is_dir():
        raise core.DirectTTSError(
            f"Base model path is not a directory: {base_model_path}"
        )
    core._validate_model_config(base_model_path, "qwen", qwen_model_type="base")
    profile_output = Path(args.profile_output).expanduser().resolve()
    consent_output = Path(args.consent_output).expanduser().resolve()
    design_report_path = (
        Path(args.design_report).expanduser().resolve()
        if args.design_report
        else None
    )
    if args.source_kind == "authorized_recording":
        if not args.confirm_rights:
            raise core.DirectTTSError(
                "authorized recording setup requires --confirm-rights"
            )
        if not isinstance(args.authorization, str) or not args.authorization.strip():
            raise core.DirectTTSError(
                "authorized recording setup requires a concrete --authorization statement"
            )
        voice_origin = {
            "kind": "authorized_recording",
            "authorization_statement": args.authorization.strip(),
            "identifiable_person_imitation_requested": False,
        }
        authorization = args.authorization.strip()
        voice_design_model_path = None
    else:
        if not args.confirm_no_identifiable_imitation:
            raise core.DirectTTSError(
                "designed voice setup requires --confirm-no-identifiable-imitation"
            )
        if design_report_path is None:
            raise core.DirectTTSError(
                "designed voice setup requires --design-report"
            )
        voice_origin = _load_design_origin(
            design_report_path,
            reference_info["sha256"],
            reference_text=reference_text,
            reference_text_path=Path(reference_text_path),
        )
        voice_design_model_path = Path(
            voice_origin["voice_design_model_path"]
        ).resolve()
        authorization = (
            "Synthetic voice designed locally with Qwen VoiceDesign. The user "
            "confirmed that no identifiable person is being imitated."
        )
    if profile_output == consent_output:
        raise core.DirectTTSError("profile and consent outputs must differ")
    protected_inputs = {
        reference_audio,
        Path(reference_text_path),
        RUNTIME_CONFIG.resolve(),
    }
    if design_report_path is not None:
        protected_inputs.add(design_report_path)
    for path, label in (
        (profile_output, "profile output"),
        (consent_output, "consent output"),
    ):
        if path.suffix.casefold() != ".json":
            raise core.DirectTTSError(f"{label} must end in .json")
        if path in protected_inputs:
            raise core.DirectTTSError(f"{label} must not overwrite a protected input")
        if core._is_within(path, base_model_path):
            raise core.DirectTTSError(f"{label} must not be inside the model snapshot")
        if (
            voice_design_model_path is not None
            and core._is_within(path, voice_design_model_path)
        ):
            raise core.DirectTTSError(
                f"{label} must not be inside the VoiceDesign model snapshot"
            )
        core._safe_destination(path, force=args.force, label=label)

    public_allowed = bool(args.allow_public or args.allow_commercial)
    commercial_allowed = bool(args.allow_commercial)
    core._validate_seed(args.seed)
    runtime_config = _runtime_config_for_update() if args.set_default else None
    scope = ["Private local TTS generation"]
    if public_allowed:
        scope.append("Public distribution")
    if commercial_allowed:
        scope.append("Commercial use")
    consent = {
        "schema_version": "1.0",
        "record_id": f"{args.profile_id}-authorization",
        "authorization": authorization,
        "direct_inference_authorized": True,
        "authorized_scope": scope,
        "identifiable_person_imitation_requested": False,
        "reference_audio_sha256": reference_info["sha256"],
        "public_distribution": public_allowed,
        "commercial_use": commercial_allowed,
        "review_required_before_scope_change": True,
        "voice_origin": voice_origin,
    }
    profile = {
        "schema_version": "1.1",
        "profile_id": args.profile_id,
        "label": args.label or args.profile_id,
        "provider": "qwen",
        "model_id": BASE_MODEL_ID,
        "model_identity": {
            "expected_model_id": BASE_MODEL_ID,
            "verified_config_fields": {
                "model_type": "qwen3_tts",
                "tts_model_type": "base",
                "tts_model_size": "1.7B",
            },
            "note": (
                "The local snapshot passed family, type, and size validation. "
                "Its exact repository identity is recorded through local path "
                "and generation-time provenance."
            ),
        },
        "model_path": str(base_model_path),
        "language": args.language,
        "reference_audio": {
            "path": str(reference_audio),
            "sha256": reference_info["sha256"],
        },
        "reference_transcript": {
            "path": reference_text_path,
            "sha256": core._sha256_file(Path(reference_text_path)),
        },
        "consent_record": {
            "path": str(consent_output),
        },
        "voice_origin": voice_origin,
        "generation_defaults": {
            "seed": args.seed,
            "temperature": 0.9,
            "top_k": 50,
            "top_p": 1.0,
            "repetition_penalty": 1.05,
            "x_vector_only": False,
            "allow_long_reference_experiment": bool(
                args.allow_long_reference_experiment
            ),
        },
        "distribution": {
            "private_use": True,
            "public_distribution": public_allowed,
            "commercial_use": commercial_allowed,
            "rights_note": authorization,
        },
    }
    core._atomic_write_json(consent_output, consent, force=args.force)
    core._atomic_write_json(profile_output, profile, force=args.force)
    if runtime_config is not None:
        _set_default_profile(profile_output, runtime_config)
    result = {
        "status": "profile_created",
        "profile": str(profile_output),
        "consent_record": str(consent_output),
        "source_kind": args.source_kind,
        "reference_audio": {
            **reference_info,
            "sample_rate": reference_rate,
        },
        "reference_length_policy": reference_policy,
        "reference_transcript_utf8_sha256": core._sha256_text(reference_text),
        "default_profile_updated": bool(args.set_default),
        "next": (
            f'python "<skill-root>/scripts/run.py" doctor --quality good '
            f'--profile "{profile_output}"'
        ),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


def add_design_parser(parser: argparse.ArgumentParser) -> None:
    description_group = parser.add_mutually_exclusive_group(required=True)
    description_group.add_argument("--voice-description")
    description_group.add_argument("--voice-description-file")
    description_group.add_argument("--use-default-description", action="store_true")
    parser.add_argument(
        "--confirm-no-identifiable-imitation",
        action="store_true",
        required=True,
        help=(
            "Confirm before generation that the requested voice is original and "
            "does not imitate an identifiable person."
        ),
    )
    preview_group = parser.add_mutually_exclusive_group()
    preview_group.add_argument("--preview-text")
    preview_group.add_argument("--preview-text-file")
    parser.add_argument("--language", choices=sorted(core.LANGUAGE_NAMES), default="de")
    parser.add_argument(
        "--voice-design-model-path",
        help="Optional explicit snapshot; defaults to the managed VoiceDesign model.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--report")
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=421337)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--subtalker-top-k", type=int, default=50)
    parser.add_argument("--subtalker-top-p", type=float, default=1.0)
    parser.add_argument("--subtalker-temperature", type=float, default=0.9)
    parser.add_argument("--force", action="store_true")
    parser.set_defaults(func=cmd_design_voice)


def add_profile_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source-kind",
        choices=("authorized_recording", "qwen_voice_design"),
        required=True,
    )
    parser.add_argument("--reference-audio", required=True)
    parser.add_argument(
        "--reference-text-file",
        required=True,
        help="UTF-8 file with the exact reference transcript.",
    )
    parser.add_argument(
        "--base-model-path",
        help="Optional explicit snapshot; defaults to the managed Qwen Base model.",
    )
    parser.add_argument("--profile-output", required=True)
    parser.add_argument("--consent-output", required=True)
    parser.add_argument("--profile-id", required=True)
    parser.add_argument("--label")
    parser.add_argument("--language", choices=sorted(core.LANGUAGE_NAMES), default="de")
    parser.add_argument("--design-report")
    parser.add_argument("--authorization")
    parser.add_argument("--confirm-rights", action="store_true")
    parser.add_argument(
        "--confirm-no-identifiable-imitation",
        action="store_true",
    )
    parser.add_argument("--allow-public", action="store_true")
    parser.add_argument("--allow-commercial", action="store_true")
    parser.add_argument("--allow-long-reference-experiment", action="store_true")
    parser.add_argument("--seed", type=int, default=421337)
    parser.add_argument("--set-default", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.set_defaults(func=cmd_create_qwen_profile)
