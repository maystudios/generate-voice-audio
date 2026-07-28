#!/usr/bin/env python3
"""Plan and acquire optional local TTS model snapshots.

The module deliberately imports only the Python standard library at module
scope. Hugging Face operations run in the configured skill runtime through a
small subprocess worker, so ``status`` and ``plan`` continue to work before
optional provider packages are installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


RUNTIME_ROOT = Path.home() / ".cache" / "generate-voice-audio"
RUNTIME_CONFIG = RUNTIME_ROOT / "runtime.json"
MODEL_ROOT = RUNTIME_ROOT / "models"
MARKER_NAME = ".generate-voice-audio-model.json"
SCHEMA_VERSION = "2.0"

FEATURES = ("fast", "reference-cloning", "voice-design")
FAST_PROVIDERS = ("auto", "kokoro", "supertonic")


class ModelManagerError(RuntimeError):
    """Raised when a feature plan cannot be applied safely."""


class ConfirmationRequired(ModelManagerError):
    """Raised when a mutating command lacks explicit user confirmation."""


@dataclass(frozen=True)
class ModelArtifact:
    key: str
    model_id: str
    revision: str
    directory_name: str
    approximate_bytes: int
    required_files: tuple[str, ...]
    allow_patterns: tuple[str, ...] = ()

    def destination(self, model_root: Path) -> Path:
        return model_root / self.directory_name


@dataclass(frozen=True)
class FileArtifact:
    key: str
    model_id: str
    revision: str
    filename: str
    approximate_bytes: int
    url: str
    sha256: str

    def destination(self, model_root: Path) -> Path:
        return model_root / self.filename


FASTTEXT_ARTIFACT = FileArtifact(
    key="fasttext-lid",
    model_id="facebookresearch/fastText/lid.176.ftz",
    revision="sha256:8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83",
    filename="lid.176.ftz",
    approximate_bytes=938_013,
    url="https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz",
    sha256="8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83",
)


ARTIFACTS = {
    "kokoro": ModelArtifact(
        key="kokoro",
        model_id="hexgrad/Kokoro-82M",
        revision="f3ff3571791e39611d31c381e3a41a3af07b4987",
        directory_name="kokoro-82m",
        approximate_bytes=363_323_757,
        required_files=("config.json", "kokoro-v1_0.pth"),
        allow_patterns=("config.json", "kokoro-v1_0.pth", "voices/*.pt"),
    ),
    "supertonic-3": ModelArtifact(
        key="supertonic-3",
        model_id="Supertone/supertonic-3",
        revision="724fb5abbf5502583fb520898d45929e62f02c0b",
        directory_name="supertonic-3",
        approximate_bytes=403_513_201,
        required_files=(
            "onnx/duration_predictor.onnx",
            "onnx/text_encoder.onnx",
            "onnx/tts.json",
            "onnx/unicode_indexer.json",
            "onnx/vector_estimator.onnx",
            "onnx/vocoder.onnx",
            "voice_styles/M1.json",
        ),
        allow_patterns=("onnx/*", "voice_styles/*", "config.json", "LICENSE"),
    ),
    "qwen-base": ModelArtifact(
        key="qwen-base",
        model_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        revision="fd4b254389122332181a7c3db7f27e918eec64e3",
        directory_name="qwen3-tts-12hz-1.7b-base",
        approximate_bytes=4_544_229_700,
        required_files=(
            "config.json",
            "model.safetensors",
            "speech_tokenizer/model.safetensors",
        ),
        allow_patterns=(
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "vocab.json",
            "speech_tokenizer/**",
        ),
    ),
    "qwen-voice-design": ModelArtifact(
        key="qwen-voice-design",
        model_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        revision="5ecdb67327fd37bb2e042aab12ff7391903235d3",
        directory_name="qwen3-tts-12hz-1.7b-voice-design",
        approximate_bytes=4_520_163_832,
        required_files=(
            "config.json",
            "model.safetensors",
            "speech_tokenizer/model.safetensors",
        ),
        allow_patterns=(
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "vocab.json",
            "speech_tokenizer/**",
        ),
    ),
}

COMMON_REQUIREMENTS = (
    "numpy<3",
    "scipy>=1.14",
    "soundfile>=0.13",
)
PACKAGE_GROUPS = {
    "fast-base": (
        *COMMON_REQUIREMENTS,
        "fasttext-wheel==0.9.2",
    ),
    "fast-kokoro": (
        "torch",
        "kokoro==0.9.4",
        "misaki[en,ja,zh]==0.9.4",
        "huggingface-hub",
    ),
    "fast-supertonic": (
        "torch",
        "supertonic==1.3.1",
        "huggingface-hub",
    ),
    "qwen": (
        *COMMON_REQUIREMENTS,
        "torch",
        "qwen-tts==0.1.1",
        "transformers",
        "librosa",
        "safetensors",
        "huggingface-hub",
    ),
}


HUGGING_FACE_WORKER = r"""
import fnmatch
import inspect
import json
import sys

from huggingface_hub import HfApi, snapshot_download

action = sys.argv[1]
request = json.load(sys.stdin)
kwargs = {
    "repo_id": request["model_id"],
    "revision": request["revision"],
}
patterns = request.get("allow_patterns")
if patterns:
    kwargs["allow_patterns"] = patterns

if action == "dry-run":
    if "dry_run" in inspect.signature(snapshot_download).parameters:
        files = snapshot_download(dry_run=True, **kwargs)
        document = {
            "method": "snapshot_download.dry_run",
            "files": len(files),
            "total_bytes": sum(int(getattr(item, "file_size", 0) or 0) for item in files),
            "download_bytes": sum(
                int(getattr(item, "file_size", 0) or 0)
                for item in files
                if bool(getattr(item, "will_download", True))
            ),
        }
    else:
        # huggingface-hub < 1.0 has no snapshot dry-run. Model metadata is the
        # equivalent read-only fallback and deliberately overestimates bytes
        # when files already exist in the global cache.
        info = HfApi().model_info(
            request["model_id"],
            revision=request["revision"],
            files_metadata=True,
        )
        patterns = request.get("allow_patterns") or []
        files = [
            item
            for item in info.siblings
            if not patterns
            or any(fnmatch.fnmatch(item.rfilename, pattern) for pattern in patterns)
        ]
        total = sum(int(getattr(item, "size", 0) or 0) for item in files)
        document = {
            "method": "HfApi.model_info",
            "files": len(files),
            "total_bytes": total,
            "download_bytes": total,
        }
elif action == "download":
    # local_dir is intentional: each transaction needs one self-contained
    # directory that can be validated and atomically renamed. cache_dir creates
    # a blobs/refs/snapshots hierarchy whose snapshot links cannot be promoted
    # independently without breaking their backing paths.
    kwargs["local_dir"] = request["destination"]
    document = {"path": snapshot_download(**kwargs)}
else:
    raise RuntimeError("unsupported Hugging Face worker action: " + action)

print(json.dumps(document, ensure_ascii=False))
"""


HfRunner = Callable[[Path, str, dict[str, Any]], dict[str, Any]]
PackageRunner = Callable[[Path, tuple[str, ...]], None]
FileRunner = Callable[[str, Path], None]
Emitter = Callable[[dict[str, Any]], None]


@contextmanager
def _runtime_lock(config_path: Path):
    """Serialize package, model, and runtime-config mutations across processes."""

    lock_path = config_path.with_name(f"{config_path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    stream = lock_path.open("a+b")
    if lock_path.stat().st_size == 0:
        stream.write(b"\0")
        stream.flush()

    if os.name == "nt":
        import msvcrt

        deadline = time.monotonic() + 60 * 60
        while True:
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    stream.close()
                    raise ModelManagerError(
                        f"timed out waiting for model-manager lock: {lock_path}"
                    ) from exc
                time.sleep(0.2)
        unlock = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        unlock = lambda: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    try:
        yield
    finally:
        stream.seek(0)
        try:
            unlock()
        finally:
            stream.close()


def _subprocess_hf_runner(
    runtime_python: Path,
    action: str,
    request: dict[str, Any],
) -> dict[str, Any]:
    completed = subprocess.run(
        [str(runtime_python), "-c", HUGGING_FACE_WORKER, action],
        input=json.dumps(request, ensure_ascii=False),
        stdout=subprocess.PIPE,
        text=True,
        check=False,
    )
    if completed.returncode:
        detail = completed.stdout.strip() or "see download output above"
        raise ModelManagerError(
            f"Hugging Face {action} failed for {request['model_id']}: {detail}"
        )
    try:
        document = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise ModelManagerError(
            f"Hugging Face {action} returned invalid JSON for {request['model_id']}"
        ) from exc
    if not isinstance(document, dict):
        raise ModelManagerError(
            f"Hugging Face {action} returned an invalid result for {request['model_id']}"
        )
    return document


def _uv_package_runner(
    runtime_python: Path,
    requirements: tuple[str, ...],
) -> None:
    uv = shutil.which("uv")
    if not uv:
        raise ModelManagerError(
            "uv is required to add a feature to the isolated runtime"
        )
    completed = subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(runtime_python),
            *requirements,
        ],
        check=False,
    )
    if completed.returncode:
        raise ModelManagerError(
            "runtime package installation failed; see uv output above"
        )


def _url_file_runner(url: str, destination: Path) -> None:
    urllib.request.urlretrieve(url, destination)


def _default_config() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "python": str(Path(sys.executable).resolve()),
        "components": None,
        "default_profile": None,
        "features": {
            "selected": [],
            "fast_provider": "auto",
        },
        "package_groups": {},
        "models": {},
    }


def _legacy_features(components: Any) -> list[str]:
    mapping = {
        "fast": ["fast"],
        "good": ["reference-cloning"],
        # Schema 1 ``all`` pre-dated managed VoiceDesign weights. Do not claim
        # that the VoiceDesign checkpoint is selected merely because Qwen
        # Python dependencies were once installed.
        "all": ["fast", "reference-cloning"],
    }
    return list(mapping.get(components, ()))


def migrate_runtime_config(document: dict[str, Any]) -> dict[str, Any]:
    """Return a schema-2 document while preserving unrelated legacy fields."""

    if not isinstance(document, dict):
        raise ModelManagerError("runtime configuration must be a JSON object")
    migrated = dict(document)
    feature_document = migrated.get("features")
    if not isinstance(feature_document, dict):
        feature_document = {}

    selected_value = feature_document.get("selected")
    if not isinstance(selected_value, list):
        selected_value = _legacy_features(migrated.get("components"))
    selected = sorted(
        {
            str(item)
            for item in selected_value
            if isinstance(item, str) and item in FEATURES
        }
    )
    fast_provider = feature_document.get("fast_provider", "auto")
    if fast_provider not in FAST_PROVIDERS:
        fast_provider = "auto"

    models = migrated.get("models")
    if not isinstance(models, dict):
        models = {}
    package_groups = migrated.get("package_groups")
    if not isinstance(package_groups, dict):
        package_groups = {}
    if not package_groups:
        legacy_groups: tuple[str, ...] = ()
        if migrated.get("components") == "fast":
            legacy_groups = ("fast-base", "fast-kokoro", "fast-supertonic")
        elif migrated.get("components") == "good":
            legacy_groups = ("qwen",)
        elif migrated.get("components") == "all":
            legacy_groups = (
                "fast-base",
                "fast-kokoro",
                "fast-supertonic",
                "qwen",
            )
        package_groups = {
            group: {"status": "installed", "migrated_from_schema": "1.0"}
            for group in legacy_groups
        }

    migrated["schema_version"] = SCHEMA_VERSION
    migrated.setdefault("python", str(Path(sys.executable).resolve()))
    migrated.setdefault("components", None)
    migrated.setdefault("default_profile", None)
    migrated["features"] = {
        **feature_document,
        "selected": selected,
        "fast_provider": fast_provider,
    }
    migrated["package_groups"] = package_groups
    migrated["models"] = models
    return migrated


def _load_runtime_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return _default_config()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelManagerError(f"invalid runtime configuration: {path}") from exc
    return migrate_runtime_config(document)


def load_runtime_config(path: Path | str = RUNTIME_CONFIG) -> dict[str, Any]:
    """Load and migrate the runtime configuration without writing it."""

    return _load_runtime_config(Path(path).expanduser().resolve())


def save_runtime_config(
    document: dict[str, Any],
    path: Path | str = RUNTIME_CONFIG,
) -> None:
    """Atomically save a migrated runtime configuration."""

    _atomic_write_json(
        Path(path).expanduser().resolve(),
        migrate_runtime_config(document),
    )


def managed_model_path(
    asset_id: str,
    *,
    config_path: Path | str = RUNTIME_CONFIG,
) -> Path | None:
    """Return a configured installed asset path, or ``None`` when unavailable.

    Hugging Face snapshots use ``snapshot_path``. The small independently
    downloaded fastText classifier uses ``path``. Supporting both shapes keeps
    provider code independent from the acquisition mechanism.
    """

    config = load_runtime_config(config_path)
    models = config.get("models")
    if not isinstance(models, dict):
        return None
    entry = models.get(asset_id)
    if not isinstance(entry, dict) or entry.get("status") != "installed":
        return None
    value = (
        entry.get("path")
        if asset_id == "fasttext-lid"
        else entry.get("snapshot_path")
    )
    if not isinstance(value, str) or not value.strip():
        return None
    resolved = Path(value).expanduser().resolve()
    return resolved if resolved.exists() else None


def _atomic_write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{path.name}-",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        json.dump(document, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.close()
        os.replace(temporary, path)
    finally:
        try:
            handle.close()
        except OSError:
            pass
        temporary.unlink(missing_ok=True)


def _parse_features(value: str) -> tuple[str, ...]:
    items = tuple(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    unknown = [item for item in items if item not in FEATURES]
    if unknown:
        raise argparse.ArgumentTypeError(
            "unknown feature(s): "
            + ", ".join(unknown)
            + "; choose from "
            + ", ".join(FEATURES)
        )
    if not items:
        raise argparse.ArgumentTypeError("at least one feature is required")
    return items


def artifacts_for(
    features: Sequence[str],
    *,
    fast_provider: str,
) -> tuple[ModelArtifact | FileArtifact, ...]:
    artifacts: list[ModelArtifact | FileArtifact] = []
    keys: list[str] = []
    if "fast" in features:
        artifacts.append(FASTTEXT_ARTIFACT)
        if fast_provider == "kokoro":
            keys.append("kokoro")
        elif fast_provider == "supertonic":
            keys.append("supertonic-3")
        elif fast_provider != "auto":
            raise ModelManagerError(f"unsupported fast provider: {fast_provider}")
    if "reference-cloning" in features:
        keys.append("qwen-base")
    if "voice-design" in features:
        keys.append("qwen-voice-design")
    artifacts.extend(ARTIFACTS[key] for key in dict.fromkeys(keys))
    return tuple(artifacts)


def package_groups_for(
    features: Sequence[str],
    *,
    fast_provider: str,
) -> tuple[str, ...]:
    groups: list[str] = []
    if "fast" in features:
        groups.append("fast-base")
        if fast_provider == "kokoro":
            groups.append("fast-kokoro")
        elif fast_provider == "supertonic":
            groups.append("fast-supertonic")
        elif fast_provider != "auto":
            raise ModelManagerError(f"unsupported fast provider: {fast_provider}")
    if "reference-cloning" in features or "voice-design" in features:
        groups.append("qwen")
    return tuple(dict.fromkeys(groups))


def requirements_for_package_groups(groups: Sequence[str]) -> tuple[str, ...]:
    requirements: list[str] = []
    for group in groups:
        values = list(PACKAGE_GROUPS[group])
        if group == "fast-supertonic":
            values.append(
                "onnxruntime-gpu==1.23.2"
                if platform.system() in {"Windows", "Linux"}
                else "onnxruntime==1.23.2"
            )
        requirements.extend(values)
    return tuple(dict.fromkeys(requirements))


def _package_group_ready(
    configured_groups: dict[str, Any],
    group: str,
) -> bool:
    """Return whether one package group matches the current audited manifest."""

    entry = configured_groups.get(group)
    if not isinstance(entry, dict) or entry.get("status") != "installed":
        return False
    recorded = entry.get("requirements")
    if not isinstance(recorded, list) or not all(
        isinstance(item, str) for item in recorded
    ):
        return False
    return tuple(recorded) == requirements_for_package_groups((group,))


def _marker_path(destination: Path) -> Path:
    return destination / MARKER_NAME


def _read_marker(destination: Path) -> dict[str, Any] | None:
    marker_path = _marker_path(destination)
    if not marker_path.is_file():
        return None
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return marker if isinstance(marker, dict) else None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_state(
    artifact: ModelArtifact | FileArtifact,
    model_root: Path,
) -> str:
    destination = artifact.destination(model_root)
    if not destination.exists():
        return "missing"
    if isinstance(artifact, FileArtifact):
        if not destination.is_file():
            return "conflict"
        return (
            "ready"
            if _sha256_file(destination).casefold() == artifact.sha256.casefold()
            else "conflict"
        )
    marker = _read_marker(destination)
    if (
        marker is None
        or marker.get("model_id") != artifact.model_id
        or marker.get("revision") != artifact.revision
    ):
        return "conflict"
    if any(not (destination / relative).is_file() for relative in artifact.required_files):
        return "incomplete"
    return "ready"


def _artifact_plan(
    artifact: ModelArtifact | FileArtifact,
    model_root: Path,
) -> dict[str, Any]:
    state = _artifact_state(artifact, model_root)
    return {
        "key": artifact.key,
        "model_id": artifact.model_id,
        "source": (
            artifact.url
            if isinstance(artifact, FileArtifact)
            else f"https://huggingface.co/{artifact.model_id}"
        ),
        "revision": artifact.revision,
        "target": str(artifact.destination(model_root)),
        "approximate_bytes": artifact.approximate_bytes,
        "approximate_gib": round(artifact.approximate_bytes / (1024**3), 3),
        "state": state,
        "action": "reuse" if state == "ready" else "download",
    }


def plan_document(
    features: Sequence[str],
    *,
    fast_provider: str,
    config_path: Path = RUNTIME_CONFIG,
    model_root: Path = MODEL_ROOT,
) -> dict[str, Any]:
    config = _load_runtime_config(config_path)
    artifacts = artifacts_for(features, fast_provider=fast_provider)
    requested_groups = package_groups_for(features, fast_provider=fast_provider)
    configured_groups = config.get("package_groups", {})
    missing_groups = [
        group
        for group in requested_groups
        if not _package_group_ready(configured_groups, group)
    ]
    plans = [_artifact_plan(artifact, model_root) for artifact in artifacts]
    downloads = [item for item in plans if item["action"] == "download"]
    notes: list[str] = []
    if "fast" in features and fast_provider == "auto":
        notes.append(
            "Fast provider weights are deferred until language detection resolves "
            "Kokoro or Supertonic."
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "command": "plan",
        "read_only": True,
        "features": list(features),
        "fast_provider": fast_provider,
        "currently_selected": config["features"]["selected"],
        "python_runtime_target": config.get("python"),
        "package_groups": list(requested_groups),
        "missing_package_groups": missing_groups,
        "python_package_plan": [
            {
                "group": group,
                "source": "Python Package Index via uv",
                "target": config.get("python"),
                "requirements": list(
                    requirements_for_package_groups((group,))
                ),
                "action": "install" if group in missing_groups else "reuse",
                "size": "resolved by uv during the approved installation",
            }
            for group in requested_groups
        ],
        "models": plans,
        "download_count": len(downloads),
        "approximate_download_bytes": sum(
            int(item["approximate_bytes"]) for item in downloads
        ),
        "notes": notes,
    }


def status_document(
    *,
    config_path: Path = RUNTIME_CONFIG,
    model_root: Path = MODEL_ROOT,
) -> dict[str, Any]:
    config = _load_runtime_config(config_path)
    models = [
        _artifact_plan(artifact, model_root)
        for artifact in (FASTTEXT_ARTIFACT, *ARTIFACTS.values())
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "command": "status",
        "runtime_config": str(config_path),
        "configured_python": config.get("python"),
        "selected_features": config["features"]["selected"],
        "fast_provider": config["features"]["fast_provider"],
        "package_groups": config["package_groups"],
        "models": models,
    }


def _runtime_python(config: dict[str, Any]) -> Path:
    value = config.get("python")
    if not isinstance(value, str) or not value.strip():
        raise ModelManagerError("runtime configuration contains no Python executable")
    python = Path(value).expanduser().resolve()
    if not python.is_file():
        raise ModelManagerError(f"configured runtime Python does not exist: {python}")
    return python


def _hf_request(artifact: ModelArtifact, destination: Path | None = None) -> dict[str, Any]:
    request: dict[str, Any] = {
        "model_id": artifact.model_id,
        "revision": artifact.revision,
    }
    if artifact.allow_patterns:
        request["allow_patterns"] = list(artifact.allow_patterns)
    if destination is not None:
        request["destination"] = str(destination)
    return request


def _write_marker(destination: Path, artifact: ModelArtifact) -> None:
    marker = {
        "schema_version": "1.0",
        "model_id": artifact.model_id,
        "revision": artifact.revision,
    }
    _atomic_write_json(_marker_path(destination), marker)


def _validate_staging(destination: Path, artifact: ModelArtifact) -> None:
    missing = [
        relative
        for relative in artifact.required_files
        if not (destination / relative).is_file()
    ]
    if missing:
        raise ModelManagerError(
            f"downloaded snapshot for {artifact.model_id} is incomplete: "
            + ", ".join(missing)
        )


def _validate_file_staging(destination: Path, artifact: FileArtifact) -> None:
    if not destination.is_file():
        raise ModelManagerError(
            f"downloaded file is missing for {artifact.model_id}: {destination}"
        )
    observed = _sha256_file(destination)
    if observed.casefold() != artifact.sha256.casefold():
        raise ModelManagerError(
            f"downloaded file failed SHA-256 verification for {artifact.model_id}: "
            f"expected {artifact.sha256}, observed {observed}"
        )


def _apply_features_locked(
    features: Sequence[str],
    *,
    fast_provider: str,
    select: bool,
    confirm_download: bool,
    config_path: Path = RUNTIME_CONFIG,
    model_root: Path = MODEL_ROOT,
    runner: HfRunner = _subprocess_hf_runner,
    package_runner: PackageRunner = _uv_package_runner,
    file_runner: FileRunner = _url_file_runner,
    emit: Emitter | None = None,
) -> dict[str, Any]:
    """Ensure feature snapshots and optionally make the feature set active."""

    if not confirm_download:
        raise ConfirmationRequired(
            "mutating feature commands require --confirm-download after the "
            "download plan has been shown to the user"
        )
    if not config_path.is_file():
        raise ModelManagerError(
            "the isolated runtime is not initialized; run the repository "
            "installer before downloading packages or models"
        )
    emit = emit or (lambda _event: None)
    config = _load_runtime_config(config_path)
    runtime_python = _runtime_python(config)
    artifacts = artifacts_for(features, fast_provider=fast_provider)
    requested_groups = package_groups_for(features, fast_provider=fast_provider)
    configured_groups = config.get("package_groups", {})
    missing_groups = [
        group
        for group in requested_groups
        if not _package_group_ready(configured_groups, group)
    ]
    missing: list[ModelArtifact | FileArtifact] = []
    reused: list[ModelArtifact | FileArtifact] = []
    for artifact in artifacts:
        state = _artifact_state(artifact, model_root)
        if state == "ready":
            reused.append(artifact)
        elif state == "missing":
            missing.append(artifact)
        else:
            raise ModelManagerError(
                f"managed target is {state} and will not be overwritten: "
                f"{artifact.destination(model_root)}"
            )

    dry_runs: dict[str, dict[str, Any]] = {}
    staged: list[tuple[ModelArtifact | FileArtifact, Path]] = []
    promoted: list[tuple[ModelArtifact | FileArtifact, Path]] = []
    transaction = uuid.uuid4().hex
    try:
        if missing_groups:
            requirements = requirements_for_package_groups(missing_groups)
            emit(
                {
                    "event": "package_install_started",
                    "groups": missing_groups,
                    "requirements": list(requirements),
                }
            )
            package_runner(runtime_python, requirements)
            emit(
                {
                    "event": "package_install_complete",
                    "groups": missing_groups,
                }
            )

        for artifact in missing:
            if isinstance(artifact, FileArtifact):
                continue
            emit(
                {
                    "event": "download_planning",
                    "model_id": artifact.model_id,
                    "revision": artifact.revision,
                }
            )
            dry_runs[artifact.key] = runner(
                runtime_python,
                "dry-run",
                _hf_request(artifact),
            )

        for artifact in missing:
            target = artifact.destination(model_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            staging = target.with_name(f".{target.name}.partial-{transaction}")
            if staging.exists():
                raise ModelManagerError(f"staging target already exists: {staging}")
            staged.append((artifact, staging))
            emit(
                {
                    "event": "download_started",
                    "model_id": artifact.model_id,
                    "revision": artifact.revision,
                    "target": str(target),
                    "dry_run": dry_runs.get(
                        artifact.key,
                        {
                            "method": "fixed-url-with-sha256",
                            "download_bytes": artifact.approximate_bytes,
                        },
                    ),
                }
            )
            if isinstance(artifact, FileArtifact):
                file_runner(artifact.url, staging)
                _validate_file_staging(staging, artifact)
            else:
                runner(
                    runtime_python,
                    "download",
                    _hf_request(artifact, staging),
                )
                _validate_staging(staging, artifact)
                _write_marker(staging, artifact)
            emit(
                {
                    "event": "download_staged",
                    "model_id": artifact.model_id,
                    "target": str(target),
                }
            )

        for artifact, staging in staged:
            target = artifact.destination(model_root)
            if target.exists():
                raise ModelManagerError(
                    f"model target appeared during download and was not overwritten: {target}"
                )
            os.replace(staging, target)
            promoted.append((artifact, target))

        models = dict(config.get("models", {}))
        for artifact in (*reused, *missing):
            if isinstance(artifact, FileArtifact):
                models[artifact.key] = {
                    "model_id": artifact.model_id,
                    "revision": artifact.revision,
                    "path": str(artifact.destination(model_root)),
                    "sha256": artifact.sha256,
                    "status": "installed",
                }
            else:
                models[artifact.key] = {
                    "model_id": artifact.model_id,
                    "revision": artifact.revision,
                    "snapshot_path": str(artifact.destination(model_root)),
                    "status": "installed",
                }
        config["models"] = models
        package_group_document = dict(config.get("package_groups", {}))
        for group in requested_groups:
            package_group_document[group] = {
                "status": "installed",
                "requirements": list(requirements_for_package_groups((group,))),
            }
        config["package_groups"] = package_group_document
        if select:
            config["features"]["selected"] = sorted(set(features))
            config["features"]["fast_provider"] = fast_provider
        _atomic_write_json(config_path, config)
    except Exception:
        for artifact, target in reversed(promoted):
            staging = target.with_name(f".{target.name}.partial-{transaction}")
            if target.exists() and not staging.exists():
                os.replace(target, staging)
        for _artifact, staging in staged:
            if staging.exists():
                if staging.is_dir():
                    shutil.rmtree(staging, ignore_errors=True)
                else:
                    staging.unlink(missing_ok=True)
        raise

    for artifact in missing:
        emit(
            {
                "event": "download_complete",
                "model_id": artifact.model_id,
                "target": str(artifact.destination(model_root)),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "selected" if select else "ensured",
        "features": list(features),
        "fast_provider": fast_provider,
        "downloaded_models": [artifact.key for artifact in missing],
        "reused_models": [artifact.key for artifact in reused],
        "installed_package_groups": missing_groups,
        "runtime_config": str(config_path),
    }


def apply_features(
    features: Sequence[str],
    *,
    fast_provider: str,
    select: bool,
    confirm_download: bool,
    config_path: Path = RUNTIME_CONFIG,
    model_root: Path = MODEL_ROOT,
    runner: HfRunner = _subprocess_hf_runner,
    package_runner: PackageRunner = _uv_package_runner,
    file_runner: FileRunner = _url_file_runner,
    emit: Emitter | None = None,
) -> dict[str, Any]:
    """Ensure features under one cross-process runtime transaction."""

    if not confirm_download:
        raise ConfirmationRequired(
            "mutating feature commands require --confirm-download after the "
            "download plan has been shown to the user"
        )
    if not config_path.is_file():
        raise ModelManagerError(
            "the isolated runtime is not initialized; run the repository "
            "installer before downloading packages or models"
        )
    with _runtime_lock(config_path):
        return _apply_features_locked(
            features,
            fast_provider=fast_provider,
            select=select,
            confirm_download=confirm_download,
            config_path=config_path,
            model_root=model_root,
            runner=runner,
            package_runner=package_runner,
            file_runner=file_runner,
            emit=emit,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan, download, and select optional Generate Voice Audio models."
    )
    parser.add_argument(
        "--runtime-config",
        default=str(RUNTIME_CONFIG),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--model-root",
        default=str(MODEL_ROOT),
        help=argparse.SUPPRESS,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status", help="Show selected features and model availability.")

    for name, help_text in (
        ("plan", "Show sources, revisions, targets, and approximate download sizes."),
        ("ensure", "Download missing models without changing the selected feature set."),
        ("select", "Download missing models and make this feature set active."),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--features", required=True, type=_parse_features)
        command.add_argument(
            "--fast-provider",
            choices=FAST_PROVIDERS,
            default="auto",
        )
        if name != "plan":
            command.add_argument(
                "--confirm-download",
                action="store_true",
                help="Confirm the displayed model download and configuration mutation.",
            )
    return parser


def _print_json(document: dict[str, Any]) -> None:
    print(json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True))


def _stderr_jsonl_event(document: dict[str, Any]) -> None:
    print(
        json.dumps(document, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
        file=sys.stderr,
        flush=True,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: HfRunner = _subprocess_hf_runner,
    package_runner: PackageRunner = _uv_package_runner,
    file_runner: FileRunner = _url_file_runner,
    emit: Emitter | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config_path = Path(args.runtime_config).expanduser().resolve()
    model_root = Path(args.model_root).expanduser().resolve()
    try:
        if args.command == "status":
            result = status_document(config_path=config_path, model_root=model_root)
        elif args.command == "plan":
            result = plan_document(
                args.features,
                fast_provider=args.fast_provider,
                config_path=config_path,
                model_root=model_root,
            )
        else:
            result = apply_features(
                args.features,
                fast_provider=args.fast_provider,
                select=args.command == "select",
                confirm_download=args.confirm_download,
                config_path=config_path,
                model_root=model_root,
                runner=runner,
                package_runner=package_runner,
                file_runner=file_runner,
                emit=emit or _stderr_jsonl_event,
            )
        _print_json(result)
        return 0
    except ConfirmationRequired as exc:
        _print_json(
            {
                "status": "confirmation_required",
                "error": str(exc),
            }
        )
        return 4
    except ModelManagerError as exc:
        print(f"model_manager: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
