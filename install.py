#!/usr/bin/env python3
"""Install the skill and an isolated local runtime.

Model weights, reference voices, transcripts, and consent records are never
copied into the repository or the installed skill.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SKILL_SOURCE = ROOT / "skill"
SCRIPTS_SOURCE = SKILL_SOURCE / "scripts"
RUNTIME_ROOT = Path.home() / ".cache" / "generate-voice-audio"
RUNTIME_CONFIG = RUNTIME_ROOT / "runtime.json"
MODEL_ROOT = RUNTIME_ROOT / "models"

sys.path.insert(0, str(SCRIPTS_SOURCE))
import model_manager  # noqa: E402

FEATURES = model_manager.FEATURES
FAST_PROVIDERS = model_manager.FAST_PROVIDERS


class InstallError(RuntimeError):
    pass


def resolve_features(
    requested: list[str] | None,
    legacy_components: str | None,
) -> tuple[str, ...]:
    if requested and legacy_components:
        raise InstallError("use either --features or --components, not both")
    if requested:
        features = tuple(dict.fromkeys(requested))
    else:
        legacy = {
            "fast": ("fast",),
            "good": ("reference-cloning",),
            "all": ("fast", "reference-cloning", "voice-design"),
        }
        features = legacy.get(legacy_components or "", ())
    if not features:
        raise InstallError(
            "choose at least one capability with --features fast "
            "reference-cloning voice-design"
        )
    unknown = [item for item in features if item not in FEATURES]
    if unknown:
        raise InstallError("unknown feature(s): " + ", ".join(unknown))
    return features


def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=check, text=True)


def find_uv() -> str:
    uv = shutil.which("uv")
    if not uv:
        raise InstallError(
            "uv is required. Install it from https://docs.astral.sh/uv/ and rerun."
        )
    return uv


def runtime_python(runtime_dir: Path) -> Path:
    if os.name == "nt":
        return runtime_dir / "Scripts" / "python.exe"
    return runtime_dir / "bin" / "python"


def packages_for(
    features: tuple[str, ...],
    *,
    fast_provider: str,
) -> list[str]:
    groups = model_manager.package_groups_for(
        features,
        fast_provider=fast_provider,
    )
    return list(model_manager.requirements_for_package_groups(groups))


def probe_runtime(
    python: Path,
    features: tuple[str, ...],
    *,
    fast_provider: str,
) -> None:
    modules = ["numpy", "scipy", "soundfile"]
    if "fast" in features:
        modules.append("fasttext")
        if fast_provider == "kokoro":
            modules.extend(["torch", "kokoro", "huggingface_hub"])
        elif fast_provider == "supertonic":
            modules.extend(
                ["torch", "supertonic", "onnxruntime", "huggingface_hub"]
            )
    if {"reference-cloning", "voice-design"} & set(features):
        modules.extend(
            [
                "qwen_tts",
                "transformers",
                "librosa",
                "safetensors",
                "huggingface_hub",
            ]
        )
    expression = "; ".join(f"import {name}" for name in modules)
    result = subprocess.run(
        [str(python), "-c", expression],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise InstallError(
            "runtime dependency probe failed:\n"
            + (result.stderr.strip() or result.stdout.strip())
        )


def copy_skill(destination: Path) -> Path | None:
    if not (SKILL_SOURCE / "SKILL.md").is_file():
        raise InstallError(f"skill source is incomplete: {SKILL_SOURCE}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    backup: Path | None = None
    try:
        shutil.copytree(
            SKILL_SOURCE,
            staging,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
        )
        if destination.exists():
            backup = destination.with_name(
                f"{destination.name}.backup-{time.strftime('%Y%m%d-%H%M%S')}"
            )
            if backup.exists():
                raise InstallError(f"backup destination already exists: {backup}")
            os.replace(destination, backup)
        os.replace(staging, destination)
        return backup
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def write_runtime_config(
    python: Path,
    features: tuple[str, ...],
    fast_provider: str,
    default_profile: str | None,
    *,
    activate: bool = True,
) -> None:
    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    if RUNTIME_CONFIG.is_file():
        try:
            existing = json.loads(RUNTIME_CONFIG.read_text(encoding="utf-8"))
            document = model_manager.migrate_runtime_config(existing)
        except (OSError, ValueError, json.JSONDecodeError, model_manager.ModelManagerError):
            document = {}
    else:
        document = {}
    configured_python = document.get("python")
    try:
        python_changed = (
            not isinstance(configured_python, str)
            or os.path.normcase(str(Path(configured_python).expanduser().resolve()))
            != os.path.normcase(str(python.resolve()))
        )
    except (OSError, RuntimeError, ValueError):
        python_changed = True
    document.update(
        {
            "schema_version": model_manager.SCHEMA_VERSION,
            "python": str(python.resolve()),
            "components": None,
            "installed_from": str(ROOT),
            "default_profile": (
                str(Path(default_profile).expanduser().resolve())
                if default_profile
                else document.get("default_profile")
            ),
        }
    )
    previous_features = (
        document["features"]
        if isinstance(document.get("features"), dict)
        else {}
    )
    document["features"] = {
        **previous_features,
        "selected": (
            sorted(features)
            if activate
            else list(previous_features.get("selected", []))
        ),
        "fast_provider": (
            fast_provider
            if activate
            else previous_features.get("fast_provider", "auto")
        ),
    }
    if not isinstance(document.get("models"), dict):
        document["models"] = {}
    if python_changed or not isinstance(document.get("package_groups"), dict):
        # Package-group records describe one concrete interpreter. Reusing
        # them after a runtime change could skip dependencies in the new venv.
        document["package_groups"] = {}
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=".runtime-",
        suffix=".json",
        dir=RUNTIME_ROOT,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        json.dump(document, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.close()
        os.replace(temporary, RUNTIME_CONFIG)
    finally:
        try:
            handle.close()
        except OSError:
            pass
        temporary.unlink(missing_ok=True)


def restore_runtime_config(previous: bytes | None) -> None:
    """Restore the pre-install runtime selection after a failed transaction."""

    if previous is None:
        RUNTIME_CONFIG.unlink(missing_ok=True)
        return
    RUNTIME_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb",
        prefix=".runtime-restore-",
        suffix=".json",
        dir=RUNTIME_CONFIG.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(previous)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, RUNTIME_CONFIG)
    finally:
        temporary.unlink(missing_ok=True)


def installation_plan(
    features: tuple[str, ...],
    *,
    fast_provider: str,
    runtime_target: Path,
    runtime_managed_by_uv: bool = True,
) -> dict[str, object]:
    model_plan = model_manager.plan_document(
        features,
        fast_provider=fast_provider,
        config_path=RUNTIME_CONFIG,
        model_root=MODEL_ROOT,
    )
    requested_groups = model_manager.package_groups_for(
        features,
        fast_provider=fast_provider,
    )
    configured = model_manager.load_runtime_config(RUNTIME_CONFIG)
    try:
        same_runtime = (
            isinstance(configured.get("python"), str)
            and os.path.normcase(
                str(Path(configured["python"]).expanduser().resolve())
            )
            == os.path.normcase(str(runtime_target.resolve()))
        )
    except (OSError, RuntimeError, ValueError):
        same_runtime = False
    missing_groups = (
        set(model_plan["missing_package_groups"])
        if same_runtime
        else set(requested_groups)
    )
    return {
        "status": "plan",
        "read_only": True,
        "features": list(features),
        "fast_provider": fast_provider,
        "python_runtime": {
            "target": str(runtime_target),
            "action": "reuse" if runtime_target.is_file() else "create",
            "requested_version": "3.12" if runtime_managed_by_uv else None,
            "tool": "uv venv" if runtime_managed_by_uv else "existing Python",
            "source": (
                "local Python 3.12 when available; otherwise uv may download "
                "a managed Python build after approval"
                if runtime_managed_by_uv
                else "user-supplied local interpreter"
            ),
            "possible_network_download": bool(
                runtime_managed_by_uv and not runtime_target.is_file()
            ),
        },
        "python_packages": packages_for(
            features,
            fast_provider=fast_provider,
        ),
        "python_runtime_target": str(runtime_target),
        "python_package_groups": [
            {
                "group": group,
                "source": "Python Package Index via uv",
                "target": str(runtime_target),
                "requirements": list(
                    model_manager.requirements_for_package_groups((group,))
                ),
                "action": "install" if group in missing_groups else "reuse",
                "size": "resolved by uv during the approved installation",
            }
            for group in requested_groups
        ],
        "models": model_plan["models"],
        "approximate_model_download_bytes": model_plan[
            "approximate_download_bytes"
        ],
        "notes": model_plan["notes"],
        "confirmation": (
            "Review this plan, ask the user for permission, then rerun the "
            "installer with --confirm-download."
        ),
    }


def emit_download_event(event: dict[str, object]) -> None:
    print(
        json.dumps(event, ensure_ascii=False, sort_keys=True),
        file=sys.stderr,
        flush=True,
    )


def mark_existing_package_groups(
    features: tuple[str, ...],
    *,
    fast_provider: str,
) -> None:
    document = model_manager.load_runtime_config(RUNTIME_CONFIG)
    groups = dict(document.get("package_groups", {}))
    for group in model_manager.package_groups_for(
        features,
        fast_provider=fast_provider,
    ):
        groups[group] = {
            "status": "installed",
            "source": "--skip-dependencies",
            "requirements": list(
                model_manager.requirements_for_package_groups((group,))
            ),
        }
    document["package_groups"] = groups
    model_manager.save_runtime_config(document, RUNTIME_CONFIG)


def targets(value: str, custom: list[str] | None = None) -> list[Path]:
    destinations: list[Path] = []
    if value in {"agents", "both", "all"}:
        destinations.append(Path.home() / ".agents" / "skills" / "generate-voice-audio")
    if value in {"codex", "both", "all"}:
        codex_target = Path.home() / ".codex" / "skills" / "generate-voice-audio"
        if codex_target not in destinations:
            destinations.append(codex_target)
    if value in {"claude", "all"}:
        claude_target = Path.home() / ".claude" / "skills" / "generate-voice-audio"
        if claude_target not in destinations:
            destinations.append(claude_target)
    for item in custom or []:
        custom_target = Path(item).expanduser().resolve()
        if custom_target not in destinations:
            destinations.append(custom_target)
    if not destinations:
        raise InstallError(
            "--target custom requires at least one --skill-dir destination"
        )
    return destinations


def resolve_default_profile(value: str | None) -> str | None:
    if not value:
        return None
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise InstallError(f"default Qwen profile does not exist: {path}")
    return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install Generate Voice Audio for local AI coding agents."
    )
    parser.add_argument(
        "--features",
        nargs="+",
        choices=FEATURES,
        help=(
            "Capabilities to install: fast, reference-cloning, voice-design. "
            "Only their dependencies and approved model assets are acquired."
        ),
    )
    parser.add_argument(
        "--components",
        choices=("fast", "good", "all"),
        help="Deprecated compatibility alias for --features.",
    )
    parser.add_argument(
        "--fast-provider",
        choices=FAST_PROVIDERS,
        default="auto",
        help=(
            "Fast model to prepare. auto installs only fastText now and defers "
            "Kokoro/Supertonic until the detected language selects one."
        ),
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print the package/model/source/size plan without changing anything.",
    )
    parser.add_argument(
        "--confirm-download",
        action="store_true",
        help="Confirm the previously reviewed package and model download plan.",
    )
    parser.add_argument(
        "--target",
        choices=("agents", "codex", "claude", "both", "all", "custom"),
        default="both",
    )
    parser.add_argument(
        "--skill-dir",
        action="append",
        default=[],
        help=(
            "Additional exact skill destination. Repeat for more than one custom "
            "agent directory."
        ),
    )
    parser.add_argument(
        "--runtime-dir",
        default=str(RUNTIME_ROOT / "venv"),
    )
    parser.add_argument(
        "--use-existing-python",
        help="Reuse an existing Python 3.12 runtime instead of creating a venv.",
    )
    parser.add_argument(
        "--skip-dependencies",
        action="store_true",
        help="Only valid with --use-existing-python; still runs the import probe.",
    )
    parser.add_argument(
        "--default-profile",
        help="Optional local Qwen profile used when --profile is omitted.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    features = resolve_features(args.features, args.components)
    planned_python = (
        Path(args.use_existing_python).expanduser().resolve()
        if args.use_existing_python
        else runtime_python(Path(args.runtime_dir).expanduser().resolve())
    )
    plan = installation_plan(
        features,
        fast_provider=args.fast_provider,
        runtime_target=planned_python,
        runtime_managed_by_uv=not bool(args.use_existing_python),
    )
    if args.plan:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if not args.confirm_download:
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        raise InstallError(
            "download confirmation is required; review the plan above and rerun "
            "with --confirm-download"
        )
    destinations = targets(args.target, args.skill_dir)
    default_profile = resolve_default_profile(args.default_profile)
    if args.skip_dependencies and not args.use_existing_python:
        raise InstallError("--skip-dependencies requires --use-existing-python")
    if args.use_existing_python:
        python = Path(args.use_existing_python).expanduser().resolve()
        if not python.is_file():
            raise InstallError(f"Python runtime does not exist: {python}")
    else:
        uv = find_uv()
        runtime_dir = Path(args.runtime_dir).expanduser().resolve()
        python = runtime_python(runtime_dir)
        if not python.is_file():
            runtime_dir.parent.mkdir(parents=True, exist_ok=True)
            run([uv, "venv", "--python", "3.12", str(runtime_dir)])
    previous_runtime_config = (
        RUNTIME_CONFIG.read_bytes() if RUNTIME_CONFIG.is_file() else None
    )
    runtime_config_changed = False
    try:
        write_runtime_config(
            python,
            features,
            args.fast_provider,
            default_profile,
            activate=False,
        )
        runtime_config_changed = True
        if args.skip_dependencies:
            mark_existing_package_groups(
                features,
                fast_provider=args.fast_provider,
            )
        model_result = model_manager.apply_features(
            features,
            fast_provider=args.fast_provider,
            select=True,
            confirm_download=True,
            config_path=RUNTIME_CONFIG,
            model_root=MODEL_ROOT,
            emit=emit_download_event,
        )
        probe_runtime(
            python,
            features,
            fast_provider=args.fast_provider,
        )

        installed: list[dict[str, str | None]] = []
        for destination in destinations:
            backup = copy_skill(destination)
            installed.append(
                {
                    "path": str(destination),
                    "backup": str(backup) if backup else None,
                }
            )
    except Exception:
        if runtime_config_changed:
            restore_runtime_config(previous_runtime_config)
        raise
    result = {
        "status": "installed",
        "runtime": str(python),
        "features": list(features),
        "fast_provider": args.fast_provider,
        "models": model_result,
        "skills": installed,
        "runtime_config": str(RUNTIME_CONFIG),
        "next": (
            f"{python} "
            f"{destinations[0] / 'scripts' / 'generate_voice_audio.py'} "
            + (
                "doctor --quality fast --no-require-whisper"
                if "fast" in features
                else "doctor --quality good"
            )
        ),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (InstallError, model_manager.ModelManagerError) as exc:
        print(f"install: {exc}", file=sys.stderr)
        raise SystemExit(2)
