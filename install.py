#!/usr/bin/env python3
"""Install the skill and an isolated local runtime.

Model weights, reference voices, transcripts, and consent records are never
copied into the repository or the installed skill.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SKILL_SOURCE = ROOT / "skill"
RUNTIME_ROOT = Path.home() / ".cache" / "generate-voice-audio"
RUNTIME_CONFIG = RUNTIME_ROOT / "runtime.json"

COMMON_PACKAGES = [
    "numpy<3",
    "scipy>=1.14",
    "soundfile>=0.13",
]
FAST_PACKAGES = [
    "fasttext-wheel==0.9.2",
    "torch",
    "kokoro==0.9.4",
    "misaki[en]==0.9.4",
    "supertonic==1.3.1",
]
GOOD_PACKAGES = [
    "qwen-tts==0.1.1",
    "transformers",
    "librosa",
    "safetensors",
    "huggingface-hub",
]


class InstallError(RuntimeError):
    pass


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


def install_packages(python: Path, components: str) -> None:
    uv = find_uv()
    packages = list(COMMON_PACKAGES)
    if components in {"fast", "all"}:
        packages.extend(FAST_PACKAGES)
        if platform.system() in {"Windows", "Linux"}:
            packages.append("onnxruntime-gpu==1.23.2")
        else:
            packages.append("onnxruntime==1.23.2")
    if components in {"good", "all"}:
        packages.extend(GOOD_PACKAGES)
    run([uv, "pip", "install", "--python", str(python), *packages])


def probe_runtime(python: Path, components: str) -> None:
    modules = ["numpy", "scipy", "soundfile"]
    if components in {"fast", "all"}:
        modules.extend(["fasttext", "torch", "kokoro", "supertonic", "onnxruntime"])
    if components in {"good", "all"}:
        modules.extend(["qwen_tts", "transformers", "librosa", "safetensors"])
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
    components: str,
    default_profile: str | None,
) -> None:
    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    document = {
        "schema_version": "1.0",
        "python": str(python.resolve()),
        "components": components,
        "installed_from": str(ROOT),
        "default_profile": (
            str(Path(default_profile).expanduser().resolve())
            if default_profile
            else None
        ),
    }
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


def download_fasttext(python: Path) -> None:
    code = (
        "from pathlib import Path; import sys; "
        f"sys.path.insert(0, {str(SKILL_SOURCE / 'scripts')!r}); "
        "import fast_tts; "
        "path=fast_tts.ensure_fasttext_model("
        "fast_tts.DEFAULT_FASTTEXT_MODEL, allow_download=True); print(path)"
    )
    run([str(python), "-c", code])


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
        "--components",
        choices=("fast", "good", "all"),
        default="all",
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
    if not args.skip_dependencies:
        install_packages(python, args.components)
    probe_runtime(python, args.components)
    if args.components in {"fast", "all"}:
        download_fasttext(python)

    installed: list[dict[str, str | None]] = []
    for destination in destinations:
        backup = copy_skill(destination)
        installed.append(
            {
                "path": str(destination),
                "backup": str(backup) if backup else None,
            }
        )
    write_runtime_config(python, args.components, default_profile)
    result = {
        "status": "installed",
        "runtime": str(python),
        "components": args.components,
        "skills": installed,
        "runtime_config": str(RUNTIME_CONFIG),
        "next": (
            f"{python} "
            f"{destinations[0] / 'scripts' / 'generate_voice_audio.py'} "
            "doctor --quality fast --no-require-whisper"
        ),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except InstallError as exc:
        print(f"install: {exc}", file=sys.stderr)
        raise SystemExit(2)
