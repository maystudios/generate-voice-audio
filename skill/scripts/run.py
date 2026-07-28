#!/usr/bin/env python3
"""Launch the skill with its isolated installed runtime."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


RUNTIME_CONFIG = (
    Path.home() / ".cache" / "generate-voice-audio" / "runtime.json"
)


def _has_option(arguments: list[str], option: str) -> bool:
    return any(
        argument == option or argument.startswith(f"{option}=")
        for argument in arguments
    )


def main() -> int:
    arguments = list(sys.argv[1:])
    if arguments[:1] == ["models"]:
        target = Path(__file__).with_name("model_manager.py").resolve()
        arguments = arguments[1:]
    else:
        target = Path(__file__).with_name("generate_voice_audio.py").resolve()
    python = Path(sys.executable)
    if RUNTIME_CONFIG.is_file():
        try:
            document = json.loads(RUNTIME_CONFIG.read_text(encoding="utf-8"))
            configured = Path(str(document["python"])).expanduser().resolve()
            if configured.is_file():
                python = configured
            default_profile = document.get("default_profile")
            if default_profile and "GENERATE_VOICE_AUDIO_PROFILE" not in os.environ:
                os.environ["GENERATE_VOICE_AUDIO_PROFILE"] = str(default_profile)
            feature_config = document.get("features")
            configured_provider = (
                feature_config.get("fast_provider")
                if isinstance(feature_config, dict)
                else None
            )
            if (
                target.name == "generate_voice_audio.py"
                and arguments[:1] in (["doctor"], ["generate"])
                and configured_provider in {"auto", "kokoro", "supertonic"}
                and not _has_option(arguments, "--fast-provider")
            ):
                arguments.extend(["--fast-provider", configured_provider])
        except (KeyError, OSError, ValueError, json.JSONDecodeError):
            pass
    completed = subprocess.run([str(python), str(target), *arguments], check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
