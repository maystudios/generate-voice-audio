from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "generate_voice_audio_install",
    ROOT / "install.py",
)
installer = importlib.util.module_from_spec(spec)
assert spec and spec.loader
sys.modules[spec.name] = installer
spec.loader.exec_module(installer)


class InstallTargetTests(unittest.TestCase):
    def test_all_targets_codex_claude_and_shared_agents(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            with patch.object(installer.Path, "home", return_value=home):
                destinations = installer.targets("all")

        self.assertEqual(
            destinations,
            [
                home / ".agents" / "skills" / "generate-voice-audio",
                home / ".codex" / "skills" / "generate-voice-audio",
                home / ".claude" / "skills" / "generate-voice-audio",
            ],
        )

    def test_custom_target_requires_a_destination(self) -> None:
        with self.assertRaises(installer.InstallError):
            installer.targets("custom")

    def test_custom_target_accepts_an_exact_skill_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "skills" / "generate-voice-audio"
            self.assertEqual(
                installer.targets("custom", [str(destination)]),
                [destination.resolve()],
            )


class DefaultProfileTests(unittest.TestCase):
    def test_existing_default_profile_is_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "profile.json"
            profile.write_text("{}\n", encoding="utf-8")
            self.assertEqual(
                installer.resolve_default_profile(str(profile)),
                str(profile.resolve()),
            )

    def test_missing_default_profile_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "missing.json"
            with self.assertRaises(installer.InstallError):
                installer.resolve_default_profile(str(profile))


if __name__ == "__main__":
    unittest.main()
