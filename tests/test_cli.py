from __future__ import annotations

import argparse
import importlib.util
import io
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skill" / "scripts"
sys.path.insert(0, str(SCRIPTS))

spec = importlib.util.spec_from_file_location(
    "generate_voice_audio",
    SCRIPTS / "generate_voice_audio.py",
)
voice_audio = importlib.util.module_from_spec(spec)
assert spec and spec.loader
sys.modules[spec.name] = voice_audio
spec.loader.exec_module(voice_audio)


class ParserTests(unittest.TestCase):
    def test_good_is_backward_compatible_default(self) -> None:
        args = voice_audio.build_parser().parse_args(
            ["generate", "--text", "Hello.", "--output", "hello.wav"]
        )
        self.assertEqual(args.quality, "good")
        self.assertEqual(args.language, "auto")

    def test_fast_mode_accepts_auto_routing(self) -> None:
        args = voice_audio.build_parser().parse_args(
            [
                "generate",
                "--quality",
                "fast",
                "--text",
                "Hallo Welt.",
                "--output",
                "hallo.wav",
            ]
        )
        self.assertEqual(args.fast_provider, "auto")
        self.assertEqual(args.hardware, "auto")

    def test_voice_design_requires_an_explicit_description_choice(self) -> None:
        parser = voice_audio.build_parser()
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(
                    [
                        "design-voice",
                        "--voice-design-model-path",
                        "design-model",
                        "--output",
                        "voice.wav",
                    ]
                )

    def test_qwen_profile_requires_a_persistent_transcript_file(self) -> None:
        args = voice_audio.build_parser().parse_args(
            [
                "create-qwen-profile",
                "--source-kind",
                "authorized_recording",
                "--reference-audio",
                "voice.wav",
                "--reference-text-file",
                "voice.txt",
                "--base-model-path",
                "base-model",
                "--profile-output",
                "profile.json",
                "--consent-output",
                "authorization.json",
                "--profile-id",
                "voice-profile",
            ]
        )
        self.assertEqual(args.reference_text_file, "voice.txt")
        self.assertFalse(hasattr(args, "reference_text"))

    def test_good_doctor_exposes_the_cuda_device(self) -> None:
        args = voice_audio.build_parser().parse_args(
            ["doctor", "--quality", "good", "--device", "cuda:2"]
        )
        self.assertEqual(args.device, "cuda:2")

    def test_fast_provider_download_requires_a_second_explicit_confirmation(self) -> None:
        args = argparse.Namespace(
            kokoro_model_path=None,
            supertonic_model_path=None,
            confirm_model_download=False,
        )
        with (
            patch.object(voice_audio, "_managed_model_path", return_value=None),
            patch.object(
                voice_audio.model_manager,
                "plan_document",
                return_value={"models": [{"key": "supertonic-3"}]},
            ),
            redirect_stderr(io.StringIO()) as stderr,
        ):
            with self.assertRaises(voice_audio.VoiceAudioError):
                voice_audio._ensure_routed_fast_provider(
                    args,
                    language="de",
                    provider="supertonic",
                )
        self.assertIn("model_download_confirmation_required", stderr.getvalue())
        self.assertIn("--confirm-model-download", stderr.getvalue())

    def test_confirmed_fast_provider_download_uses_central_manager(self) -> None:
        args = argparse.Namespace(
            kokoro_model_path=None,
            supertonic_model_path=None,
            confirm_model_download=True,
        )
        resolved = [None, "C:/models/supertonic"]
        with (
            patch.object(
                voice_audio,
                "_managed_model_path",
                side_effect=resolved,
            ),
            patch.object(
                voice_audio.model_manager,
                "plan_document",
                return_value={"models": [{"key": "supertonic-3"}]},
            ),
            patch.object(
                voice_audio.model_manager,
                "apply_features",
            ) as apply_features,
        ):
            _kokoro, supertonic = voice_audio._ensure_routed_fast_provider(
                args,
                language="de",
                provider="supertonic",
            )
        self.assertEqual(supertonic, "C:/models/supertonic")
        apply_features.assert_called_once()

    def test_rejected_fast_provider_download_does_not_create_output_directory(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "not-created" / "voice.wav"
            args = voice_audio.build_parser().parse_args(
                [
                    "generate",
                    "--quality",
                    "fast",
                    "--language",
                    "de",
                    "--text",
                    "Hallo Welt.",
                    "--output",
                    str(output),
                ]
            )
            with (
                patch.object(
                    voice_audio.fast_tts,
                    "ensure_fasttext_model",
                    return_value=Path("lid.176.ftz"),
                ),
                patch.object(
                    voice_audio,
                    "_ensure_routed_fast_provider",
                    side_effect=voice_audio.VoiceAudioError(
                        "download confirmation required"
                    ),
                ),
            ):
                with self.assertRaisesRegex(
                    voice_audio.VoiceAudioError,
                    "confirmation required",
                ):
                    voice_audio._cmd_generate_fast(args)

            self.assertFalse(output.parent.exists())


class SegmentationTests(unittest.TestCase):
    def test_segmentation_preserves_non_whitespace_text(self) -> None:
        text = (
            "This is the first sentence. This is a second sentence with more "
            "words. This is the final sentence."
        )
        segments = voice_audio.segment_text(
            text,
            target_seconds=4,
            min_seconds=1,
            max_seconds=6,
        )
        reconstructed = " ".join(segment.text for segment in segments)
        self.assertEqual(" ".join(reconstructed.split()), " ".join(text.split()))


class GoodDoctorTests(unittest.TestCase):
    def test_missing_pinned_qwen_package_keeps_doctor_incomplete(self) -> None:
        args = argparse.Namespace(
            profile="profile.json",
            distribution="private",
            allow_long_reference_experiment=False,
            whisper_model_path="whisper",
            no_require_whisper=False,
            device="cuda:0",
        )
        profile = {
            "reference_audio": Path("voice.wav"),
            "reference_audio_sha256": "a" * 64,
            "model_path": Path("model"),
            "consent_record": Path("consent.json"),
            "path": Path("profile.json"),
            "sha256": "b" * 64,
            "document": {"profile_id": "voice"},
            "language": "de",
            "voice_origin": {"kind": "authorized_recording"},
        }
        fake_torch = types.ModuleType("torch")
        fake_qwen = types.ModuleType("qwen_tts")
        with (
            patch.object(voice_audio, "load_profile", return_value=profile),
            patch.object(
                voice_audio.core,
                "_inspect_reference_audio",
                return_value=(object(), 24000, {"duration_seconds": 12.0}),
            ),
            patch.object(
                voice_audio.core,
                "_qwen_reference_length_policy",
                return_value={},
            ),
            patch.object(voice_audio.core, "_validate_model_config", return_value={}),
            patch.object(voice_audio.core, "_validate_consent", return_value={}),
            patch.object(
                voice_audio,
                "_resolve_whisper_snapshot",
                return_value=Path("whisper"),
            ),
            patch.object(voice_audio.core, "_package_version", return_value=None),
            patch.object(voice_audio.core, "_validate_device"),
            patch.object(voice_audio.core, "_torch_runtime", return_value={}),
            patch.object(voice_audio.core, "_preflight_document", return_value={}),
            patch.dict(
                sys.modules,
                {"torch": fake_torch, "qwen_tts": fake_qwen},
            ),
            patch("builtins.print"),
        ):
            self.assertEqual(voice_audio._cmd_doctor_good(args), 2)


if __name__ == "__main__":
    unittest.main()
