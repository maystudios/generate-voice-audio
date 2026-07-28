from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skill" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import direct_tts as core
import generate_voice_audio as voice_audio
import qwen_voice_setup as setup


def write_silent_pcm_with_tone(path: Path, seconds: int = 3) -> None:
    sample_rate = 24000
    frames = np.zeros(sample_rate * seconds, dtype="<i2")
    frames[100:500] = 1000
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(frames.tobytes())


def write_model_config(path: Path, model_type: str) -> None:
    path.mkdir(parents=True)
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_tts",
                "tts_model_type": model_type,
                "tts_model_size": "1b7",
                "talker_config": {"position_id_per_seconds": 13},
            }
        ),
        encoding="utf-8",
    )


class FakeVoiceDesignModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate_voice_design(self, **kwargs: object) -> tuple[list[np.ndarray], int]:
        self.calls.append(kwargs)
        return [np.full(24000, 0.1, dtype=np.float32)], 24000


class VoiceDesignDispatchTests(unittest.TestCase):
    def test_dispatch_passes_exact_description_text_and_language(self) -> None:
        model = FakeVoiceDesignModel()
        args = argparse.Namespace(
            language="de",
            max_new_tokens=None,
            top_k=50,
            top_p=1.0,
            temperature=0.9,
            repetition_penalty=1.05,
            subtalker_top_k=50,
            subtalker_top_p=1.0,
            subtalker_temperature=0.9,
        )
        with patch.object(core, "_seed_everything"):
            waveform, sample_rate, report = setup._generate_voice_design_candidate(
                args,
                model=model,
                preview_text="Ein genauer Testsatz.",
                description="A calm adult male German narrator.",
                seed=421337,
                frames_per_second=13.0,
                torch=object(),
                np=np,
            )

        self.assertEqual(sample_rate, 24000)
        self.assertEqual(waveform.shape, (24000,))
        self.assertEqual(report["seed"], 421337)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(model.calls[0]["text"], "Ein genauer Testsatz.")
        self.assertEqual(
            model.calls[0]["instruct"],
            "A calm adult male German narrator.",
        )
        self.assertEqual(model.calls[0]["language"], "German")
        self.assertIs(model.calls[0]["non_streaming_mode"], True)

    def test_model_validator_distinguishes_base_and_voice_design(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            design = root / "design"
            write_model_config(design, "voice_design")
            core._validate_model_config(
                design,
                "qwen",
                qwen_model_type="voice_design",
            )
            with self.assertRaises(core.DirectTTSError):
                core._validate_model_config(
                    design,
                    "qwen",
                    qwen_model_type="base",
                )


class QwenProfileCreationTests(unittest.TestCase):
    def test_designed_reference_creates_backward_compatible_base_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "designed.wav"
            transcript = root / "designed.txt"
            report = root / "designed.design.json"
            base_model = root / "base"
            profile = root / "profile.json"
            consent = root / "consent.json"
            write_silent_pcm_with_tone(reference)
            transcript.write_text("Dies ist der genaue Referenztext.\n", encoding="utf-8")
            write_model_config(base_model, "base")
            description = setup.DEFAULT_GERMAN_VOICE_DESCRIPTION
            report.write_text(
                json.dumps(
                    {
                        "mode": "qwen_voice_design_reference_candidates",
                        "model_id": setup.VOICE_DESIGN_MODEL_ID,
                        "model": {
                            "path": str(root / "voice-design"),
                        },
                        "voice_description": {
                            "text": description,
                            "identifiable_person_imitation_requested": False,
                            "user_confirmed_no_identifiable_imitation": True,
                        },
                        "preview_text": {
                            "text": "Dies ist der genaue Referenztext.",
                            "transcript_file": {
                                "path": str(transcript),
                                "sha256": core._sha256_file(transcript),
                            },
                        },
                        "candidates": [
                            {
                                "index": 1,
                                "seed": 421337,
                                "output": {
                                    "path": str(reference),
                                    "sha256": core._sha256_file(reference),
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            args = argparse.Namespace(
                profile_id="german-narrator",
                reference_audio=str(reference),
                reference_text=None,
                reference_text_file=str(transcript),
                allow_long_reference_experiment=False,
                base_model_path=str(base_model),
                profile_output=str(profile),
                consent_output=str(consent),
                source_kind="qwen_voice_design",
                confirm_rights=False,
                authorization=None,
                confirm_no_identifiable_imitation=True,
                design_report=str(report),
                allow_public=False,
                allow_commercial=False,
                label="German narrator",
                language="de",
                seed=421337,
                force=False,
                set_default=False,
            )
            with patch("builtins.print"):
                result = setup.cmd_create_qwen_profile(args)

            self.assertEqual(result, 0)
            profile_document = json.loads(profile.read_text(encoding="utf-8"))
            consent_document = json.loads(consent.read_text(encoding="utf-8"))
            self.assertEqual(profile_document["model_id"], setup.BASE_MODEL_ID)
            self.assertEqual(
                profile_document["voice_origin"]["kind"],
                "qwen_voice_design",
            )
            self.assertEqual(
                consent_document["reference_audio_sha256"],
                core._sha256_file(reference),
            )
            loaded = voice_audio.load_profile(profile, distribution="private")
            self.assertEqual(loaded["voice_origin"]["kind"], "qwen_voice_design")

            dangerous_args = argparse.Namespace(**vars(args))
            dangerous_args.profile_id = "unsafe-output"
            dangerous_args.profile_output = str(
                root / "voice-design" / "config.json"
            )
            dangerous_args.consent_output = str(root / "unsafe-consent.json")
            dangerous_args.force = True
            with self.assertRaises(core.DirectTTSError):
                setup.cmd_create_qwen_profile(dangerous_args)

    def test_designed_reference_rejects_a_different_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "designed.wav"
            transcript = root / "designed.txt"
            report = root / "designed.design.json"
            write_silent_pcm_with_tone(reference)
            transcript.write_text("A different transcript.\n", encoding="utf-8")
            report.write_text(
                json.dumps(
                    {
                        "mode": "qwen_voice_design_reference_candidates",
                        "model_id": setup.VOICE_DESIGN_MODEL_ID,
                        "model": {
                            "path": str(root / "voice-design"),
                        },
                        "voice_description": {
                            "text": setup.DEFAULT_GERMAN_VOICE_DESCRIPTION,
                            "identifiable_person_imitation_requested": False,
                            "user_confirmed_no_identifiable_imitation": True,
                        },
                        "preview_text": {
                            "text": "The generated preview transcript.",
                            "transcript_file": {
                                "path": str(transcript),
                                "sha256": core._sha256_file(transcript),
                            },
                        },
                        "candidates": [
                            {
                                "index": 1,
                                "seed": 421337,
                                "output": {
                                    "sha256": core._sha256_file(reference),
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(core.DirectTTSError):
                setup._load_design_origin(
                    report,
                    core._sha256_file(reference),
                    reference_text="A different transcript.",
                    reference_text_path=transcript,
                )

    def test_authorized_recording_needs_explicit_rights_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            transcript = root / "voice.txt"
            base_model = root / "base"
            write_silent_pcm_with_tone(reference)
            transcript.write_text("Reference text.\n", encoding="utf-8")
            write_model_config(base_model, "base")
            args = argparse.Namespace(
                profile_id="authorized-voice",
                reference_audio=str(reference),
                reference_text=None,
                reference_text_file=str(transcript),
                allow_long_reference_experiment=False,
                base_model_path=str(base_model),
                profile_output=str(root / "profile.json"),
                consent_output=str(root / "consent.json"),
                source_kind="authorized_recording",
                confirm_rights=False,
                authorization="The performer gave explicit permission.",
                confirm_no_identifiable_imitation=False,
                design_report=None,
                allow_public=False,
                allow_commercial=False,
                label=None,
                language="en",
                seed=421337,
                force=False,
                set_default=False,
            )
            with self.assertRaises(core.DirectTTSError):
                setup.cmd_create_qwen_profile(args)

    def test_set_default_preflights_runtime_before_writing_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            transcript = root / "voice.txt"
            base_model = root / "base"
            profile = root / "profile.json"
            consent = root / "consent.json"
            write_silent_pcm_with_tone(reference)
            transcript.write_text("Reference text.\n", encoding="utf-8")
            write_model_config(base_model, "base")
            args = argparse.Namespace(
                profile_id="authorized-voice",
                reference_audio=str(reference),
                reference_text=None,
                reference_text_file=str(transcript),
                allow_long_reference_experiment=False,
                base_model_path=str(base_model),
                profile_output=str(profile),
                consent_output=str(consent),
                source_kind="authorized_recording",
                confirm_rights=True,
                authorization="The performer gave explicit permission.",
                confirm_no_identifiable_imitation=False,
                design_report=None,
                allow_public=False,
                allow_commercial=False,
                label=None,
                language="en",
                seed=421337,
                force=False,
                set_default=True,
            )
            with patch.object(setup, "RUNTIME_CONFIG", root / "missing-runtime.json"):
                with self.assertRaises(core.DirectTTSError):
                    setup.cmd_create_qwen_profile(args)

            self.assertFalse(profile.exists())
            self.assertFalse(consent.exists())


class VoiceDesignSafetyTests(unittest.TestCase):
    def test_design_requires_non_imitation_confirmation(self) -> None:
        args = argparse.Namespace(
            candidates=1,
            confirm_no_identifiable_imitation=False,
            language="de",
        )
        with self.assertRaises(core.DirectTTSError):
            setup.cmd_design_voice(args)

    def test_force_cannot_overwrite_description_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            description = Path(directory) / "request.wav"
            description.write_text("An original German narrator.", encoding="utf-8")
            args = argparse.Namespace(
                candidates=1,
                confirm_no_identifiable_imitation=True,
                language="de",
                voice_description=None,
                voice_description_file=str(description),
                use_default_description=False,
                preview_text="Dies ist ein kurzer Test.",
                preview_text_file=None,
                output=str(description),
                report=None,
                force=True,
            )
            with self.assertRaises(core.DirectTTSError):
                setup.cmd_design_voice(args)


if __name__ == "__main__":
    unittest.main()
