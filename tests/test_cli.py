from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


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


if __name__ == "__main__":
    unittest.main()
