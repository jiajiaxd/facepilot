"""Where mouth thresholds come from, and personal profile persistence."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from facepilot import app
from facepilot.mouth_calibration import thresholds_from


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        patcher = mock.patch.object(app, "PROFILE_DIR", self.dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def parse(self, *argv):
        return app.arguments(list(argv))

    def test_no_thresholds_means_calibrate(self):
        args, cfg = self.parse()
        self.assertTrue(args.calibrate_mouth)
        self.assertEqual(args.mouth_source, "calibration")

    def test_simulation_never_calibrates(self):
        args, _ = self.parse("--simulate")
        self.assertFalse(args.calibrate_mouth)

    def test_cli_thresholds_skip_calibration(self):
        args, cfg = self.parse("--mouth-open", "0.25", "--mouth-close", "0.1")
        self.assertFalse(args.calibrate_mouth)
        self.assertEqual((args.mouth_source, cfg.mouth_open, cfg.mouth_close), ("cli", 0.25, 0.1))

    def test_recalibrate_conflicts_with_cli_thresholds(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.parse("--mouth-open", "0.25", "--recalibrate-mouth")

    def test_new_profile_calibrates_then_saved_profile_is_reused(self):
        args, _ = self.parse("--profile", "alice")
        self.assertTrue(args.calibrate_mouth)
        thresholds, _ = thresholds_from(0.032, [0.43, 0.47, 0.32])
        app.save_profile(args.profile_path, thresholds)
        stored = json.loads((self.dir / "alice.json").read_text())
        self.assertEqual(stored["mouth_open"], thresholds.mouth_open)
        self.assertIn("calibrated_at", stored["_mouth_calibration"])

        args, cfg = self.parse("--profile", "alice")
        self.assertFalse(args.calibrate_mouth)
        self.assertEqual(args.mouth_source, "profile")
        self.assertEqual((cfg.mouth_open, cfg.mouth_close), (thresholds.mouth_open, thresholds.mouth_close))

        args, _ = self.parse("--profile", "alice", "--recalibrate-mouth")
        self.assertTrue(args.calibrate_mouth)

    def test_save_keeps_other_profile_settings(self):
        path = self.dir / "bob.json"
        path.write_text(json.dumps({"dwell_s": 1.2}))
        thresholds, _ = thresholds_from(0.03, [0.4, 0.4, 0.4])
        app.save_profile(path, thresholds)
        stored = json.loads(path.read_text())
        self.assertEqual(stored["dwell_s"], 1.2)
        args, cfg = self.parse("--profile", "bob")
        self.assertEqual(cfg.dwell_s, 1.2)

    def test_profile_name_is_restricted(self):
        for name in ("../etc", "default", "a b", ""):
            with self.subTest(name=name), self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                self.parse("--profile", name)

    def test_config_with_thresholds_counts_as_explicit(self):
        path = self.dir / "cfg.json"
        path.write_text(json.dumps({"mouth_open": 0.4, "mouth_close": 0.2, "_note": "ignored"}))
        args, cfg = self.parse("--config", str(path))
        self.assertEqual((args.mouth_source, cfg.mouth_open), ("config", 0.4))
        self.assertFalse(args.calibrate_mouth)


if __name__ == "__main__":
    unittest.main()
