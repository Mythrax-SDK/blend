from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from live_spectrogram import BAND_EDGES, NFFT, RATE, spectrum_power


def tone(frequency, amplitude=0.5):
    return amplitude * np.sin(2 * np.pi * frequency * np.arange(NFFT) / RATE)


class SpectrumTests(unittest.TestCase):
    def test_opposite_polarity_keeps_the_tone(self):
        signal = tone(1500)
        reference = spectrum_power(np.column_stack((signal, signal)))
        opposite = spectrum_power(np.column_stack((signal, -signal)))
        np.testing.assert_allclose(opposite, reference)
        self.assertAlmostEqual(10 * np.log10(opposite.max()), -6.0206, places=3)

    def test_distinct_hard_panned_tones_show_each_ears_level(self):
        left = tone(1500, 0.5)
        right = tone(6000, 0.25)
        rows = spectrum_power(np.column_stack((left, right)))
        for hz, peak_db in [(1500, -6.0206), (6000, -12.0412)]:
            band = np.searchsorted(BAND_EDGES, hz, side="right") - 1
            self.assertAlmostEqual(10 * np.log10(rows[band]), peak_db, places=3)
        np.testing.assert_allclose(rows, spectrum_power(np.column_stack((right, left))))

    def test_top_band_excludes_ultrasonic_bins(self):
        inside = tone(19921.875)
        self.assertAlmostEqual(spectrum_power(np.column_stack((inside, inside)))[-1], 0.25, places=5)
        outside = tone(22500)
        self.assertLess(spectrum_power(np.column_stack((outside, outside))).max(), 1e-12)

    @unittest.skipUnless(find_spec("matplotlib"), "headless capture check requires Matplotlib")
    def test_failed_source_lookup_or_capture_does_not_save_an_image(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = Path(directory) / "parec"
            recorder.write_text("#!/bin/sh\necho 'recorder failed' >&2\nexit 1\n")
            recorder.chmod(0o755)
            pactl = Path(directory) / "pactl"
            output = Path(directory) / "plot.png"
            command = [sys.executable, str(Path(__file__).with_name("live_spectrogram.py")),
                       "--source", "missing.monitor", "--save", str(output), "--frames", "5"]
            env = {**os.environ, "PATH": directory + os.pathsep + os.environ["PATH"],
                   "MPLCONFIGDIR": directory}
            for lookup_status in (1, 0):
                with self.subTest(lookup_status=lookup_status):
                    pactl.write_text(f"#!/bin/sh\nexit {lookup_status}\n")
                    pactl.chmod(0o755)
                    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=20)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual("recorder failed" in result.stderr, lookup_status == 0)
                    self.assertIn("missing.monitor", result.stderr)
                    self.assertFalse(output.exists())

if __name__ == "__main__":
    unittest.main()
