# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 novesce
"""Offline regressions for the shared Tight Kick tuning and EasyEffects export."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

import blend


class TightKickTests(unittest.TestCase):
    def build(self, root, *args, compute="cpu"):
        argv = [blend.__file__, "--tight-kick", "--compute", compute, "--out", str(root), *args]
        if compute == "cuda":
            # Numerical parity alone also passes if synthesis silently runs on the CPU.
            with (patch.object(sys, "argv", argv),
                  patch.object(blend, "fftconvolve", side_effect=AssertionError("CPU convolution in CUDA build"))):
                blend.main()
        else:
            subprocess.run([sys.executable, *argv], check=True, capture_output=True, text=True)
        preset_path, = (root / "output").glob("*.json")
        config = json.loads(preset_path.read_text())["output"]
        name = config["convolver#0"]["kernel-name"]
        self.assertEqual(name, preset_path.stem)
        rate, impulse = wavfile.read(root / "irs" / (name + ".irs"))
        self.assertEqual(impulse.shape[1], 4)
        self.assertTrue(np.isfinite(impulse).all())
        return rate, impulse, config

    def test_portable_bass_and_galaxy_center(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, master, master_cfg = self.build(root / "master", "--galaxy-s26-plus")
            _, portable, cfg = self.build(root / "portable", "--universal")
            _, laptop, _ = self.build(root / "laptop", "--speakers", "laptop")
        self.assertEqual(master_cfg["plugins_order"], cfg["plugins_order"])
        for plugin in master_cfg["plugins_order"]:
            if plugin != "convolver#0":
                self.assertEqual(master_cfg[plugin], cfg[plugin])
        self.assertEqual(master_cfg["convolver#0"]["input-gain"], cfg["convolver#0"]["input-gain"])
        # Two seconds of FFT bins give a common 0.5 Hz grid. Compare the actual
        # mid and side outputs after serialization, including the center-only EQ.
        def responses(kernel):
            h = np.fft.rfft(kernel.astype(float), 2 * blend.FS, axis=0)
            return h[:, :2] + h[:, 2:], h[:, :2] - h[:, 2:]

        ref_mid, ref_side = responses(master)
        mid, side = responses(portable)
        laptop_mid, laptop_side = responses(laptop)
        bass = slice(63, 251)  # 31.5–125 Hz
        self.assertLess(np.abs(20 * np.log10(np.abs(mid[bass] / ref_mid[bass]))).max(), 0.01)
        voice = slice(1100, 12601)  # 550–6300 Hz
        for common, difference in ((mid, side), (laptop_mid, laptop_side)):
            np.testing.assert_allclose(common[voice] / difference[voice],
                                       ref_mid[voice] / ref_side[voice], atol=3e-6)
        self.assertLess(np.abs(laptop_mid[110] / mid[110]).max(), 0.1)
        self.assertGreater(np.abs(laptop_mid[250]).min(), 1.0)

    def test_rate_exports_keep_gain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, original, _ = self.build(root / "48k", "--universal")
            reference = np.fft.rfft(original.astype(float), 2 * blend.FS, axis=0)
            for rate in (44100, 96000):
                with self.subTest(rate=rate):
                    actual_rate, ir, _ = self.build(root / str(rate), "--universal", "--ir-rate", str(rate))
                    self.assertEqual(actual_rate, rate)
                    response = np.fft.rfft(ir.astype(float), 2 * rate, axis=0)
                    np.testing.assert_allclose(response[40:40001], reference[40:40001], rtol=1e-4, atol=2e-5)

    def test_failed_write_restores_existing_preset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            impulse = np.array([[1.0, 0.0, 0.0, 1.0]])
            blend.install(root, "test", impulse, [])
            ir = root / "irs" / "test.irs"
            preset = root / "output" / "test.json"
            originals = (ir.read_bytes(), preset.read_bytes())
            replace = Path.replace

            def fail_preset(source, target):
                if target == preset:
                    raise OSError("simulated preset publication failure")
                return replace(source, target)

            with patch.object(Path, "replace", fail_preset), self.assertRaises(OSError):
                blend.install(root, "test", impulse * 0.5, [])
            self.assertEqual((ir.read_bytes(), preset.read_bytes()), originals)

    def test_cuda_parity_when_available(self):
        try:
            import cupy
            cupy.fft.rfft(cupy.ones(64, dtype=cupy.float64)).get()
        except (ImportError, OSError) as error:
            self.skipTest(str(error))
        except Exception as error:
            if type(error).__module__.startswith(("cupy.", "cupy_backends.")):
                self.skipTest(str(error))
            raise
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for flag in ("--galaxy-s26-plus", "--universal"):
                with self.subTest(flag=flag):
                    _, cpu, cfg = self.build(root / flag / "cpu", flag)
                    _, gpu, gpu_cfg = self.build(root / flag / "gpu", flag, compute="cuda")
                    self.assertEqual(gpu_cfg, cfg)
                    np.testing.assert_allclose(gpu, cpu, rtol=1e-6, atol=1e-10)
                    if flag == "--galaxy-s26-plus":
                        np.testing.assert_array_equal(blend.bass_lag(gpu), blend.bass_lag(cpu))
                        # Bound both ears' output difference for any unit-peak stereo signal.
                        path_error = np.abs(gpu.astype(float) - cpu).sum(axis=0)
                        self.assertLess(np.max(path_error[:2] + path_error[2:]), 1e-6)


if __name__ == "__main__":
    unittest.main()
