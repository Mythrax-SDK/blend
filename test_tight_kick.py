# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 novesce
"""Offline playback and publication regressions for native EasyEffects presets."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import blend


def eq_response(config, channel, frequencies, rate):
    """Independent RBJ/APO transfer from the JSON controls, ahead of the input trim."""
    h = np.full(len(frequencies), 10 ** (config.get("output-gain", 0.0) / 20), dtype=complex)
    for band in config[channel].values():
        kind = band["type"]
        if kind == "Off":
            continue
        if (band["mode"], band["slope"]) != ("APO (DR)", "x1"):
            raise ValueError(f"unsupported EQ mode {band}")
        s = 1j * np.tan(np.pi * frequencies / rate) / np.tan(np.pi * band["frequency"] / rate)
        q, a = band["q"], 10 ** (band["gain"] / 40)
        if kind == "Bell":
            h *= (s**2 + a * s / q + 1) / (s**2 + s / (a * q) + 1)
        elif kind == "Lo-shelf":
            h *= a * (s**2 + np.sqrt(a) * s / q + a) / (a * s**2 + np.sqrt(a) * s / q + 1)
        elif kind == "Hi-shelf":
            h *= a * (a * s**2 + np.sqrt(a) * s / q + 1) / (s**2 + np.sqrt(a) * s / q + a)
        elif kind == "Hi-pass":
            h *= s**2 / (s**2 + s / q + 1)
        else:
            raise ValueError(f"unsupported filter type {kind}")
    return h


class TightKickTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def generate(self, directory, *args):
        root = self.root / directory
        existing = {p: p.read_bytes() for p in (root / "output").glob("*.json")}
        argv = [blend.__file__, *args, "--out", str(root)]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            blend.main()
        path, = set((root / "output").glob("*.json")) - existing.keys()
        self.assertEqual({p for p in root.rglob("*") if p.is_file()}, {path, *existing})
        for previous, contents in existing.items():
            self.assertEqual(previous.read_bytes(), contents)
        self.assertFalse((root / "irs").exists())
        cfg = json.loads(path.read_text())["output"]
        self.assertEqual(set(cfg), {"plugins_order", "blocklist", *cfg["plugins_order"]})
        self.assertNotIn("convolver", json.dumps(cfg))
        self.assertNotIn("kernel-name", json.dumps(cfg))
        plugin_types = {plugin.partition("#")[0] for plugin in cfg["plugins_order"]}
        self.assertTrue({"reverb", "bass_enhancer"}.isdisjoint(plugin_types), plugin_types)
        return path.stem, cfg

    def tight_kick(self, directory, *args):
        return self.generate(directory, "--tight-kick", "--compute", "cpu", *args)

    def assert_prebuilt_matches(self, name, generated):
        prebuilt = Path(blend.__file__).parent / "presets" / f"{name}.json"
        saved = json.loads(prebuilt.read_text())["output"]
        self.assertEqual(saved["plugins_order"], generated["plugins_order"])
        self.assertEqual(saved["level_meter#0"], generated["level_meter#0"])
        saved_eq, eq = saved["midside_equalizer#0"], generated["midside_equalizer#0"]
        self.assertEqual(saved_eq["input-gain"], eq["input-gain"])
        self.assertEqual(saved_eq["output-gain"], eq["output-gain"])
        frequencies = np.geomspace(20, 20000, 1000)
        for channel in ("mid", "side"):
            stored = eq_response(saved_eq, channel, frequencies, 48000)
            actual = eq_response(eq, channel, frequencies, 48000)
            np.testing.assert_allclose(20 * np.log10(abs(stored / actual)), 0, atol=0.2)

    def test_universal_tone_and_requested_gain_at_design_rates(self):
        # Samples from the original Universal Tight Kick S26+ FIR, in dB before its input trim.
        hz = np.array([20, 32, 55, 80, 125, 160, 230, 300, 500, 1000, 1250, 2330, 4200,
                       5150, 6250, 9000, 13250, 16000, 18000, 20000])
        target_side = [7.61, 12.66, 14.56, 12.64, 5.81, 1.11, -2.59, -1.89, -0.19, 2.80,
                       2.42, 3.28, 2.84, 2.20, 3.45, 4.24, 2.33, 3.47, 3.80, 3.83]
        target_mid_lift = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1.12, 1.63, 1.21, -0.43, -0.36, 0, 0, 0, 0, 0, 0]
        for rate in blend.GRAPH_RATES:
            with self.subTest(rate=rate):
                name, cfg = self.tight_kick(str(rate), "--universal", "--ir-rate", str(rate))
                if rate != 48000:
                    self.assertIn(f"{rate} Hz", name)
                self.assertEqual(cfg["plugins_order"], ["midside_equalizer#0", "level_meter#0"])
                eq = cfg["midside_equalizer#0"]
                self.assertEqual(eq["input-gain"], -7.0)
                if rate == 48000:
                    self.assertEqual(eq["output-gain"], 0)
                    prebuilt = Path(blend.__file__).parent / "presets" / f"{name}.json"
                    self.assertEqual(cfg, json.loads(prebuilt.read_text())["output"])
                    self.assertEqual(eq["num-bands"], 12)
                    for i in range(9):
                        self.assertEqual(eq["mid"][f"band{i}"], eq["side"][f"band{i}"])
                    for i, (frequency, gain, q) in enumerate(((1250, 1.4, 1.4), (2330, 1.15, 1.3),
                                                              (4200, -0.8, 1.15)), start=9):
                        band = eq["mid"][f"band{i}"]
                        self.assertEqual((band["type"], band["frequency"], band["gain"], band["q"]),
                                         ("Bell", frequency, gain, q))
                        self.assertEqual(eq["side"][f"band{i}"]["type"], "Off")
                mid = eq_response(eq, "mid", hz, rate)
                side = eq_response(eq, "side", hz, rate)
                np.testing.assert_allclose(20 * np.log10(abs(side)), target_side, atol=1.0)
                np.testing.assert_allclose(20 * np.log10(abs(mid / side)), target_mid_lift, atol=0.45)

    def test_calibrated_universal_transient_headroom(self):
        calibration = self.root / "neutral.txt"
        calibration.write_text("Filter 1: ON PK Fc 950 Hz Gain 0 dB Q 1.3\n")
        for rate in (44100, 48000, 96000):
            with self.subTest(rate=rate):
                _, cfg = self.tight_kick(f"calibrated-{rate}", "--universal", "--eq", str(calibration),
                                         "--ir-rate", str(rate))
                self.assertNotIn("limiter#0", cfg)
                eq = cfg["midside_equalizer#0"]
                # Recover a full second of native IIR response. Each input may take either
                # polarity on every sample, so sum the absolute taps for each path to one ear.
                for playback_rate in ((rate, 192000) if rate == 48000 else (rate,)):
                    frequencies = np.fft.rfftfreq(playback_rate, 1 / playback_rate)
                    m = np.fft.irfft(eq_response(eq, "mid", frequencies, playback_rate))
                    s = np.fft.irfft(eq_response(eq, "side", frequencies, playback_rate))
                    paths = ((m + s) / 2, (m - s) / 2)
                    bound = sum(abs(path).sum() for path in paths)
                    # The symmetric 4x interpolator spans -10..10 source samples.
                    # Full convolution keeps the negative-time response of each phase.
                    taps = np.sinc(np.arange(-40, 41) / 4) * np.kaiser(81, 12)
                    taps *= 4 / taps.sum()
                    for phase in range(4):
                        phase_bound = sum(abs(np.convolve(path, taps[phase::4], mode="full")).sum()
                                          for path in paths)
                        bound = max(bound, phase_bound)
                    self.assertLessEqual(20 * np.log10(bound) + eq["input-gain"], -0.99)

    def test_universal_limiter_options_and_level(self):
        prefix = "Blend Tight Kick Galaxy S26+ Vocals"
        name, default = self.tight_kick("default", "--universal")
        named, explicit = self.tight_kick("explicit", "--hp", "none", "--no-limiter")
        limited_name, limited = self.tight_kick("limited", "--universal", "--limiter")
        alias_name, adjusted = self.tight_kick("level", "--hp", "None", "--level", "1", "--louder")
        self.assertEqual(name, f"{prefix} (Universal)")
        self.assertEqual(named, f"{prefix} (Universal, No Limiter)")
        self.assertEqual(limited_name, f"{prefix} (Universal, Limiter)")
        self.assertEqual(alias_name, name)
        self.assertEqual(default, explicit)
        self.assertNotIn("limiter#0", default)
        self.assertIn("limiter#0", limited["plugins_order"])
        self.assertFalse(limited["limiter#0"]["bypass"])
        eq = default["midside_equalizer#0"]
        expected = deepcopy(default)
        expected["midside_equalizer#0"]["input-gain"] += 2.5
        self.assertEqual(adjusted, expected)
        self.assertEqual(default["plugins_order"], [p for p in limited["plugins_order"] if p != "limiter#0"])
        self.assertEqual(limited["plugins_order"], ["midside_equalizer#0", "limiter#0", "level_meter#0"])
        self.assertEqual(default["level_meter#0"], limited["level_meter#0"])
        limited_eq = limited["midside_equalizer#0"]
        self.assertLess(limited_eq["input-gain"], eq["input-gain"])
        self.assertEqual(limited_eq["mid"], eq["mid"])
        self.assertEqual(limited_eq["side"], eq["side"])
        frequencies = np.fft.rfftfreq(48000, 1 / 48000)
        m = eq_response(limited_eq, "mid", frequencies, 48000)
        s = eq_response(limited_eq, "side", frequencies, 48000)
        sine_bound = np.max((abs(m + s) + abs(m - s)) / 2)
        self.assertLessEqual(20 * np.log10(sine_bound) + limited_eq["input-gain"],
                             limited["limiter#0"]["threshold"] + 0.01)

    def test_custom_eq_and_device_targets(self):
        eq_path = self.root / "calibration.txt"
        eq_path.write_text("Filter 1: ON PK Fc 950 Hz Gain 5 dB Q 1.3\n")
        _, custom = self.tight_kick("custom", "--eq", str(eq_path))
        _, default = self.tight_kick("uncalibrated", "--universal")
        self.assertEqual(custom["plugins_order"], default["plugins_order"])
        hz = np.array([55., 950.])
        for channel in ("mid", "side"):
            ref = eq_response(default["midside_equalizer#0"], channel, hz, 48000)
            actual = eq_response(custom["midside_equalizer#0"], channel, hz, 48000)
            difference = 20 * np.log10(abs(actual / ref))
            self.assertAlmostEqual(difference[1] - difference[0], 5, delta=1.25)
        _, other_mids = self.tight_kick("other-mids", "--universal", "--samsung-mids")
        self.assertLess(other_mids["midside_equalizer#0"]["input-gain"], -7.0)
        target_response = {}
        bass_hz = np.array([55., 125.])
        for target, flags in (("airpods", ["--galaxy-s26-plus"]), ("laptop", ["--speakers", "laptop"])):
            with self.subTest(target=target):
                _, cfg = self.tight_kick(target, *flags)
                self.assertIn("limiter#0", cfg["plugins_order"])
                self.assertEqual(cfg["multiband_compressor#1"]["band0"]["makeup"], 3.3)
                self.assertIn("level_meter#0", cfg["plugins_order"])
                target_response[target] = abs(eq_response(cfg["midside_equalizer#0"], "mid", bass_hz, 48000))
        universal_bass = abs(eq_response(default["midside_equalizer#0"], "mid", bass_hz, 48000))
        np.testing.assert_allclose(20 * np.log10(target_response["airpods"] / universal_bass), 0, atol=1)
        self.assertLess(target_response["laptop"][0], 0.15 * universal_bass[0])
        self.assertGreater(target_response["laptop"][1], 1)

    def test_airpods_max_2_uses_airpods_calibration_with_its_own_chain(self):
        first_name, first = self.tight_kick("first-gen", "--hp", "AirPods Max")
        name, second = self.tight_kick("second-gen", "--hp", "AirPods Max 2")
        self.assertNotEqual(name, first_name)
        self.assertTrue(name.endswith("Galaxy S26+ Vocals (AirPods Max 2)"), name)
        self.assertIn("multiband_compressor#1", first["plugins_order"])
        self.assertIn("limiter#0", first["plugins_order"])
        self.assertEqual(second["plugins_order"], ["midside_equalizer#0", "level_meter#0"])
        eq = second["midside_equalizer#0"]
        self.assertEqual(eq["input-gain"], -7.0)
        self.assertEqual(eq, {**first["midside_equalizer#0"], "input-gain": -7.0})
        self.assert_prebuilt_matches(name, second)

        alias, trimmed = self.tight_kick("alias", "--hp", "Apple_AirPods_Max_2", "--no-limiter", "--level", "-2")
        self.assertEqual(alias, name.replace("(AirPods Max 2)", "(AirPods Max 2, No Limiter)"))
        expected = deepcopy(second)
        expected["midside_equalizer#0"]["input-gain"] -= 2
        self.assertEqual(trimmed, expected)
        limited_name, limited = self.tight_kick("limited-max2", "--hp", "AirPods Max 2", "--limiter")
        self.assertEqual(limited_name, name.replace("(AirPods Max 2)", "(AirPods Max 2, Limiter)"))
        self.assertEqual(limited["plugins_order"], ["midside_equalizer#0", "limiter#0", "level_meter#0"])
        self.assertFalse(limited["limiter#0"]["bypass"])
        limited_eq = limited["midside_equalizer#0"]
        self.assertLess(limited_eq["input-gain"], eq["input-gain"])
        self.assertEqual(limited_eq, {**eq, "input-gain": limited_eq["input-gain"]})

    def test_universal_binaural_variant(self):
        with patch.object(blend, "index", side_effect=AssertionError("unexpected ASH index lookup")), \
             patch.object(blend, "fetch", side_effect=AssertionError("unexpected ASH filter fetch")):
            _, regular = self.tight_kick("shared", "--universal")
            _, airpods = self.tight_kick("shared", "--hp", "AirPods Max 2")
            name, binaural = self.tight_kick("shared", "--universal", "--binaural")
            alias, trimmed = self.tight_kick("alias", "--hp", "none", "--binaural", "--level", "-2")
        self.assertEqual(name, "Blend Atmos Binaural Tight Kick Galaxy S26+ Vocals (Universal)")
        self.assertEqual(alias, name)
        self.assertEqual(binaural["plugins_order"], ["midside_equalizer#0", "level_meter#0"])
        eq = binaural["midside_equalizer#0"]
        self.assertEqual(eq["input-gain"], -7.0)
        expected = deepcopy(binaural)
        expected["midside_equalizer#0"]["input-gain"] -= 2
        self.assertEqual(trimmed, expected)
        self.assert_prebuilt_matches(name, binaural)

        hz = np.array([500., 3000., 12000.])
        for channel in ("mid", "side"):
            response = eq_response(eq, channel, hz, 48000)
            regular_response = eq_response(regular["midside_equalizer#0"], channel, hz, 48000)
            self.assertGreater(np.ptp(20 * np.log10(abs(response / regular_response))), 1.0)
            # Removing the saved AirPods correction produces these changes relative
            # to 500 Hz, measured from the bundled average calibration.
            max_response = eq_response(airpods["midside_equalizer#0"], channel, hz, 48000)
            delta_db = 20 * np.log10(abs(response / max_response))
            np.testing.assert_allclose(delta_db - delta_db[0], [0, -1.78, 5.22], atol=1.0)

    def test_limiter_flags_reject_unsupported_targets_and_conflicts(self):
        other = (["--binaural"], ["--tight-kick"], ["--tight-kick", "--hp", "AirPods Max"],
                 ["--tight-kick", "--speakers", "laptop"])
        invalid = [opts + [flag] for opts in other for flag in ("--limiter", "--no-limiter")]
        for target in (["--universal"], ["--hp", "AirPods Max 2"]):
            invalid.append(["--tight-kick", *target, "--limiter", "--no-limiter"])
        for args in invalid:
            with self.subTest(args=args), redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit):
                    self.generate("invalid", *args)
                self.assertIn(args[-1], stderr.getvalue())
        self.assertFalse(any(self.root.rglob("*.json")))

    def test_dry_and_spatial_routes(self):
        _, dry = self.generate("binaural", "--binaural")
        _, laptop = self.generate("laptop-loud", "--speakers", "laptop", "--levels", "loud")
        self.assertNotIn("crossfeed#0", dry)
        # A measured front pair, delayed opposite-ear arrival, and a decaying room tail.
        front = "BRIRs/R01/BRIR_R01_C1_True_Stereo.wav"
        rears = blend.direction_paths("R01", "C1", 135)
        harman = "Additional_Filters/FIRs_Stereo/Diffuse-Field_Target_to_Harman_Target.wav"
        samples = np.zeros((9600, 4))
        samples[24, [0, 3]] = 1
        samples[48, [1, 2]] = 0.45
        rng = np.random.default_rng(0)
        samples[600:] += rng.normal(size=(9000, 4)) * (0.02 * np.exp(-np.arange(9000) / 1800))[:, None]
        measured = {front: samples, rears[0]: samples[:, :2], rears[1]: samples[:, 2:],
                    harman: np.ones((1, 1))}
        with patch.object(blend, "index", return_value=list(measured)), \
             patch.object(blend, "fetch", side_effect=lambda path: (48000, measured[path])):
            _, no_room = self.generate("no-room", "--no-room", "--hp", "none")
            _, room = self.generate("room", "--surround", "--hp", "none")
            _, dry_atmos = self.generate("atmos", "--atmos", "--room", "R01", "--hp", "none",
                                         "--space", "0", "--levels", "fidelity")
        self.assertNotIn("crossfeed#0", no_room)
        for direct in (dry, no_room, dry_atmos, laptop):
            self.assertFalse(any(plugin.startswith("delay#") for plugin in direct["plugins_order"]))
        self.assertTrue({"equalizer#0", "midside_equalizer#0"}.intersection(room))
        delays = [plugin for plugin in room["plugins_order"] if plugin.startswith("delay#")]
        self.assertGreater(len(delays), 0)
        self.assertEqual(delays, [f"delay#{i}" for i in range(len(delays))])
        for plugin in delays:
            self.assertFalse(room[plugin]["bypass"])
            self.assertGreater(room[plugin]["time-l"], 0)
            self.assertGreater(room[plugin]["time-r"], 0)

    def test_failed_write_preserves_existing_preset(self):
        effects = [("level_meter#0", {"bypass": False})]
        blend.write_preset(self.root, "test", effects)
        target = self.root / "output" / "test.json"
        original = target.read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("simulated publication failure")):
            with self.assertRaises(OSError):
                blend.write_preset(self.root, "test", [])
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list((self.root / "output").iterdir()), [target])

    def test_spatial_eq_preserves_ear_balance(self):
        matrix = np.zeros((256, 4))
        matrix[24, [0, 3]] = 1
        matrix[37, [1, 2]] = 0.35
        symmetric = dict(blend.native_filters(matrix, spatial=True))
        self.assertIn("midside_equalizer#0", symmetric)
        self.assertIn("crossfeed#0", symmetric)
        self.assertNotIn("equalizer#0", symmetric)

        # LL and RL reach the left ear, LR and RR the right ear.
        asymmetric = dict(blend.native_filters(matrix * [0.8, 1.2, 0.8, 1.2], spatial=True))
        self.assertEqual(list(asymmetric), [*symmetric, "equalizer#0"])
        hz = np.array([80., 250., 1000., 4000., 12000.])
        left = eq_response(asymmetric["equalizer#0"], "left", hz, 48000)
        right = eq_response(asymmetric["equalizer#0"], "right", hz, 48000)
        np.testing.assert_allclose(20 * np.log10(abs(right / left)), 20 * np.log10(1.2 / 0.8), atol=0.15)
        np.testing.assert_allclose((abs(left)**2 + abs(right)**2) / 2, 1, atol=0.025)


if __name__ == "__main__":
    unittest.main()
