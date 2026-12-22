"""Black-box acceptance tests for ShipVibroGuard 9-channel core modules.

Covers SPEC.md Section 6.1:
1. 9-channel completeness and 5 new marine systems in config contracts.
2. Full DSP calculation contour for all 9 systems (normal + characteristic faults).
3. Per-system ISO 20816 / GOST ISO 10816 / RMRS zone thresholds and global override.
4. RUL progression and prediction for new systems (sensor_5..sensor_9).
5. 9-channel / legacy 4-channel / 1-channel Parquet & legacy JSON config compatibility.
6. Strict vibration-only domain scope check.
"""

from dataclasses import fields
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import config
from config import (
    DEFAULT_BEARING_FACTORS,
    DEFAULT_SENSOR_NAMES,
    DEFAULT_SENSOR_SHORT,
    FAULT_MODES,
    HardwareConfig,
    SCHEMATIC_CARD_SHORT,
    SCHEMATIC_DISPLAY_ORDER,
    SENSOR_KEYS,
    SYSTEM_FAULT_MODES,
    SYSTEM_PROFILES,
)
from dsp_diagnostics import DiagnosticResult, analyze_signal
from predictor import (
    HistoryPoint,
    PredictionResult,
    compute_health_and_anomaly,
    predict_sensor_failure,
)
from simulator import (
    SimulationSettings,
    generate_frame_dataframe,
    generate_sensor_signal,
    load_parquet_measurement,
    simulate_voyage_progression,
)


class TestConfigContracts(unittest.TestCase):
    """6.1.1: 9 channels and 5 new marine systems in configuration contracts."""

    def test_nine_channels_and_profiles_complete(self):
        expected_keys = [f"sensor_{i}" for i in range(1, 10)]
        self.assertEqual(SENSOR_KEYS, expected_keys)
        self.assertEqual(len(set(SENSOR_KEYS)), 9)

        for key in expected_keys:
            with self.subTest(sensor_key=key):
                self.assertIn(key, SYSTEM_PROFILES)
                self.assertIn(key, DEFAULT_SENSOR_NAMES)
                self.assertIn(key, DEFAULT_SENSOR_SHORT)
                self.assertIn(key, SCHEMATIC_CARD_SHORT)
                self.assertIn(key, SYSTEM_FAULT_MODES)
                self.assertTrue(DEFAULT_SENSOR_NAMES[key].strip())
                self.assertTrue(DEFAULT_SENSOR_SHORT[key].strip())
                self.assertTrue(SCHEMATIC_CARD_SHORT[key].strip())

                prof = SYSTEM_PROFILES[key]
                self.assertEqual(prof.sensor_key, key)
                self.assertGreater(prof.nominal_rpm, 0.0)
                self.assertLess(prof.iso_a_max, prof.iso_b_max)
                self.assertLess(prof.iso_b_max, prof.iso_c_max)
                for factor_name in ("BPFO", "BPFI", "BSF", "FTF"):
                    self.assertIn(factor_name, prof.bearing_factors)
                    self.assertGreater(prof.bearing_factors[factor_name], 0.0)
                self.assertIn("normal", SYSTEM_FAULT_MODES[key])

    def test_system_types_and_schematic_display_order(self):
        expected_types = {
            "sensor_1": "main_engine",
            "sensor_2": "main_engine",
            "sensor_3": "shaft_line",
            "sensor_4": "propeller",
            "sensor_5": "diesel_gen",
            "sensor_6": "gearbox",
            "sensor_7": "thruster",
            "sensor_8": "pumps_compressors",
            "sensor_9": "steering_gear",
        }
        for key, sys_type in expected_types.items():
            self.assertEqual(SYSTEM_PROFILES[key].system_type, sys_type)

        self.assertEqual(len(SCHEMATIC_DISPLAY_ORDER), 9)
        self.assertEqual(set(SCHEMATIC_DISPLAY_ORDER), set(SENSOR_KEYS))
        self.assertEqual(
            SCHEMATIC_DISPLAY_ORDER,
            [
                "sensor_7",
                "sensor_5",
                "sensor_1",
                "sensor_2",
                "sensor_6",
                "sensor_8",
                "sensor_3",
                "sensor_4",
                "sensor_9",
            ],
        )

    def test_legacy_bearing_factors_and_all_fault_modes_present(self):
        legacy_keys = [
            "ГД Нос (Рамовый / опорный)",
            "ГД Корма (Маховик / опора)",
            "Валопровод (Упорный подшипник)",
            "Дейдвуд / Гребной винт",
        ]
        for lk in legacy_keys:
            self.assertIn(lk, DEFAULT_BEARING_FACTORS)

        expected_faults = {
            "normal",
            "imbalance",
            "misalignment",
            "bearing",
            "cavitation",
            "looseness",
            "cylinder_misfire",
            "gear_wear",
            "gear_tooth_crack",
            "hydraulic_pulsation",
        }
        self.assertTrue(expected_faults.issubset(set(FAULT_MODES.keys())))

    def test_channel_rpm_routing(self):
        cfg = HardwareConfig()
        main_rpm = 680.0
        for key in ("sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_6"):
            self.assertAlmostEqual(cfg.get_channel_rpm(key, main_rpm), main_rpm)
            self.assertTrue(SYSTEM_PROFILES[key].uses_main_rpm)

        expected_aux = {
            "sensor_5": cfg.dg_rpm,
            "sensor_7": cfg.thruster_rpm,
            "sensor_8": cfg.pump_rpm,
            "sensor_9": cfg.steering_rpm,
        }
        for key, expected_rpm in expected_aux.items():
            self.assertAlmostEqual(cfg.get_channel_rpm(key, main_rpm), expected_rpm)
            self.assertFalse(SYSTEM_PROFILES[key].uses_main_rpm)


class TestDSPCalculationContour(unittest.TestCase):
    """6.1.2: Full calculation contour for all 9 channels (normal & characteristic faults)."""

    def setUp(self):
        self.cfg = HardwareConfig()
        self.fs = float(self.cfg.sample_rate_hz)
        self.duration = 4.0
        self.t = np.linspace(0.0, self.duration, int(self.fs * self.duration), endpoint=False)

    def test_all_nine_systems_normal_mode(self):
        for idx, key in enumerate(SENSOR_KEYS):
            with self.subTest(sensor_key=key):
                rpm = self.cfg.get_channel_rpm(key, 750.0)
                rng = np.random.default_rng(100 + idx)
                sig = generate_sensor_signal(
                    self.t, self.fs, rpm, "normal", 0.10, key, self.cfg, rng=rng
                )
                res = analyze_signal(sig, key, rpm, self.fs, self.cfg)
                self.assertIsInstance(res, DiagnosticResult)
                self.assertEqual(res.iso_zone, "A")
                self.assertEqual(res.fault_code, "normal")
                self.assertGreater(res.rms_vel_mms, 0.0)
                self.assertLessEqual(res.rms_vel_mms, self.cfg.get_iso_thresholds(key)[0])
                self.assertGreater(len(res.freqs), 10)
                self.assertGreater(len(res.amps_vel), 10)
                self.assertGreater(len(res.env_amps), 10)
                for marker in ("1X", "2X", "BPFO", "BPFI"):
                    self.assertIn(marker, res.marker_freqs)

    def test_characteristic_faults_across_all_nine_systems(self):
        cases = [
            ("sensor_1", "imbalance", 0.80, ("FIRING",)),
            ("sensor_2", "misalignment", 0.80, ("FIRING",)),
            ("sensor_3", "bearing", 0.80, ("BFF",)),
            ("sensor_4", "cavitation", 0.82, ("BFF",)),
            ("sensor_5", "cylinder_misfire", 0.80, ("FIRING", "0.5X", "EMF_2F")),
            ("sensor_6", "gear_wear", 0.80, ("GMF", "1X_OUT")),
            ("sensor_6", "gear_tooth_crack", 0.80, ("GMF", "1X_OUT")),
            ("sensor_7", "cavitation", 0.82, ("BFF", "GMF")),
            ("sensor_7", "bearing", 0.80, ("BFF", "GMF")),
            ("sensor_8", "hydraulic_pulsation", 0.80, ("VPF",)),
            ("sensor_9", "hydraulic_pulsation", 0.80, ("PPF",)),
        ]
        for idx, (key, fault_mode, severity, expected_markers) in enumerate(cases):
            with self.subTest(sensor_key=key, fault_mode=fault_mode):
                rpm = self.cfg.get_channel_rpm(key, 750.0)
                rng = np.random.default_rng(500 + idx)
                sig = generate_sensor_signal(
                    self.t, self.fs, rpm, fault_mode, severity, key, self.cfg, rng=rng
                )
                res = analyze_signal(sig, key, rpm, self.fs, self.cfg)
                self.assertEqual(res.fault_code, fault_mode)
                self.assertIn(res.iso_zone, ("C", "D"))
                self.assertGreater(float(np.max(res.amps_vel)), 0.0)
                self.assertGreater(float(np.max(res.env_amps)), 0.0)
                self.assertEqual(res.system_type, SYSTEM_PROFILES[key].system_type)
                self.assertEqual(
                    res.characteristic_label, SYSTEM_PROFILES[key].characteristic_label
                )
                self.assertGreater(res.characteristic_freq_hz, 0.0)
                for marker in ("1X", "2X", "BPFO", "BPFI") + expected_markers:
                    self.assertIn(marker, res.marker_freqs)
                    self.assertGreater(res.marker_freqs[marker], 0.0)

    def test_envelope_safe_at_low_sample_rate(self):
        # Verify _compute_envelope / analyze_signal does not crash on low fs
        fs_low = 400.0
        t_low = np.linspace(0.0, 2.0, int(fs_low * 2.0), endpoint=False)
        sig = generate_sensor_signal(
            t_low, fs_low, 750.0, "bearing", 0.75, "sensor_5", self.cfg, rng=np.random.default_rng(1)
        )
        res = analyze_signal(sig, "sensor_5", 750.0, fs_low, self.cfg)
        self.assertGreater(len(res.env_amps), 0)
        self.assertGreater(res.rms_vel_mms, 0.0)


class TestPerSystemISOThresholds(unittest.TestCase):
    """6.1.3: Per-system ISO 20816 / GOST ISO 10816 / RMRS thresholds."""

    def _sine_for_target_vel_rms(self, target_rms_mms: float, freq_hz: float = 25.0, fs: float = 2000.0) -> np.ndarray:
        t = np.linspace(0.0, 4.0, int(fs * 4.0), endpoint=False)
        # Compensate Hann window ENBW (~1.5x power across adjacent bins) so analyze_signal measures ~target_rms_mms
        vel_peak_mms = (target_rms_mms / np.sqrt(1.5)) * np.sqrt(2.0)
        acc_peak_ms2 = (vel_peak_mms / 1000.0) * 2.0 * np.pi * freq_hz
        return acc_peak_ms2 * np.sin(2.0 * np.pi * freq_hz * t)

    def test_3_5_mms_classifies_pump_zone_c_and_main_engine_zone_b(self):
        cfg = HardwareConfig(use_system_iso_zones=True)
        self.assertEqual(cfg.get_iso_thresholds("sensor_8"), (1.4, 2.8, 7.1))
        self.assertEqual(cfg.get_iso_thresholds("sensor_9"), (1.4, 3.5, 7.1))
        self.assertEqual(cfg.get_iso_thresholds("sensor_5"), (2.3, 4.5, 11.2))
        self.assertEqual(cfg.get_iso_thresholds("sensor_1"), (1.8, 4.5, 11.2))

        sig = self._sine_for_target_vel_rms(3.5, freq_hz=25.0, fs=cfg.sample_rate_hz)
        diag_pump = analyze_signal(sig, "sensor_8", cfg.pump_rpm, cfg.sample_rate_hz, cfg)
        diag_me = analyze_signal(sig, "sensor_1", 750.0, cfg.sample_rate_hz, cfg)

        self.assertAlmostEqual(diag_pump.rms_vel_mms, 3.5, delta=0.25)
        self.assertAlmostEqual(diag_me.rms_vel_mms, 3.5, delta=0.25)
        self.assertEqual(diag_pump.iso_zone, "C")
        self.assertEqual(diag_me.iso_zone, "B")
        self.assertEqual(diag_pump.iso_zone_thresholds, (1.4, 2.8, 7.1))
        self.assertEqual(diag_me.iso_zone_thresholds, (1.8, 4.5, 11.2))

    def test_global_iso_override_when_use_system_iso_zones_false(self):
        cfg = HardwareConfig(use_system_iso_zones=False)
        self.assertEqual(cfg.get_iso_thresholds("sensor_8"), (1.8, 4.5, 11.2))
        self.assertEqual(cfg.get_iso_thresholds("sensor_9"), (1.8, 4.5, 11.2))

        sig = self._sine_for_target_vel_rms(3.5, freq_hz=25.0, fs=cfg.sample_rate_hz)
        diag_pump_global = analyze_signal(sig, "sensor_8", cfg.pump_rpm, cfg.sample_rate_hz, cfg)
        self.assertEqual(diag_pump_global.iso_zone, "B")


class TestRULPredictionNewSystems(unittest.TestCase):
    """6.1.4: Voyage progression and RUL prediction for sensor_5..sensor_9."""

    def test_voyage_progression_and_rul_for_all_new_systems(self):
        cfg = HardwareConfig()
        base = SimulationSettings(duration_sec=2.0)

        for key in ("sensor_5", "sensor_6", "sensor_7", "sensor_8", "sensor_9"):
            with self.subTest(sensor_key=key):
                fault = SYSTEM_PROFILES[key].default_voyage_fault
                frames = simulate_voyage_progression(
                    base,
                    cfg,
                    steps=16,
                    hours_per_step=12.0,
                    degrading_sensor=key,
                    target_fault=fault,
                    start_severity=0.06,
                    end_severity=0.88,
                )
                self.assertEqual(len(frames), 16)

                history = []
                latest_diag = None
                for step_idx, (df, s) in enumerate(frames):
                    ch_rpm = (
                        float(df[f"{key}_rpm"].iloc[0])
                        if f"{key}_rpm" in df.columns
                        else cfg.get_channel_rpm(key, s.rpm)
                    )
                    diag = analyze_signal(
                        df[key].to_numpy(), key, ch_rpm, float(cfg.sample_rate_hz), cfg
                    )
                    health, anomaly = compute_health_and_anomaly(diag, cfg)
                    history.append(
                        HistoryPoint(
                            step_idx=step_idx,
                            running_hours=s.running_hours,
                            timestamp=str(df["timestamp"].iloc[0]),
                            rms_vel_mms=diag.rms_vel_mms,
                            kurtosis_val=diag.kurtosis_val,
                            env_peak=max(diag.env_bpfo, diag.env_bpfi),
                            crest_factor=diag.crest_factor,
                            health_index=health,
                            anomaly_score=anomaly,
                        )
                    )
                    latest_diag = diag

                pred = predict_sensor_failure(key, latest_diag, history, cfg)
                self.assertIsInstance(pred, PredictionResult)
                self.assertGreater(pred.trend_slope_mms_per_100h, 0.0)
                self.assertGreater(history[-1].rms_vel_mms, history[0].rms_vel_mms)
                self.assertLess(history[-1].health_index, history[0].health_index)
                self.assertIsNotNone(pred.rul_hours)
                self.assertGreaterEqual(pred.rul_hours, 0.0)
                self.assertTrue(np.isfinite(pred.rul_hours))


class TestCompatibilityParquetAndConfig(unittest.TestCase):
    """6.1.5: 9-ch Parquet, legacy 4-ch Parquet, 1-ch Parquet, and legacy JSON config."""

    def test_nine_channel_parquet_roundtrip(self):
        cfg = HardwareConfig()
        settings = SimulationSettings(duration_sec=1.0)
        df = generate_frame_dataframe(settings, cfg, seed=12)

        for key in SENSOR_KEYS:
            self.assertIn(key, df.columns)
            self.assertIn(f"{key}_mode", df.columns)
            self.assertIn(f"{key}_rpm", df.columns)

        with tempfile.TemporaryDirectory() as tmpdir:
            pq_path = os.path.join(tmpdir, "vib_9ch.parquet")
            df.to_parquet(pq_path, engine="pyarrow", index=False)
            loaded_df, fs = load_parquet_measurement(pq_path, cfg=cfg)

        self.assertAlmostEqual(fs, cfg.sample_rate_hz, places=1)
        for key in SENSOR_KEYS:
            self.assertIn(key, loaded_df.columns)
            self.assertIn(f"{key}_mode", loaded_df.columns)
            self.assertIn(f"{key}_rpm", loaded_df.columns)
            self.assertTrue(np.allclose(loaded_df[key].to_numpy(), df[key].to_numpy()))

    def test_legacy_four_channel_parquet_migration(self):
        cfg = HardwareConfig()
        n = 500
        fs = 2000.0
        t = np.linspace(0.0, n / fs, n, endpoint=False)
        legacy_df = pd.DataFrame(
            {
                "time_sec": t,
                "sensor_1": np.sin(2.0 * np.pi * 12.5 * t),
                "sensor_2": np.sin(2.0 * np.pi * 25.0 * t),
                "sensor_3": np.zeros(n),
                "sensor_4": np.zeros(n),
                "sensor_1_mode": ["normal"] * n,
                "sensor_2_mode": ["misalignment"] * n,
                "sensor_3_mode": ["normal"] * n,
                "sensor_4_mode": ["normal"] * n,
                "rpm": [720.0] * n,
                "power_kw": [4000.0] * n,
                "running_hours": [1000.0] * n,
                "engine_room_temp": [36.0] * n,
                "sample_rate_hz": [fs] * n,
                "timestamp": ["2026-01-01 00:00:00"] * n,
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            pq_path = os.path.join(tmpdir, "legacy_4ch.parquet")
            legacy_df.to_parquet(pq_path, engine="pyarrow", index=False)
            # Test both with cfg=None (legacy signature) and with cfg
            loaded_no_cfg, fs_out = load_parquet_measurement(pq_path)
            loaded_with_cfg, _ = load_parquet_measurement(pq_path, cfg=cfg)

        self.assertAlmostEqual(fs_out, fs, places=1)
        for loaded in (loaded_no_cfg, loaded_with_cfg):
            for key in SENSOR_KEYS:
                self.assertIn(key, loaded.columns)
                self.assertIn(f"{key}_mode", loaded.columns)
                self.assertIn(f"{key}_rpm", loaded.columns)
            for new_key in ("sensor_5", "sensor_6", "sensor_7", "sensor_8", "sensor_9"):
                self.assertTrue(np.allclose(loaded[new_key].to_numpy(), 0.0))
                self.assertEqual(loaded[f"{new_key}_mode"].iloc[0], "empty")

    def test_single_channel_parquet_load(self):
        sig_g = 0.05 * np.sin(2.0 * np.pi * 50.0 * np.linspace(0.0, 1.0, 2560, endpoint=False))
        df_1ch = pd.DataFrame({"signal": sig_g})

        with tempfile.TemporaryDirectory() as tmpdir:
            ch_dir = os.path.join(tmpdir, "sensor_6")
            os.makedirs(ch_dir, exist_ok=True)
            pq_path = os.path.join(ch_dir, "real_sample.parquet")
            df_1ch.to_parquet(pq_path, engine="pyarrow", index=False)
            loaded, fs = load_parquet_measurement(pq_path)

        self.assertAlmostEqual(fs, 2560.0)
        for key in SENSOR_KEYS:
            self.assertIn(key, loaded.columns)
            self.assertIn(f"{key}_mode", loaded.columns)
            self.assertIn(f"{key}_rpm", loaded.columns)
        self.assertTrue(np.allclose(loaded["sensor_6"].to_numpy(), sig_g * 9.80665))
        self.assertEqual(loaded["sensor_6_mode"].iloc[0], "real_signal")
        self.assertEqual(loaded["sensor_1_mode"].iloc[0], "empty")

    def test_legacy_four_channel_json_config_migration(self):
        legacy_cfg = {
            "sample_rate_hz": 2000.0,
            "adc_vref": 2.5,
            "adc_gain": 1,
            "sensor_sensitivity_mv_per_g": 100.0,
            "zero_offset_v": 1.25,
            "propeller_blades": 5,
            "engine_cylinders": 6,
            "engine_strokes": 4,
            "zone_a_max_mms": 1.8,
            "zone_b_max_mms": 4.5,
            "zone_c_max_mms": 11.2,
            "sensor_names": {
                "sensor_1": "Custom ME Bow",
                "sensor_2": "Custom ME Stern",
                "sensor_3": "Custom Shaft",
                "sensor_4": "Custom SternTube",
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "ship_vibro_config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(legacy_cfg, f, ensure_ascii=False)
            loaded = HardwareConfig.load(cfg_path)

        self.assertEqual(loaded.propeller_blades, 5)
        self.assertEqual(loaded.sensor_names["sensor_1"], "Custom ME Bow")
        for new_key in ("sensor_5", "sensor_6", "sensor_7", "sensor_8", "sensor_9"):
            self.assertIn(new_key, loaded.sensor_names)
            self.assertEqual(loaded.sensor_names[new_key], DEFAULT_SENSOR_NAMES[new_key])
        self.assertTrue(loaded.use_system_iso_zones)


class TestVibrationOnlyScope(unittest.TestCase):
    """6.1.6: Strict vibration-only domain scope (no unrelated ship telemetry)."""

    def test_no_unrelated_telemetry_fields_in_core_dataclasses(self):
        forbidden_substrings = (
            "fuel",
            "oil_pressure",
            "lube",
            "exhaust",
            "gps",
            "latitude",
            "longitude",
            "heading",
            "speed_knots",
            "tank",
            "bilge",
            "ballast",
            "cargo",
            "rudder_angle",
            "coolant",
        )
        for cls in (DiagnosticResult, PredictionResult, SimulationSettings, HardwareConfig):
            field_names = [f.name.lower() for f in fields(cls)]
            for fname in field_names:
                for forbidden in forbidden_substrings:
                    self.assertNotIn(
                        forbidden,
                        fname,
                        f"Unexpected non-vibration field '{fname}' in {cls.__name__}",
                    )


if __name__ == "__main__":
    unittest.main()
