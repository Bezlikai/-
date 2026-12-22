"""Тесты двухрежимного переключения и реального контура ABB Azipod PORT/STBD (NB 512 / FAG ProCheck)."""

import math
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QApplication, QFileDialog

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from config import (
    AZIPOD_SCHEMATIC_DISPLAY_ORDER,
    AZIPOD_SENSOR_NAMES,
    AZIPOD_SYSTEM_PROFILES,
    HardwareConfig,
    SENSOR_KEYS,
    VESSEL_MODE_AZIPOD,
    VESSEL_MODE_CLASSIC,
)
from dsp_diagnostics import analyze_signal
from main import ShipVibroApp
from schematic_widget import PropulsionSchematicWidget
from simulator import (
    SimulationSettings,
    generate_sensor_signal,
    load_parquet_measurement,
    load_x5_measurement,
)
from tests.test_gui import _circle_intersects_rect, _segment_intersects_rect, _segments_intersect


class TestAzipodModeCore(unittest.TestCase):
    def setUp(self):
        self.cfg = HardwareConfig(
            vessel_mode=VESSEL_MODE_AZIPOD,
            sample_rate_hz=2560.0,
            propeller_blades=4,
            azipod_stbd_rpm=190.0,
            dg_rpm=750.0,
            zone_b_max_mms=4.95,
            zone_c_max_mms=7.1,
        )
        self.fs = 2560.0
        self.duration = 3.2
        self.t = np.linspace(0.0, self.duration, int(self.fs * self.duration), endpoint=False)

    def test_azipod_profiles_and_procheck_thresholds(self):
        self.assertTrue(self.cfg.is_azipod_mode())
        self.assertEqual(self.cfg.get_schematic_display_order(), AZIPOD_SCHEMATIC_DISPLAY_ORDER)
        self.assertEqual(set(AZIPOD_SYSTEM_PROFILES.keys()), set(SENSOR_KEYS))

        for k in SENSOR_KEYS[:8]:
            a, b, c = self.cfg.get_iso_thresholds(k)
            self.assertAlmostEqual(a, 1.8)
            self.assertAlmostEqual(b, 4.95)
            self.assertAlmostEqual(c, 7.1)
            self.assertTrue(AZIPOD_SYSTEM_PROFILES[k].system_type.startswith("azipod_"))

        self.assertAlmostEqual(self.cfg.get_channel_rpm("sensor_1", 165.0), 165.0)
        self.assertAlmostEqual(self.cfg.get_channel_rpm("sensor_5", 165.0), 190.0)
        self.assertAlmostEqual(self.cfg.get_channel_rpm("sensor_9", 165.0), 750.0)

    def test_azipod_dsp_detection_at_real_low_rpms(self):
        cases = [
            ("sensor_1", 105.0, "normal", 0.10, "normal", "A"),
            ("sensor_2", 190.0, "bearing", 0.78, "bearing", "C"),
            ("sensor_3", 250.0, "misalignment", 0.80, "misalignment", "C"),
            ("sensor_4", 210.0, "cavitation", 0.82, "cavitation", "C"),
            ("sensor_5", 190.0, "electromagnetic_2f", 0.80, "electromagnetic_2f", "C"),
            ("sensor_6", 145.0, "imbalance", 0.82, "imbalance", "C"),
            ("sensor_8", 190.0, "looseness", 0.80, "looseness", "C"),
        ]
        for idx, (key, rpm, mode, sev, expected_fault, min_zone) in enumerate(cases):
            with self.subTest(key=key, rpm=rpm, mode=mode):
                sig = generate_sensor_signal(
                    self.t, self.fs, rpm, mode, sev, key, self.cfg, rng=np.random.default_rng(700 + idx)
                )
                res = analyze_signal(sig, key, rpm, self.fs, self.cfg)
                self.assertEqual(res.fault_code, expected_fault)
                if min_zone == "A":
                    self.assertEqual(res.iso_zone, "A")
                else:
                    self.assertIn(res.iso_zone, ("C", "D"))
                self.assertIn("BFF", res.marker_freqs)
                if key != "sensor_9":
                    self.assertIn("EMF_2F", res.marker_freqs)

    def test_paired_port_stbd_parquet_and_x5_loader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sig_p1 = 0.02 * np.sin(2.0 * np.pi * 3.17 * self.t)
            sig_s2 = 0.04 * np.sin(2.0 * np.pi * 6.34 * self.t)
            p1_path = os.path.join(tmpdir, "PORT", "sensor_1", "2024", "01", "20240103_120000.parquet")
            s2_path = os.path.join(tmpdir, "STBD", "sensor_2", "2024", "01", "20240103_120000.parquet")
            os.makedirs(os.path.dirname(p1_path), exist_ok=True)
            os.makedirs(os.path.dirname(s2_path), exist_ok=True)
            pd.DataFrame({"signal": sig_p1}).to_parquet(p1_path, index=False)
            pd.DataFrame({"signal": sig_s2}).to_parquet(s2_path, index=False)

            loaded_df, fs = load_parquet_measurement(p1_path, default_rpm=190.0, cfg=self.cfg)
            self.assertAlmostEqual(fs, 2560.0)
            self.assertEqual(loaded_df["vessel_mode"].iloc[0], VESSEL_MODE_AZIPOD)
            self.assertEqual(loaded_df["sensor_1_mode"].iloc[0], "real_signal")
            self.assertEqual(loaded_df["sensor_6_mode"].iloc[0], "real_signal")
            self.assertTrue(np.allclose(loaded_df["sensor_1"].to_numpy(), sig_p1 * 9.80665))
            self.assertTrue(np.allclose(loaded_df["sensor_6"].to_numpy(), sig_s2 * 9.80665))

            x5_path = os.path.join(tmpdir, "SM_STBD_01_2024.x5")
            xml_bytes = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<tbl_signal_data>'
                '<tbl_signal_data_element sensor_id="2" measure_time="45294.5" '
                'sample_rate="2560.0" ts_nr_of_samples="8192" drehzahl="3.2">'
                '<tbl_signal_data_addch><tbl_signal_data_addch_element add_channel_id="1" avg_value="192.0"/></tbl_signal_data_addch>'
                '</tbl_signal_data_element>'
                '</tbl_signal_data>'
            ).encode("utf-8")
            with zipfile.ZipFile(x5_path, "w") as zf:
                zf.writestr("device_0/device_cfg_0/mon_cfg_1/data_0/procheck_data_signal.xml", xml_bytes)
                zf.writestr(
                    "device_0/device_cfg_0/mon_cfg_1/data_0/procheck_data_signal_timestamp.bin",
                    sig_s2.astype("<f8").tobytes(),
                )
            x5_df, x5_fs, meta = load_x5_measurement(x5_path)
            self.assertAlmostEqual(x5_fs, 2560.0)
            self.assertEqual(meta["side"], "STBD")
            self.assertAlmostEqual(meta["rpm"], 192.0)
            self.assertEqual(x5_df["sensor_6_mode"].iloc[0], "real_signal")
            self.assertTrue(np.allclose(x5_df["sensor_6"].to_numpy(), sig_s2 * 9.80665))


class TestAzipodModeGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.win = ShipVibroApp()
        self.app.processEvents()

    def tearDown(self):
        if self.win.live_timer.isActive():
            self.win.live_timer.stop()
        self.win.close()
        self.app.processEvents()

    def test_switch_to_azipod_mode_and_back(self):
        self.win.switch_vessel_mode(VESSEL_MODE_AZIPOD)
        self.app.processEvents()

        self.assertTrue(self.win.cfg.is_azipod_mode())
        self.assertTrue(self.win.btn_mode_azipod.isChecked())
        self.assertFalse(self.win.btn_mode_classic.isChecked())
        self.assertAlmostEqual(self.win.cfg.sample_rate_hz, 2560.0)
        self.assertAlmostEqual(self.win.spin_rpm.value(), 190.0)
        self.assertEqual(self.win.schematic.vessel_mode, VESSEL_MODE_AZIPOD)
        self.assertIn("АЗИПОД", self.win.timeline_bar.mode_label)
        self.assertIn("PORT", self.win.combo_channel_select.itemText(0))
        self.assertIn("STBD", self.win.combo_channel_select.itemText(4))

        for preset in ("all_normal", "shaft_crisis", "mixed_faults"):
            self.win.apply_preset(preset)
            self.app.processEvents()
            self.assertEqual(len(self.win.latest_diags), 9)

        self.win.run_voyage_simulation(degrading_sensor="sensor_2")
        self.app.processEvents()
        self.assertEqual(self.win.active_channel, "sensor_2")
        self.assertIsNotNone(self.win.latest_preds["sensor_2"].rul_hours)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_html = os.path.join(tmpdir, "azipod_report.html")
            with patch.object(QFileDialog, "getSaveFileName", return_value=(out_html, "HTML Report (*.html)")):
                self.win.export_html_report()
            with open(out_html, "r", encoding="utf-8") as f:
                html = f.read()
            self.assertIn("Азиподы PORT / STBD", html)
            self.assertIn(AZIPOD_SENSOR_NAMES["sensor_1"], html)

        self.win.switch_vessel_mode(VESSEL_MODE_CLASSIC)
        self.app.processEvents()
        self.assertFalse(self.win.cfg.is_azipod_mode())
        self.assertTrue(self.win.btn_mode_classic.isChecked())
        self.assertEqual(self.win.schematic.vessel_mode, VESSEL_MODE_CLASSIC)
        self.assertAlmostEqual(self.win.cfg.sample_rate_hz, 2000.0)

    def test_azipod_schematic_geometry_no_overlaps(self):
        self.win.switch_vessel_mode(VESSEL_MODE_AZIPOD)
        self.app.processEvents()

        sch = PropulsionSchematicWidget()
        sch.update_state(
            190.0,
            18000.0,
            self.win.schematic.sensor_states,
            selected="sensor_2",
            vessel_mode=VESSEL_MODE_AZIPOD,
        )

        for width, height in ((1000, 310), (1280, 320), (1460, 340)):
            with self.subTest(size=(width, height)):
                sch.resize(width, height)
                pixmap = sch.grab()
                self.assertFalse(pixmap.isNull())

                self.assertEqual(set(sch._node_rects.keys()), set(SENSOR_KEYS))
                rects = list(sch._node_rects.items())
                for i in range(len(rects)):
                    for j in range(i + 1, len(rects)):
                        self.assertFalse(rects[i][1].intersects(rects[j][1]))

                centers = list(sch._ring_centers.items())
                for i in range(len(centers)):
                    for j in range(i + 1, len(centers)):
                        dist = math.hypot(centers[i][1].x() - centers[j][1].x(), centers[i][1].y() - centers[j][1].y())
                        self.assertGreaterEqual(dist, 42.0)

                segs_all = [(k, p1, p2) for k, segs in sch._leader_segments.items() for p1, p2 in segs]
                for i in range(len(segs_all)):
                    k1, a1, a2 = segs_all[i]
                    for j in range(i + 1, len(segs_all)):
                        k2, b1, b2 = segs_all[j]
                        if k1 == k2:
                            continue
                        self.assertFalse(
                            _segments_intersect(a1, a2, b1, b2),
                            f"Crossing leaders {k1} and {k2} at {width}x{height}",
                        )

                for lrect in sch._hull_label_rects:
                    for key, center in centers:
                        self.assertFalse(_circle_intersects_rect(center, 11.0, lrect))
                    for key, segs in sch._leader_segments.items():
                        for p1, p2 in segs:
                            self.assertFalse(_segment_intersects_rect(p1, p2, lrect))

                for key in SENSOR_KEYS:
                    self.assertEqual(sch._hit_test(sch._node_rects[key].center()), key)
                    self.assertEqual(sch._hit_test(sch._ring_centers[key]), key)


if __name__ == "__main__":
    unittest.main()
