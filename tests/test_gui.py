"""Headless GUI acceptance tests for ShipVibroGuard 9-channel HUD interface.

Covers SPEC.md Section 6.2 (using QT_QPA_PLATFORM=offscreen):
1. ShipVibroApp initialization with 9 channels across schematic, RUL table, simulator, and 3x3 control matrix.
2. PropulsionSchematicWidget geometry & non-overlap checks at 1280x320 and 1460x340.
3. Selecting all 9 channels and rendering all 3 spectrum modes without errors.
4. Applying all presets and running voyage RUL simulation for a new system (sensor_6).
5. Exporting HTML report with all 9 systems and verifying `--smoke-test` CLI flag.
"""

import math
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QPointF, QRectF
from PyQt5.QtWidgets import QApplication, QFileDialog

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from config import SENSOR_KEYS, SYSTEM_FAULT_MODES
from main import ShipVibroApp
from schematic_widget import PropulsionSchematicWidget


def _segments_intersect(p1: QPointF, p2: QPointF, q1: QPointF, q2: QPointF) -> bool:
    def ccw(a: QPointF, b: QPointF, c: QPointF) -> float:
        return (c.y() - a.y()) * (b.x() - a.x()) - (b.y() - a.y()) * (c.x() - a.x())

    def on_seg(a: QPointF, b: QPointF, c: QPointF) -> bool:
        return (
            min(a.x(), b.x()) - 1e-6 <= c.x() <= max(a.x(), b.x()) + 1e-6
            and min(a.y(), b.y()) - 1e-6 <= c.y() <= max(a.y(), b.y()) + 1e-6
        )

    d1 = ccw(q1, q2, p1)
    d2 = ccw(q1, q2, p2)
    d3 = ccw(p1, p2, q1)
    d4 = ccw(p1, p2, q2)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    if abs(d1) < 1e-6 and on_seg(q1, q2, p1):
        return True
    if abs(d2) < 1e-6 and on_seg(q1, q2, p2):
        return True
    if abs(d3) < 1e-6 and on_seg(p1, p2, q1):
        return True
    if abs(d4) < 1e-6 and on_seg(p1, p2, q2):
        return True
    return False


def _segment_intersects_rect(p1: QPointF, p2: QPointF, rect: QRectF) -> bool:
    if rect.contains(p1) or rect.contains(p2):
        return True
    tl = rect.topLeft()
    tr = rect.topRight()
    br = rect.bottomRight()
    bl = rect.bottomLeft()
    return any(
        _segments_intersect(p1, p2, a, b)
        for a, b in ((tl, tr), (tr, br), (br, bl), (bl, tl))
    )


def _circle_intersects_rect(center: QPointF, radius: float, rect: QRectF) -> bool:
    closest_x = min(max(center.x(), rect.left()), rect.right())
    closest_y = min(max(center.y(), rect.top()), rect.bottom())
    dx = center.x() - closest_x
    dy = center.y() - closest_y
    return (dx * dx + dy * dy) < (radius * radius)


class TestShipVibroGUI(unittest.TestCase):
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

    def test_init_nine_channels_present_everywhere(self):
        self.assertEqual(set(self.win.latest_diags.keys()), set(SENSOR_KEYS))
        self.assertEqual(set(self.win.latest_preds.keys()), set(SENSOR_KEYS))
        self.assertEqual(set(self.win.schematic.sensor_states.keys()), set(SENSOR_KEYS))
        self.assertEqual(self.win.combo_trend_sensor.count(), 9)
        self.assertEqual(self.win.tbl_pred.rowCount(), 9)
        self.assertEqual(self.win.tbl_pred.columnCount(), 7)
        self.assertEqual(set(self.win.fault_combos.keys()), set(SENSOR_KEYS))
        self.assertEqual(set(self.win.name_edits.keys()), set(SENSOR_KEYS))
        self.assertEqual(self.win.combo_channel_select.count(), 9)
        self.assertIn("9 CH", self.win.timeline_bar.mode_label)

        for idx, key in enumerate(SENSOR_KEYS):
            cb = self.win.fault_combos[key]
            combo_modes = [cb.itemData(i) for i in range(cb.count())]
            self.assertEqual(combo_modes, SYSTEM_FAULT_MODES[key])
            self.assertEqual(self.win.combo_channel_select.itemData(idx), key)

    def test_schematic_geometry_no_overlaps(self):
        sch = PropulsionSchematicWidget()
        sch.update_state(750.0, 4200.0, self.win.schematic.sensor_states, selected="sensor_1")

        for width, height in ((1280, 320), (1460, 340)):
            with self.subTest(size=(width, height)):
                sch.resize(width, height)
                pixmap = sch.grab()
                self.assertFalse(pixmap.isNull())

                # 1) All 9 card rects have positive area and do not intersect pairwise
                self.assertEqual(set(sch._node_rects.keys()), set(SENSOR_KEYS))
                rects = list(sch._node_rects.items())
                for key, rect in rects:
                    self.assertGreater(rect.width(), 0.0, f"{key} rect width <= 0")
                    self.assertGreater(rect.height(), 0.0, f"{key} rect height <= 0")
                for i in range(len(rects)):
                    for j in range(i + 1, len(rects)):
                        k1, r1 = rects[i]
                        k2, r2 = rects[j]
                        self.assertFalse(
                            r1.intersects(r2),
                            f"Card rects overlap for {k1} ({r1}) and {k2} ({r2}) at {width}x{height}",
                        )

                # 2) All 9 ring centers are separated by >= 42 px
                self.assertEqual(set(sch._ring_centers.keys()), set(SENSOR_KEYS))
                centers = list(sch._ring_centers.items())
                for i in range(len(centers)):
                    for j in range(i + 1, len(centers)):
                        k1, c1 = centers[i]
                        k2, c2 = centers[j]
                        dist = math.hypot(c1.x() - c2.x(), c1.y() - c2.y())
                        self.assertGreaterEqual(
                            dist,
                            42.0,
                            f"Rings too close ({dist:.1f}px) for {k1} and {k2} at {width}x{height}",
                        )

                # 3) Horizontal leader segments do not overlap in y when overlapping in x
                self.assertEqual(set(sch._leader_segments.keys()), set(SENSOR_KEYS))
                horiz_segments = []
                for key, segs in sch._leader_segments.items():
                    for p1, p2 in segs:
                        if abs(p1.y() - p2.y()) < 0.5 and abs(p1.x() - p2.x()) > 1.0:
                            x_min, x_max = sorted((p1.x(), p2.x()))
                            horiz_segments.append((key, x_min, x_max, p1.y()))
                for i in range(len(horiz_segments)):
                    for j in range(i + 1, len(horiz_segments)):
                        k1, ax1, ax2, ay = horiz_segments[i]
                        k2, bx1, bx2, by = horiz_segments[j]
                        if k1 == k2:
                            continue
                        x_overlap = min(ax2, bx2) > max(ax1, bx1) + 0.5
                        if x_overlap:
                            self.assertGreaterEqual(
                                abs(ay - by),
                                1.5,
                                f"Horizontal leader overlap between {k1} and {k2} at y={ay:.1f}/{by:.1f}",
                            )

                # 4) Rings and leader segments do not intersect hull label rects
                self.assertGreaterEqual(len(sch._hull_label_rects), 2)
                for lrect in sch._hull_label_rects:
                    for key, center in centers:
                        self.assertFalse(
                            _circle_intersects_rect(center, 11.0, lrect),
                            f"Ring {key} intersects hull label rect {lrect} at {width}x{height}",
                        )
                    for key, segs in sch._leader_segments.items():
                        for p1, p2 in segs:
                            self.assertFalse(
                                _segment_intersects_rect(p1, p2, lrect),
                                f"Leader {key} intersects hull label rect {lrect} at {width}x{height}",
                            )

                # 5) Hit testing works on both cards and rings for all 9 channels
                for key in SENSOR_KEYS:
                    self.assertEqual(sch._hit_test(sch._node_rects[key].center()), key)
                    self.assertEqual(sch._hit_test(sch._ring_centers[key]), key)

    def test_select_all_nine_channels_and_spectrum_modes(self):
        for idx, key in enumerate(SENSOR_KEYS):
            with self.subTest(sensor_key=key):
                self.win.select_channel(key)
                self.app.processEvents()

                self.assertEqual(self.win.active_channel, key)
                self.assertEqual(self.win.combo_channel_select.currentData(), key)
                self.assertEqual(self.win.schematic.selected_sensor, key)
                self.assertEqual(self.win.combo_trend_sensor.currentData(), key)

                code = f"A{idx + 1:02d}"
                self.assertIn(code, self.win.lbl_channel_meta.text())
                self.assertIn(code, self.win.lbl_hud_stats.text())

                verdict_text = self.win.txt_verdict.toPlainText()
                diag = self.win.latest_diags[key]
                self.assertIn(diag.characteristic_label, verdict_text)
                self.assertIn(diag.iso_standard_ref, verdict_text)

                for spec_mode in (0, 1, 2):
                    self.win._set_spec_mode(spec_mode)
                    self.assertGreaterEqual(len(self.win.ax_time.lines), 1)
                    self.assertGreaterEqual(len(self.win.ax_spec.lines), 1)

    def test_presets_and_voyage_simulation_for_new_system(self):
        for preset in ("all_normal", "shaft_crisis", "mixed_faults"):
            with self.subTest(preset=preset):
                self.win.apply_preset(preset)
                self.app.processEvents()
                self.assertEqual(len(self.win.latest_diags), 9)
                if preset == "all_normal":
                    for k in SENSOR_KEYS:
                        self.assertEqual(self.win.latest_diags[k].iso_zone, "A")

        self.win.run_voyage_simulation(degrading_sensor="sensor_6")
        self.app.processEvents()

        self.assertEqual(self.win.active_channel, "sensor_6")
        self.assertEqual(self.win.stack.currentIndex(), 1)
        self.assertEqual(self.win.tbl_pred.rowCount(), 9)
        self.assertGreaterEqual(len(self.win.history["sensor_6"]), 24)
        self.assertIsNotNone(self.win.latest_preds["sensor_6"].rul_hours)

        for r in range(9):
            for c in range(7):
                item = self.win.tbl_pred.item(r, c)
                self.assertIsNotNone(item, f"Missing tbl_pred item at ({r}, {c})")
                self.assertTrue(item.text().strip())

    def test_export_html_report_contains_all_nine_systems(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_html = os.path.join(tmpdir, "report_9ch.html")
            with patch.object(QFileDialog, "getSaveFileName", return_value=(out_html, "HTML Report (*.html)")):
                self.win.export_html_report()
            self.assertTrue(os.path.exists(out_html))
            with open(out_html, "r", encoding="utf-8") as f:
                html = f.read()

        self.assertGreater(len(html), 500)
        for key in SENSOR_KEYS:
            diag = self.win.latest_diags[key]
            self.assertIn(diag.sensor_name, html)
            self.assertIn(diag.iso_standard_ref, html)

    def test_cli_smoke_test_flag_exits_zero(self):
        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        proc = subprocess.run(
            [sys.executable, os.path.join(PROJECT_DIR, "main.py"), "--smoke-test"],
            cwd=PROJECT_DIR,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}")


if __name__ == "__main__":
    unittest.main()
