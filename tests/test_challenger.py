"""Challenger regression tests for reproducible edge-case bugs in ShipVibroGuard."""

import os
import sys
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QPointF
from PyQt5.QtWidgets import QApplication

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from config import HardwareConfig, SENSOR_KEYS
from dsp_diagnostics import analyze_signal
from schematic_widget import PropulsionSchematicWidget
from simulator import generate_sensor_signal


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


class TestChallengerRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_normal_3000rpm_auxiliary_pump_and_steering_not_cavitation(self):
        """2-pole 3000 RPM pump/steering in normal Zone A must not trigger cavitation."""
        cfg = HardwareConfig()
        fs = 2000.0
        t = np.linspace(0.0, 4.0, int(fs * 4.0), endpoint=False)
        for key in ("sensor_8", "sensor_9"):
            with self.subTest(sensor_key=key):
                sig = generate_sensor_signal(
                    t, fs, 3000.0, "normal", 0.15, key, cfg, rng=np.random.default_rng(42)
                )
                res = analyze_signal(sig, key, 3000.0, fs, cfg)
                self.assertEqual(res.iso_zone, "A")
                self.assertEqual(
                    res.fault_code,
                    "normal",
                    f"{key} normal@3000rpm Zone A misclassified as {res.fault_code} "
                    f"(rms={res.rms_vel_mms:.2f}, hf_ratio={res.hf_energy_ratio:.2f})",
                )

    def test_low_rpm_imbalance_not_misclassified_as_looseness(self):
        """Clear 1X-dominant imbalance at 200 RPM on diesel engines must classify as imbalance."""
        cfg = HardwareConfig()
        fs = 2000.0
        t = np.linspace(0.0, 4.0, int(fs * 4.0), endpoint=False)
        for key in ("sensor_1", "sensor_2", "sensor_5"):
            with self.subTest(sensor_key=key):
                sig = generate_sensor_signal(
                    t, fs, 200.0, "imbalance", 0.75, key, cfg, rng=np.random.default_rng(42)
                )
                res = analyze_signal(sig, key, 200.0, fs, cfg)
                self.assertGreater(res.amp_1x, 5.0 * max(res.amp_2x, res.amp_3x, 0.1))
                self.assertEqual(
                    res.fault_code,
                    "imbalance",
                    f"{key} imbalance@200rpm got {res.fault_code} "
                    f"(1X={res.amp_1x:.2f}, 2X={res.amp_2x:.2f}, 3X={res.amp_3x:.2f})",
                )

    def test_schematic_leader_lines_do_not_cross_at_1000px_width(self):
        """At 1000x310 (minimum documented schematic width), leader segments must not cross."""
        sch = PropulsionSchematicWidget()
        states = {
            k: {"zone": "A", "vel": 0.7, "health": 98.0, "rul": None, "label": k}
            for k in SENSOR_KEYS
        }
        sch.update_state(750.0, 4200.0, states, selected="sensor_1")
        sch.resize(1000, 310)
        pixmap = sch.grab()
        self.assertFalse(pixmap.isNull())

        all_segs = [
            (k, p1, p2) for k, segs in sch._leader_segments.items() for p1, p2 in segs
        ]
        crossings = []
        for i in range(len(all_segs)):
            for j in range(i + 1, len(all_segs)):
                k1, p1, p2 = all_segs[i]
                k2, q1, q2 = all_segs[j]
                if k1 != k2 and _segments_intersect(p1, p2, q1, q2):
                    crossings.append((k1, k2))
        self.assertEqual(crossings, [], f"Leader lines crossed at 1000x310: {crossings}")


if __name__ == "__main__":
    unittest.main()
