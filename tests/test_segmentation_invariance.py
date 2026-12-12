"""Unit tests for scale-invariant, dimensionless 9-phase tire curing segmentation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.data.segmentation import (  # noqa: E402
    PHASE_METADATA,
    build_dynamic_grid,
    load_segmentation_config,
    segment_cycle_phases,
)


def synthesize_tire_cycle(
    cfg: Dict[str, object],
    cycle_dur_s: float = 655.0,
    p_scale: float = 1.0,
    bump_valve_scale: float = 1.0,
    zero_unload_bump: bool = False,
    include_next_tire: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a high-fidelity synthetic 1s curing curve matching physical process stages.

    Default nominal timings (for 655s standard cycle):
      - P0_Shaping:       [-45s,   0s)
      - P1_Pressurize:    [  0s,  12s)
      - P2A_HighP_Cool:   [ 12s,  97s)
      - P2B_HighP_Steady: [ 97s, 256s)
      - P3A_RampDown:     [256s, 316s)
      - P3B_MidP_Hold:    [316s, 650s)
      - P4A_Exhaust:      [650s, 684s)
      - Bump_Unload:      [684s, 691s)
      - P4B_Vacuum:       [691s, 728s) -> next tire shaping starts at 729s
    """
    grid = build_dynamic_grid(cycle_dur_s, cfg)
    n = len(grid)
    p = np.zeros(n, dtype=np.float64)
    v = np.zeros(n, dtype=np.float64)
    temp = np.full(n, 102.0, dtype=np.float64)

    p_nom_high = 16.6
    p_nom_mid = 11.95
    v_nom_shape = 75.0

    # Relative milestone anchors supporting both standard (~655s) and warmup (~755s) cycles
    t_shape_0 = -45
    t_high_0 = 12
    t_ramp_0 = 256 if cycle_dur_s <= 680.0 else 310
    t_mid_0 = t_ramp_0 + 60
    t_exh_0 = int(round(cycle_dur_s)) - 5
    t_bump_0 = t_exh_0 + 34
    t_next_0 = t_bump_0 + 45

    for idx, t in enumerate(grid):
        sec = int(t)
        if t_shape_0 <= sec < 0:
            # Low-pressure shaping
            p[idx] = 0.55
            v[idx] = v_nom_shape
            temp[idx] = 101.0 + 0.04 * (sec - t_shape_0)
        elif 0 <= sec < t_high_0:
            # Fast pressurization
            frac = sec / float(t_high_0)
            p[idx] = 0.55 + (p_nom_high - 0.55) * frac
            v[idx] = 85.0
            temp[idx] = 103.0 + 1.2 * frac
        elif t_high_0 <= sec < t_ramp_0:
            # High-pressure thermal decay (first 85s) + flat steady hold
            dt_hp = sec - t_high_0
            if dt_hp <= 85:
                p[idx] = p_nom_high - 0.04 * (dt_hp / 85.0)
            else:
                p[idx] = p_nom_high - 0.04
            v[idx] = 28.0
            temp[idx] = 104.2 + 0.015 * min(dt_hp, 200)
        elif t_ramp_0 <= sec < t_mid_0:
            # Controlled linear ramp down from high-P to mid-P
            frac = (sec - t_ramp_0) / float(t_mid_0 - t_ramp_0)
            p[idx] = (p_nom_high - 0.04) - ((p_nom_high - 0.04) - p_nom_mid) * frac
            v[idx] = 14.0
            temp[idx] = 107.2 - 0.01 * (sec - t_ramp_0)
        elif t_mid_0 <= sec < t_exh_0:
            # Mid-pressure steady hold
            p[idx] = p_nom_mid
            v[idx] = 22.0
            temp[idx] = 106.6 + 0.003 * (sec - t_mid_0)
        elif t_exh_0 <= sec < t_bump_0:
            # Primary exhaust: valve closes to 0%, pressure drops rapidly to 0 floor by +24s
            v[idx] = 0.0
            dt_exh = sec - t_exh_0
            if dt_exh < 5:
                p[idx] = p_nom_mid * (1.0 - (dt_exh + 1) / 5.0)
                if dt_exh == 4:
                    p[idx] = 0.65
            elif dt_exh < 22:
                p[idx] = max(0.0, 0.65 * (1.0 - (dt_exh - 4) / 18.0))
            else:
                p[idx] = 0.0
            temp[idx] = 107.5 - 0.05 * dt_exh
        elif t_bump_0 <= sec < t_bump_0 + 7:
            # Unload assist bump: valve opens for 3s, mini pressure bump rises & decays back to 0 at +7s
            dt_b = sec - t_bump_0
            v[idx] = (30.0 * bump_valve_scale) if dt_b < 3 else 0.0
            if zero_unload_bump:
                p[idx] = 0.0
            else:
                bump_profile = [0.06, 0.16, 0.14, 0.09, 0.04, 0.015, 0.0]
                p[idx] = bump_profile[dt_b]
            temp[idx] = 105.8
        else:
            # Vacuum & open hold, optionally followed by next tire shaping pulse
            if include_next_tire and sec >= t_next_0:
                v[idx] = v_nom_shape
                p[idx] = 0.50
                temp[idx] = 104.0
            else:
                v[idx] = 0.0
                p[idx] = 0.0
                temp[idx] = 105.8 + 0.18 * (sec - (t_bump_0 + 7))

    p = p * p_scale
    return p, v, temp, grid


class TestSegmentationInvariance(unittest.TestCase):
    """Regression suite verifying dimensionless ratio segmentation across edge conditions."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_segmentation_config(PROJECT_ROOT / "configs" / "segmentation.yaml")

    def test_pressure_scale_invariance(self) -> None:
        """Scaling pressure by 0.65x / 1.40x and unload valve by 0.30x keeps all 9 boundaries within <= 1.0s."""
        p_base, v_base, t_base, grid = synthesize_tire_cycle(self.cfg, cycle_dur_s=655.0)
        res_base = segment_cycle_phases(
            p_base, v_base, t_base, grid, cycle_dur_s=655.0, has_next_tire=True, cfg=self.cfg
        )
        self.assertIsNotNone(res_base)
        assert res_base is not None
        self.assertEqual(len(res_base.phases), 9)
        self.assertFalse(res_base.vacuum_capped_by_stop)

        # Verify P2B -> P3A corner hugs actual ramp start (~256s, well before 282s)
        p2b_seg = res_base.phase_map()["P2B_HighP_Steady"]
        self.assertGreaterEqual(p2b_seg.end_s, 250.0)
        self.assertLessEqual(p2b_seg.end_s, 265.0)

        for p_factor, v_factor in [(0.65, 0.30), (1.40, 0.30)]:
            p_s, v_s, t_s, grid_s = synthesize_tire_cycle(
                self.cfg,
                cycle_dur_s=655.0,
                p_scale=p_factor,
                bump_valve_scale=v_factor,
            )
            res_scaled = segment_cycle_phases(
                p_s, v_s, t_s, grid_s, cycle_dur_s=655.0, has_next_tire=True, cfg=self.cfg
            )
            self.assertIsNotNone(res_scaled, f"Segmentation failed for p_scale={p_factor}")
            assert res_scaled is not None
            self.assertEqual(len(res_scaled.phases), 9)

            for base_seg, scaled_seg in zip(res_base.phases, res_scaled.phases):
                self.assertEqual(base_seg.code, scaled_seg.code)
                self.assertLessEqual(
                    abs(base_seg.start_s - scaled_seg.start_s),
                    1.0,
                    f"Start mismatch on {base_seg.code}: {base_seg.start_s} vs {scaled_seg.start_s}",
                )
                self.assertLessEqual(
                    abs(base_seg.end_s - scaled_seg.end_s),
                    1.0,
                    f"End mismatch on {base_seg.code}: {base_seg.end_s} vs {scaled_seg.end_s}",
                )

    def test_severe_leak_zero_unload_bump(self) -> None:
        """Zeroed unload pressure bump still yields strictly monotonic 9 phases with bump_press_peak <= 0.01."""
        p, v, t, grid = synthesize_tire_cycle(
            self.cfg,
            cycle_dur_s=655.0,
            zero_unload_bump=True,
        )
        res = segment_cycle_phases(
            p, v, t, grid, cycle_dur_s=655.0, has_next_tire=True, cfg=self.cfg
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(len(res.phases), 9)

        # Strictly contiguous and monotonic boundaries
        for idx, seg in enumerate(res.phases):
            self.assertEqual(seg.code, PHASE_METADATA[idx][0])
            self.assertLess(seg.start_s, seg.end_s)
            if idx > 0:
                self.assertEqual(res.phases[idx - 1].end_s, seg.start_s)

        bump_seg = res.phase_map()["Bump_Unload"]
        self.assertLessEqual(bump_seg.press_max, 0.01)
        self.assertGreater(bump_seg.valve_max, 20.0)

    def test_pre_downtime_vacuum_fallback(self) -> None:
        """Missing next-tire shaping pulse caps P4B_Vacuum at configured 37s fallback and sets flag."""
        p, v, t, grid = synthesize_tire_cycle(
            self.cfg,
            cycle_dur_s=655.0,
            include_next_tire=False,
        )
        res = segment_cycle_phases(
            p, v, t, grid, cycle_dur_s=655.0, has_next_tire=False, cfg=self.cfg
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertTrue(res.vacuum_capped_by_stop)
        vac_seg = res.phase_map()["P4B_Vacuum"]
        expected_dur = float(self.cfg["phases"]["p4b_vacuum"]["downtime_fallback_duration_sec"])
        self.assertAlmostEqual(vac_seg.duration_s, expected_dur, places=1)

    def test_warmup_long_cycle_755s(self) -> None:
        """Warmup 755s elongated cycle dynamically expands grid and segments all 9 phases cleanly."""
        p, v, t, grid = synthesize_tire_cycle(
            self.cfg,
            cycle_dur_s=755.0,
            include_next_tire=True,
        )
        self.assertEqual(int(grid[0]), -90)
        self.assertEqual(int(grid[-1]), 755 + 150)

        res = segment_cycle_phases(
            p, v, t, grid, cycle_dur_s=755.0, has_next_tire=True, cfg=self.cfg
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(len(res.phases), 9)
        self.assertFalse(res.vacuum_capped_by_stop)
        for idx, seg in enumerate(res.phases):
            self.assertLess(seg.start_s, seg.end_s)
            if idx > 0:
                self.assertEqual(res.phases[idx - 1].end_s, seg.start_s)


if __name__ == "__main__":
    unittest.main()
