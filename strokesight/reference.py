"""The reference ("ideal") stroke model.

Everything the scorer compares against lives here, so coaches can tune the
model without touching the pipeline. Values come from published rowing
biomechanics; sources are listed next to each block and in docs/METHODOLOGY.md.

Sign conventions used everywhere in the package:
  * x axis runs along the erg rail, positive toward the feet / flywheel.
  * y axis is vertical, positive up.
  * Trunk angle is measured from vertical: positive = leaning forward toward
    the feet (catch), negative = leaning back (finish layback).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------
# Body segment proportions (fraction of standing height).
# Winter, D.A. "Biomechanics and Motor Control of Human Movement", 4th ed.
# --------------------------------------------------------------------------
SEGMENT_RATIOS = {
    "thigh": 0.245,      # hip -> knee
    "shank": 0.246,      # knee -> ankle
    "upper_arm": 0.186,  # shoulder -> elbow
    "forearm": 0.146,    # elbow -> wrist
    "trunk": 0.288,      # hip -> shoulder (greater trochanter -> acromion)
}

# --------------------------------------------------------------------------
# Concept2 indoor rower physical constants.
# Flywheel moment of inertia and the drag-factor definition follow Concept2's
# published drag factor formula (drag factor = k * 1e6, with k in N*m*s^2)
# and the widely used erg physics model (A. Dudhia, Oxford, "The Physics of
# Ergometers"). The sprocket radius is the effective chain-to-flywheel radius.
# --------------------------------------------------------------------------
FLYWHEEL_INERTIA = 0.1001   # kg*m^2
SPROCKET_RADIUS = 0.0175    # m
DEFAULT_DRAG_FACTOR = 120   # typical club setting is 110-130


@dataclass(frozen=True)
class Band:
    """An ideal range plus a tolerance.

    Inside [lo, hi] scores 100. Outside, the score falls smoothly and reaches
    roughly 0 at a distance of `tol` beyond the nearest edge.
    """

    lo: float
    hi: float
    tol: float
    unit: str = ""

    def score(self, value: float | None) -> float | None:
        if value is None or not np.isfinite(value):
            return None
        if self.lo <= value <= self.hi:
            return 100.0
        dist = (self.lo - value) if value < self.lo else (value - self.hi)
        # Gaussian fall-off: half a tol away ~ 54 points, a full tol ~ 8 points.
        return float(100.0 * np.exp(-2.5 * (dist / self.tol) ** 2))

    def describe(self) -> str:
        def f(v):
            return f"{v:.1f}" if abs(v - round(v)) > 0.05 else f"{v:.0f}"
        if self.unit == ":1":
            return f"{f(self.lo)} to {f(self.hi)} : 1"
        return f"{f(self.lo)} to {f(self.hi)}{self.unit}"


@dataclass(frozen=True)
class ReferenceModel:
    # ---- Force curve -----------------------------------------------------
    # Peak force position as % of the drive. Kleshnev's handle-force data put
    # elite peak force at roughly 30-45% of drive length; Concept2 describes the
    # ideal curve as one broad, smooth arch without spikes or wobbles.
    peak_position_pct: Band = Band(32, 48, 20, "%")
    # Average / peak force ratio (Kleshnev, Rowing Biomechanics Newsletter
    # 2001/12): ~44% (triangular) to ~62% (rectangular); higher is a fuller,
    # more efficient curve. 50%+ is "good", 55%+ is elite territory.
    force_ratio_pct: Band = Band(52, 68, 14, "%")
    # Catch slip: ms from catch until handle speed reaches 75% of its peak.
    catch_slip_ms: Band = Band(0, 170, 120, " ms")
    # Similarity of the normalised curve to the template (Pearson r, x100).
    curve_similarity: Band = Band(94, 100, 15, "")

    # ---- Body positions --------------------------------------------------
    # Catch: trunk ~20-30 degrees forward of vertical ("1 o'clock"), shins
    # close to vertical, full but not over-compressed.
    catch_trunk_deg: Band = Band(18, 32, 14, "°")
    catch_shin_deg: Band = Band(-6, 8, 14, "°")     # + = knees behind ankles
    # Finish: modest layback ~10-20 degrees past vertical.
    finish_trunk_deg: Band = Band(-22, -8, 14, "°")
    # Arms drawn in fully at the finish (elbow included angle).
    finish_elbow_deg: Band = Band(35, 100, 40, "°")

    # ---- Sequencing (drive) ----------------------------------------------
    # Legs -> trunk -> arms. Segment velocity peaks as % of drive time.
    legs_peak_pct: Band = Band(15, 45, 20, "%")
    trunk_peak_pct: Band = Band(40, 75, 20, "%")
    arms_peak_pct: Band = Band(65, 95, 20, "%")
    # Elbows should stay long until the legs are mostly down: seat travel
    # completed (% of slide) when the elbow first breaks below 160 degrees.
    arm_break_seat_pct: Band = Band(65, 100, 30, "%")
    # "Shooting the slide": seat travel minus shoulder travel during the
    # first 30% of the drive, as % of slide. Near 0 means the trunk holds
    # its angle and the legs move the handle.
    shoot_slide_pct: Band = Band(-100, 12, 18, "%")
    # Share of handle travel produced by each segment (on-erg data: legs
    # ~40-46%, trunk ~29-31%, arms ~23-28%; Kleshnev and Hoefsloot via
    # RowPerfect).
    legs_share_pct: Band = Band(38, 55, 14, "%")
    trunk_share_pct: Band = Band(20, 36, 14, "%")
    arms_share_pct: Band = Band(18, 32, 14, "%")

    # ---- Recovery --------------------------------------------------------
    # Hands should clear the knees before the knees rise. Seat travel (% of
    # slide) already completed when the hands pass over the knees.
    hands_clear_knees_seat_pct: Band = Band(0, 15, 25, "%")

    # ---- Consistency (coefficient of variation, %) ------------------------
    cv_stroke_length: Band = Band(0, 3, 8, "%")
    cv_drive_time: Band = Band(0, 5, 10, "%")
    cv_handle_speed: Band = Band(0, 4, 10, "%")

    def ratio_band(self, stroke_rate: float) -> Band:
        """Target recovery:drive time ratio for a given stroke rate.

        At steady state rates (<=22 spm) recovery should be about twice the
        drive. As rate rises the recovery shrinks far more than the drive, so
        the target falls to ~1.2-1.4 at race pace (~34-36 spm).
        """
        r = float(np.clip(stroke_rate, 16, 38))
        centre = np.interp(r, [16, 22, 28, 34, 38], [2.3, 2.0, 1.65, 1.35, 1.2])
        return Band(centre - 0.25, centre + 0.25, 0.7, ":1")

    # ---- Ideal force curve template ---------------------------------------
    def force_template(self, n: int = 101) -> np.ndarray:
        """Normalised (peak = 1) ideal handle force over the drive, 0..100%.

        Shape: quick, smooth loading off the catch, a single broad peak at
        ~40% of the drive and a progressive release into the finish. Built
        from a beta-like kernel and tuned to an average/peak ratio of ~0.60.
        """
        s = np.linspace(0.0, 1.0, n)
        a, b = 1.15, 1.7
        shape = (s + 0.02) ** a * (1.0 - s + 0.01) ** b
        shape /= shape.max()
        return shape

    def weights(self) -> dict[str, float]:
        return dict(SCORE_WEIGHTS)


SCORE_WEIGHTS = {
    "force_curve": 0.20,
    "sequencing": 0.25,
    "catch": 0.15,
    "finish": 0.10,
    "rhythm": 0.15,
    "consistency": 0.15,
}

IDEAL = ReferenceModel()
