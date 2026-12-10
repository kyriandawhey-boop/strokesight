"""Tests run on the synthetic rower, so they need no video or pose model."""
import numpy as np
import pytest

from strokesight.analysis import analyze_body
from strokesight.geometry import build_body
from strokesight.pipeline import DEMO_PRESETS, Options, analyze_demo
from strokesight.reference import IDEAL, Band
from strokesight.scoring import score
from strokesight.synthetic import RowerParams, synthetic_track


def run(params, **kw):
    track, world = synthetic_track(params, seconds=24, **kw)
    body = build_body(track, rower_height_m=params.height_m)
    sig, strokes, typ = analyze_body(body)
    return body, strokes, typ, score(typ)


def test_band_scoring():
    b = Band(10, 20, 5)
    assert b.score(15) == 100
    assert 50 < b.score(22.5) < 57
    assert b.score(40) < 1
    assert b.score(None) is None


def test_template_shape():
    t = IDEAL.force_template()
    assert t.max() == pytest.approx(1.0)
    assert 35 <= int(np.argmax(t)) <= 45
    assert 0.55 <= t.mean() <= 0.65


def test_calibration_recovers_camera():
    body, *_ = run(DEMO_PRESETS["good"], roll_deg=3.0, x_scale=0.9)
    cal = body.calibration
    assert cal.rail_angle_deg == pytest.approx(3.0, abs=0.7)
    assert cal.x_foreshortening == pytest.approx(0.9, abs=0.04)


def test_good_stroke_scores_high_and_metrics_are_right():
    _, strokes, typ, sc = run(DEMO_PRESETS["good"])
    m = typ["metrics"]
    assert len(strokes) >= 7
    assert m["catch_trunk_deg"] == pytest.approx(25, abs=3)
    assert m["finish_trunk_deg"] == pytest.approx(-14, abs=3)
    assert m["ratio"] == pytest.approx(2.1, abs=0.25)
    assert m["legs_peak_pct"] < m["trunk_peak_pct"] < m["arms_peak_pct"]
    assert 300 < m["peak_force"] < 600  # synthetic rower peaks at 470 N
    assert sc["overall"] >= 85


def test_faults_are_detected():
    _, _, typ, sc = run(DEMO_PRESETS["needs-work"])
    bad = {r["key"] for r in sc["metrics"] if r["status"] == "poor"}
    assert "arm_break_seat_pct" in bad          # early arm bend
    assert "catch_trunk_deg" in bad             # too upright at the catch
    assert "finish_trunk_deg" in bad            # too much layback
    assert sc["overall"] < 80
    assert sc["feedback"]["priorities"]


def test_end_to_end_demo(tmp_path):
    r = analyze_demo("good", tmp_path, Options(rower_height_m=1.83, render_video=True))
    assert (tmp_path / "result.json").exists()
    assert (tmp_path / "annotated.mp4").stat().st_size > 10_000
    assert r["score"]["overall"] is not None
    assert len(r["typical"]["force"]["curve"]) == 101
