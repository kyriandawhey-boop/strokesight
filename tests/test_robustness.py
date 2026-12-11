"""Robustness, capture quality and PM5 import (no video or pose model needed)."""
import json

import numpy as np
import pytest

from strokesight.degrade import SCENARIOS
from strokesight.geometry import build_body
from strokesight.pipeline import DEMO_PRESETS, Options, analyze_demo
from strokesight.pm5 import LBF_TO_N, merge_into_result, parse
from strokesight.quality import assess
from strokesight.stress import run_scenario
from strokesight.synthetic import synthetic_track

BY_NAME = {s.name: s for s in SCENARIOS}


@pytest.fixture(scope="module")
def clean():
    return run_scenario(BY_NAME["clean"])


@pytest.mark.parametrize("name", ["wrist-dropouts", "lost-frames", "ghosts", "idle-start",
                                  "facing-left", "camera-pan", "small-in-frame", "everything"])
def test_metrics_survive_detector_failures(clean, name):
    r = run_scenario(BY_NAME[name])
    assert "error" not in r, r.get("error")
    m, b = r["metrics"], clean["metrics"]
    assert m["stroke_rate"] == pytest.approx(b["stroke_rate"], abs=1.0)
    assert m["ratio"] == pytest.approx(b["ratio"], abs=0.25)
    assert m["catch_trunk_deg"] == pytest.approx(b["catch_trunk_deg"], abs=4)
    assert m["finish_trunk_deg"] == pytest.approx(b["finish_trunk_deg"], abs=4)
    # Force: within 20% of the simulator's true peak force, power within 15%.
    assert m["peak_force"] == pytest.approx(r["truth"]["peak_force"], rel=0.2)
    assert m["power_w"] == pytest.approx(r["truth"]["power_w"], rel=0.15)


def test_ghost_frames_are_rejected():
    from strokesight.degrade import apply, ghosts
    track, _ = synthetic_track(DEMO_PRESETS["good"], seconds=20)
    bad = apply(track, [lambda k, f, r: ghosts(k, f, r, rate=0.4)], seed=1)
    body = build_body(bad, rower_height_m=1.83)
    assert any("someone else" in n for n in body.calibration.notes)


def test_quality_grades_and_tips():
    from strokesight.degrade import apply, lost_frames, wrist_dropouts
    track, _ = synthetic_track(DEMO_PRESETS["good"], seconds=20)
    q = assess(track, build_body(track, 1.83), None)
    assert q["grade"] == "A" and not [i for i in q["issues"] if i["severity"] == "high"]
    bad = apply(track, [lambda k, f, r: wrist_dropouts(k, f, r, rate=2.0, max_len_s=0.8),
                        lambda k, f, r: lost_frames(k, f, r, rate=0.6)], seed=2)
    q2 = assess(bad, None, None)
    assert q2["grade"] in ("C", "D")
    assert any("Hands" in i["title"] for i in q2["issues"])
    assert all(i["fix"] for i in q2["issues"])


def test_pm5_parse_formats():
    one = parse("10, 40, 80, 100, 90, 60, 30, 5\n12 42 85 101 88 58 28 4\n")
    assert one["format"] == "force curve per line" and len(one["curves"]) == 2
    assert one["curves"][0].max() == pytest.approx(100 * LBF_TO_N)
    hdr = parse('Stroke,Force Curve\n1,"10,40,80,100,90,60,30,5"\n2,"10,41,82,99,91,61,29,6"\n', units="N")
    assert hdr["format"] == "csv with force-curve column" and hdr["curves"][1].max() == 99
    spill = parse("Force curve (lbf)\n10,40,80,100,90,60,30,5\n")
    assert len(spill["curves"]) == 1 and len(spill["curves"][0]) == 8
    c2 = parse('"Number","Time (seconds)","Distance (meters)","Pace (seconds)","Watts","Cal/Hr","Stroke Rate","Heart Rate"\n'
               '1,2.1,9.8,121.0,198,1000,26,140\n2,4.4,19.6,120.4,201,1010,27,141\n')
    assert c2["format"] == "concept2 stroke data" and c2["strokes"][1]["watts"] == 201
    with pytest.raises(ValueError):
        parse("hello\nworld\n")


def test_pm5_merge_rescores(tmp_path):
    res = analyze_demo("needs-work", tmp_path, Options(rower_height_m=1.83, render_video=False))
    s = np.linspace(0, 1, 30)
    good_curve = 400 * (s + 0.02) ** 1.1 * (1 - s + 0.01) ** 1.7
    good_curve = good_curve / good_curve.max() * 100  # lbf
    text = "\n".join(",".join(f"{v:.1f}" for v in good_curve * (1 + 0.02 * k)) for k in range(8))
    out = merge_into_result(json.loads(json.dumps(res)), parse(text))
    pm = out["pm5"]
    assert pm["strokes"] == 8 and len(pm["curve"]) == 101
    assert pm["metrics"]["peak_force"] == pytest.approx(100 * LBF_TO_N * 1.07, rel=0.05)
    assert "video_peak_error_pct" in pm
    assert out["typical"]["metrics"]["peak_position_pct"] == pm["metrics"]["peak_position_pct"]
    json.dumps(out)  # stays JSON-serialisable


def test_camera_pan_is_compensated():
    from strokesight.degrade import apply, camera_pan
    track, _ = synthetic_track(DEMO_PRESETS["good"], seconds=20)
    still = build_body(track)
    panned = build_body(apply(track, [camera_pan]))
    assert any("camera moved" in n for n in panned.calibration.notes)
    assert not any("camera moved" in n for n in still.calibration.notes)
    # Seat travel relative to the feet survives the pan (uncompensated, the
    # drift more than doubles it and halves the detected stroke rate).
    hip_still, hip_pan = still.joints["hip"][:, 0], panned.joints["hip"][:, 0]
    assert np.ptp(hip_pan) < 1.2 * np.ptp(hip_still)


def test_angled_view_is_flagged_and_capped():
    from strokesight.degrade import angled_view, apply
    track, _ = synthetic_track(DEMO_PRESETS["good"], seconds=20)
    side = build_body(track)
    assert side.calibration.view_angle_deg < 20
    q_side = assess(track, side, None)
    assert q_side["side_view"] is True

    bad = apply(track, [angled_view])
    body = build_body(bad)
    assert body.calibration.view_angle_deg > 40
    q = assess(bad, body, None)
    assert q["side_view"] is False
    assert q["grade"] in ("C", "D")
    assert q["issues"][0]["severity"] == "high"
    assert "side view" in q["issues"][0]["title"]
