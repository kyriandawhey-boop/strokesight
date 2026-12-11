"""API smoke test: demo job, then attach and remove PM5 data."""
import time

import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


def test_demo_then_pm5_roundtrip():
    c = TestClient(app)
    job = c.post("/api/demo", json={"preset": "good"}).json()["job_id"]
    for _ in range(300):
        st = c.get(f"/api/jobs/{job}").json()
        if st["status"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert st["status"] == "done", st.get("error")
    assert st["result"]["quality"]["grade"] in "ABCD"

    curves = "\n".join(",".join(str(v) for v in (5, 30, 70, 95, 100, 92, 70, 40, 15, 3)) for _ in range(6))
    r = c.post(f"/api/jobs/{job}/pm5", files={"file": ("pm5.csv", curves, "text/csv")}, data={"units": "lbf"})
    assert r.status_code == 200, r.text
    assert r.json()["result"]["pm5"]["strokes"] == 6
    assert "pm5" in c.get(f"/api/jobs/{job}").json()["result"]

    bad = c.post(f"/api/jobs/{job}/pm5", files={"file": ("x.csv", "nothing here", "text/csv")})
    assert bad.status_code == 400

    r = c.delete(f"/api/jobs/{job}/pm5")
    assert r.status_code == 200 and "pm5" not in r.json()["result"]
    assert c.get("/api/jobs/..%2Fetc/pm5").status_code in (404, 405)
