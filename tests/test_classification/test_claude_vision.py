"""Tests for the Claude shadow-mode backend (no camera, no network)."""
import asyncio
import io
import threading
import time
from datetime import datetime

import numpy as np
import pytest
from PIL import Image

from catflap_prey_detector.classification.claude_vision import client, imaging, shadow
from catflap_prey_detector.classification.claude_vision.store import ShadowStore

PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}


# ---------------------------------------------------------------- client helpers
def test_parse_score():
    assert client.parse_score("85") == 85
    assert client.parse_score("Score: 7") == 7
    assert client.parse_score("no number") is None
    assert client.parse_score("150") is None


def test_request_body_effort():
    body = client.build_request_body("claude-haiku-5-5", "abc", 2000, "low")
    assert body["output_config"] == {"effort": "low"}
    assert body["messages"][0]["content"][0]["source"]["data"] == "abc"
    assert "output_config" not in client.build_request_body("claude-sonnet-5-5", "abc", 2000, None)


def test_estimate_cost():
    assert client.estimate_cost(1_000_000, 0, "claude-haiku-5-5", PRICES) == pytest.approx(0.10)
    assert client.estimate_cost(0, 1_000_000, "claude-sonnet-5-5", PRICES) == pytest.approx(10.0)
    # unknown model -> most expensive known price
    assert client.estimate_cost(1_000_000, 0, "claude-x", PRICES) == pytest.approx(2.0)


# ---------------------------------------------------------------- imaging
def test_box_conversion_and_crop():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    box = imaging.yolo_box_to_frame(100, 96, 80, 192, frame.shape, (384, 640))
    assert box == pytest.approx((100, 90, 80, 180))
    crop = imaging.crop_square(frame, box, 1.4, 768)
    assert max(crop.shape[:2]) == 768


def test_jpeg_has_exif_date(tmp_path):
    ts = datetime(2026, 12, 9, 3, 14, 22, 123000)
    jpeg = imaging.encode_jpeg(np.zeros((50, 50, 3), dtype=np.uint8), ts)
    exif = Image.open(io.BytesIO(jpeg)).getexif()
    assert exif.get(imaging.EXIF_DATETIME) == "2026:12:09 03:14:22"
    assert exif.get_ifd(imaging.EXIF_IFD_POINTER)[imaging.EXIF_DATETIME_ORIGINAL] == "2026:12:09 03:14:22"
    path = imaging.frame_path(tmp_path, ts, 42, 2, sent=True)
    assert path.name == "2026-12-09_03-14-22-123_ev0042_f2.jpg"
    assert path.parent.name == "2026-12-09"


# ---------------------------------------------------------------- store
def test_store_event_flow_and_labels(tmp_path):
    st = ShadowStore(tmp_path / "s.sqlite")
    ev = st.new_event()
    f1 = st.add_frame(ev, datetime.now().isoformat(), "a.jpg", True)
    f2 = st.add_frame(ev, datetime.now().isoformat(), "b.jpg", True)
    st.add_frame(ev, datetime.now().isoformat(), "c_x.jpg", False)
    st.add_score(f1, "claude-haiku-5-5", 10, 1000, 100, 1.0, 0.001)
    st.add_score(f2, "claude-haiku-5-5", 60, 1000, 100, 1.0, 0.001)
    st.add_score(f2, "claude-sonnet-5-5", 80, 1000, 100, 1.0, 0.003)
    s = st.finish_event(ev)
    assert s["n_frames"] == 3 and s["n_sent"] == 2
    assert s["best_frame_path"] == "b.jpg"
    assert s["scores"]["claude-haiku-5-5"]["max"] == 60
    assert s["cost_usd"] == pytest.approx(0.005)
    assert st.requests_on_day() == 3
    st.set_label(ev, "prey", "Philipp")
    assert st.event_summary(ev)["label"] == "prey"
    st.set_label(ev, "not_cat", "Philipp")
    assert st.event_summary(ev)["label"] == "not_cat"
    with pytest.raises(ValueError):
        st.set_label(ev, "maybe", "x")


def test_cost_calibration(tmp_path):
    st = ShadowStore(tmp_path / "s.sqlite")
    ev = st.new_event()
    f = st.add_frame(ev, datetime.now().isoformat(), "a.jpg", True)
    st.add_score(f, "claude-sonnet-5-5", 50, 0, 0, 0, 1.00)
    assert st.month_cost()["total_usd"] == pytest.approx(1.00)
    m = st.set_calibration(1.10)  # Console says 10% more
    assert m["factor"] == pytest.approx(1.10)
    assert m["total_usd"] == pytest.approx(1.10)
    time.sleep(0.01)
    st.add_score(f, "claude-sonnet-5-5", 50, 0, 0, 0, 0.50)
    assert st.month_cost()["total_usd"] == pytest.approx(1.10 + 0.55)


# ---------------------------------------------------------------- tracker end-to-end (fake API)
def test_shadow_tracker_end_to_end(tmp_path, monkeypatch):
    calls = []

    async def fake_score(session, api_key, model, jpeg, *, max_tokens, effort, timeout_s):
        calls.append((model, effort))
        return client.ScoreResult(model=model, score=70 if "sonnet" in model else 30,
                                  input_tokens=1000, output_tokens=100, latency_s=0.01)

    monkeypatch.setattr(shadow, "score_image", fake_score)

    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    notified = []

    async def notifier(summary, image_bytes):
        notified.append((summary, image_bytes))

    settings = shadow.ShadowSettings(
        api_key="test", models=["claude-haiku-5-5", "claude-sonnet-5-5"],
        model_effort={"claude-haiku-5-5": "low"}, prices=PRICES, max_frames_per_event=2,
        event_timeout=0.5, shadow_dir=str(tmp_path / "shadow"))
    store = ShadowStore(tmp_path / "s.sqlite")
    tracker = shadow.ClaudeShadowTracker(settings, store, lambda: loop, notifier)
    tracker._session = object()  # no aiohttp needed with the fake

    rng = np.random.default_rng(0)
    for _ in range(5):  # 5 different frames, only 2 may be sent
        frame = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
        tracker.update((200, 50, 150, 200), frame, 0.52)
    tracker.update(None, frame)  # frames without cat are ignored

    deadline = time.time() + 5
    while not notified and time.time() < deadline:
        time.sleep(0.1)
    loop.call_soon_threadsafe(loop.stop)

    assert len(notified) == 1
    summary, image_bytes = notified[0]
    assert summary["n_sent"] == 2 and summary["n_frames"] == 5
    assert summary["scores"]["claude-sonnet-5-5"]["max"] == 70
    assert image_bytes and image_bytes[:2] == b"\xff\xd8"
    assert ("claude-haiku-5-5", "low") in calls and ("claude-sonnet-5-5", None) in calls
    files = sorted((tmp_path / "shadow").rglob("*.jpg"))
    assert len(files) == 5 and sum(f.name.endswith("_x.jpg") for f in files) == 3

    caption = shadow.format_event_caption(summary, settings.models, store.month_cost())
    assert "Haiku 30 · Sonnet 70" in caption and "War Beute dabei?" in caption
    assert "Katze erkannt (YOLO): 0.52" in caption
    assert summary["yolo_conf_max"] == pytest.approx(0.52)


def test_daily_limit(tmp_path, monkeypatch):
    async def fake_score(session, api_key, model, jpeg, **kw):
        return client.ScoreResult(model=model, score=10)
    monkeypatch.setattr(shadow, "score_image", fake_score)
    settings = shadow.ShadowSettings(api_key="t", models=["claude-haiku-5-5", "claude-sonnet-5-5"],
                                     model_effort={}, prices=PRICES, daily_request_limit=1,
                                     shadow_dir=str(tmp_path / "sh"))
    store = ShadowStore(tmp_path / "s.sqlite")
    loop = asyncio.new_event_loop()
    tracker = shadow.ClaudeShadowTracker(settings, store, lambda: loop, None)
    tracker.update((10, 10, 50, 50), np.zeros((360, 640, 3), dtype=np.uint8))
    ev = store.event_summary(1)
    assert ev["n_sent"] == 0 and ev["limit_reached"] == 1
    loop.close()


def test_migration_adds_yolo_conf(tmp_path):
    """A database created by the first version (without frames.yolo_conf) is upgraded."""
    import sqlite3
    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    con.executescript("CREATE TABLE frames (id INTEGER PRIMARY KEY AUTOINCREMENT, event_id INTEGER NOT NULL,"
                      " ts TEXT NOT NULL, path TEXT, sent INTEGER NOT NULL DEFAULT 0);")
    con.commit(); con.close()
    st = ShadowStore(db)
    ev = st.new_event()
    st.add_frame(ev, datetime.now().isoformat(), "a.jpg", True, 0.8)
    assert st.event_summary(ev)["yolo_conf_max"] == pytest.approx(0.8)
