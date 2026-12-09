"""Shadow mode: score cat images with several Claude models, never lock the flap.

Flow per cat visit ("event"):
  1. The detection thread calls ClaudeShadowTracker.update(cat_box, frame) for every
     frame in which YOLO sees a cat. Frames without a cat are ignored.
  2. A new event starts when no cat was seen for `event_timeout` seconds.
  3. Up to `max_frames_per_event` sufficiently different frames (SSIM) are cropped
     tightly around the cat, saved (filename + EXIF carry the timestamp) and sent to
     all configured models in parallel. Other frames are saved with suffix _x only.
  4. A daily request limit protects against runaway costs.
  5. When the cat is gone and all scores are in, one Telegram message is sent with
     the best frame, the scores per model, the cost and 🐭/✅ label buttons.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from catflap_prey_detector.classification.claude_vision import imaging
from catflap_prey_detector.classification.claude_vision.client import estimate_cost, score_image
from catflap_prey_detector.classification.claude_vision.store import ShadowStore

logger = logging.getLogger(__name__)


@dataclass
class ShadowSettings:
    api_key: str
    models: list[str]
    model_effort: dict[str, str]
    prices: dict[str, tuple[float, float]]
    max_frames_per_event: int = 4
    daily_request_limit: int = 300
    event_timeout: float = 5.0
    ssim_threshold: float = 0.9
    crop_margin: float = 1.4
    crop_size: int = 768
    jpeg_quality: int = 85
    save_unsent_frames: bool = True
    shadow_dir: str = "runtime/shadow"
    max_tokens: int = 2000
    request_timeout: float = 30.0


@dataclass
class _Event:
    id: int
    last_seen: float
    frame_no: int = 0
    sent: int = 0
    last_sent_thumb: np.ndarray | None = None
    limit_reached: bool = False
    futures: list = field(default_factory=list)


class ClaudeShadowTracker:
    def __init__(self, settings: ShadowSettings, store: ShadowStore, loop_getter, notifier):
        """
        loop_getter: callable returning the main asyncio loop (or None if not ready)
        notifier:    async callable(summary: dict, image_bytes: bytes | None) that sends Telegram
        """
        self.s = settings
        self.store = store
        self._loop_getter = loop_getter
        self._notifier = notifier
        self._lock = threading.Lock()
        self._event: _Event | None = None
        self._session = None  # aiohttp session, created lazily inside the loop

    # ---------------------------------------------------------------- detection thread
    def update(self, cat_box_xywh: tuple[float, float, float, float] | None, frame: np.ndarray,
               yolo_conf: float | None = None) -> None:
        if cat_box_xywh is None:
            return
        loop = self._loop_getter()
        if loop is None:
            logger.error("Main loop not ready, skipping shadow frame")
            return
        now = time.time()
        ts = datetime.now()
        with self._lock:
            ev = self._event
            if ev is None or now - ev.last_seen > self.s.event_timeout:
                ev = _Event(id=self.store.new_event(ts.isoformat(timespec="milliseconds")), last_seen=now)
                self._event = ev
                asyncio.run_coroutine_threadsafe(self._watch_event(ev), loop)
                logger.info(f"Shadow event {ev.id} started")
            ev.last_seen = now

            try:
                crop = imaging.crop_square(frame, cat_box_xywh, self.s.crop_margin, self.s.crop_size)
            except Exception as e:
                logger.error(f"Crop failed: {e}")
                return
            thumb = imaging.similarity_thumb(crop)

            send = ev.sent < self.s.max_frames_per_event and not imaging.is_similar(
                ev.last_sent_thumb, thumb, self.s.ssim_threshold)
            if send and self.store.requests_on_day() + len(self.s.models) > self.s.daily_request_limit:
                send = False
                if not ev.limit_reached:
                    ev.limit_reached = True
                    self.store.mark_limit_reached(ev.id)
                    logger.warning(f"Daily request limit {self.s.daily_request_limit} reached, not scoring")
            if not send and not self.s.save_unsent_frames:
                return

            ev.frame_no += 1
            try:
                jpeg = imaging.encode_jpeg(crop, ts, self.s.jpeg_quality)
                path = imaging.frame_path(self.s.shadow_dir, ts, ev.id, ev.frame_no, send)
                path.write_bytes(jpeg)
            except Exception as e:
                logger.error(f"Saving shadow frame failed: {e}")
                return
            frame_id = self.store.add_frame(ev.id, ts.isoformat(timespec="milliseconds"), str(path), send, yolo_conf)
            if send:
                ev.sent += 1
                ev.last_sent_thumb = thumb
                ev.futures.append(asyncio.run_coroutine_threadsafe(self._score_frame(frame_id, jpeg), loop))
                logger.info(f"Shadow event {ev.id}: frame {ev.frame_no} sent to {len(self.s.models)} model(s)")

    # ---------------------------------------------------------------- asyncio loop
    async def _get_session(self):
        if self._session is None or getattr(self._session, "closed", False):
            import aiohttp
            self._session = aiohttp.ClientSession()
        return self._session

    async def _score_frame(self, frame_id: int, jpeg: bytes) -> None:
        try:
            session = await self._get_session()
            results = await asyncio.gather(*[
                score_image(session, self.s.api_key, m, jpeg, max_tokens=self.s.max_tokens,
                            effort=self.s.model_effort.get(m), timeout_s=self.s.request_timeout)
                for m in self.s.models
            ])
        except Exception as e:  # never fail silently inside a fire-and-forget future
            logger.error(f"Scoring frame {frame_id} failed: {e}", exc_info=True)
            return
        for r in results:
            cost = estimate_cost(r.input_tokens, r.output_tokens, r.model, self.s.prices)
            self.store.add_score(frame_id, r.model, r.score, r.input_tokens, r.output_tokens,
                                 r.latency_s, cost, r.error)
            logger.info(f"Frame {frame_id} {r.model}: score={r.score} {r.latency_s:.2f}s ${cost:.4f}")

    async def _watch_event(self, ev: _Event) -> None:
        try:
            while time.time() - ev.last_seen <= self.s.event_timeout:
                await asyncio.sleep(0.5)
            with self._lock:
                if self._event is ev:
                    self._event = None
                futures = list(ev.futures)
            if futures:
                await asyncio.gather(*[asyncio.wrap_future(f) for f in futures], return_exceptions=True)
            summary = self.store.finish_event(ev.id)
            logger.info(f"Shadow event {ev.id} finished: {summary['scores']} cost=${summary['cost_usd']:.4f}")
            if summary["n_frames"] == 0:
                return
            image_bytes = None
            if summary.get("best_frame_path"):
                with open(summary["best_frame_path"], "rb") as fh:
                    image_bytes = fh.read()
            await self._notifier(summary, image_bytes)
        except Exception as e:
            logger.error(f"Shadow event {ev.id} watcher failed: {e}", exc_info=True)


def short_model_name(model: str) -> str:
    """'claude-sonnet-5-5' -> 'Sonnet'"""
    parts = model.split("-")
    return parts[1].capitalize() if len(parts) > 1 else model


def format_event_caption(summary: dict, models: list[str], month_cost: dict) -> str:
    """German Telegram caption for a finished event (without the label line)."""
    started = summary["started_at"].replace("T", " ")[:19]
    lines = [f"🐱 Katze {started}  (Besuch #{summary['id']}, {summary['n_sent']} von {summary['n_frames']} Bildern bewertet)"]
    score_parts = []
    for m in models:
        sc = summary["scores"].get(m)
        score_parts.append(f"{short_model_name(m)} {sc['max']}" if sc and sc["max"] is not None else f"{short_model_name(m)} –")
    lines.append("Beute-Wert (max): " + " · ".join(score_parts))
    if summary.get("yolo_conf_max") is not None:
        lo, hi = summary["yolo_conf_min"], summary["yolo_conf_max"]
        lines.append(f"Katze erkannt (YOLO): {hi:.2f}" if abs(hi - lo) < 0.005 else f"Katze erkannt (YOLO): {lo:.2f}–{hi:.2f}")
    if summary.get("limit_reached"):
        lines.append("⚠️ Tageslimit erreicht, nicht alle Bilder bewertet")
    factor = month_cost.get("factor", 1.0)
    lines.append(f"💶 Besuch ≈ ${summary['cost_usd'] * factor:.3f} · {month_cost['month']} ≈ ${month_cost['total_usd']:.2f}")
    lines.append("War Beute dabei?")
    return "\n".join(lines)


LABEL_TEXT = {"prey": "🐭 Beute", "none": "✅ nichts", "not_cat": "🚫 keine Katze"}
