"""Process-wide singletons for shadow mode (store, settings, tracker factory)."""
from __future__ import annotations

import logging

from catflap_prey_detector.classification.claude_vision.shadow import ClaudeShadowTracker, ShadowSettings
from catflap_prey_detector.classification.claude_vision.store import ShadowStore
from catflap_prey_detector.detection.config import claude_vision_config as cfg

logger = logging.getLogger(__name__)

_store: ShadowStore | None = None


def shadow_enabled() -> bool:
    return cfg.prey_backend == "claude_shadow"


def get_store() -> ShadowStore:
    global _store
    if _store is None:
        _store = ShadowStore(cfg.shadow_db)
    return _store


def settings() -> ShadowSettings:
    if not cfg.anthropic_api_key:
        raise ValueError("PREY_BACKEND=claude_shadow requires ANTHROPIC_API_KEY")
    return ShadowSettings(
        api_key=cfg.anthropic_api_key,
        models=list(cfg.models),
        model_effort=dict(cfg.model_effort),
        prices={k: tuple(v) for k, v in cfg.prices_usd_per_mtok.items()},
        max_frames_per_event=cfg.max_frames_per_event,
        daily_request_limit=cfg.daily_request_limit,
        event_timeout=cfg.event_timeout,
        ssim_threshold=cfg.ssim_threshold,
        crop_margin=cfg.crop_margin,
        crop_size=cfg.crop_size,
        jpeg_quality=cfg.jpeg_quality,
        save_unsent_frames=cfg.save_unsent_frames,
        shadow_dir=cfg.shadow_dir,
        max_tokens=cfg.max_tokens,
        request_timeout=cfg.request_timeout,
    )


def build_tracker() -> ClaudeShadowTracker:
    from catflap_prey_detector.notifications.telegram_bot import send_shadow_event

    def loop_getter():
        from catflap_prey_detector.main import MAIN_LOOP
        return MAIN_LOOP

    s = settings()
    logger.info(f"Shadow mode active: models={s.models}, max_frames_per_event={s.max_frames_per_event}, "
                f"daily_request_limit={s.daily_request_limit}")
    return ClaudeShadowTracker(s, get_store(), loop_getter, send_shadow_event)
