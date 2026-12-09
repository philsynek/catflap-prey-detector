"""Export shadow-mode data to CSV for evaluation.

Usage (on the Pi, in the repo):
    uv run python -m catflap_prey_detector.classification.claude_vision.export            # all
    uv run python -m catflap_prey_detector.classification.claude_vision.export 2026-12     # one month

Writes two files next to the database:
    shadow_events_<period>.csv  one row per cat visit (max score per model, label, cost)
    shadow_frames_<period>.csv  one row per scored frame and model (path, score, tokens, cost)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from catflap_prey_detector.classification.claude_vision.store import ShadowStore
from catflap_prey_detector.detection.config import claude_vision_config as cfg


def main(argv: list[str]) -> None:
    period = argv[1] if len(argv) > 1 else ""
    store = ShadowStore(cfg.shadow_db)
    out_dir = Path(cfg.shadow_db).parent
    tag = period or "all"
    models = list(cfg.models)

    events = store._all("SELECT id FROM events WHERE started_at LIKE ? ORDER BY id", (f"{period}%",))
    ev_file = out_dir / f"shadow_events_{tag}.csv"
    with open(ev_file, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["event_id", "started_at", "ended_at", "n_frames", "n_sent", "label", "labeled_by",
                    *[f"max_{m}" for m in models], *[f"avg_{m}" for m in models], "yolo_conf_min", "yolo_conf_max", "cost_usd", "best_frame"])
        for (ev_id,) in events:
            s = store.event_summary(ev_id)
            w.writerow([s["id"], s["started_at"], s["ended_at"], s["n_frames"], s["n_sent"], s["label"],
                        s["labeled_by"], *[s["scores"].get(m, {}).get("max") for m in models],
                        *[s["scores"].get(m, {}).get("avg") for m in models], s["yolo_conf_min"],
                        s["yolo_conf_max"], f"{s['cost_usd']:.5f}",
                        s["best_frame_path"]])

    rows = store._all("SELECT f.event_id, f.ts, f.path, f.yolo_conf, s.model, s.score, s.input_tokens, s.output_tokens,"
                      " s.latency_s, s.cost_usd, s.error, e.label FROM scores s JOIN frames f ON f.id = s.frame_id"
                      " JOIN events e ON e.id = f.event_id WHERE f.ts LIKE ? ORDER BY f.id, s.model", (f"{period}%",))
    fr_file = out_dir / f"shadow_frames_{tag}.csv"
    with open(fr_file, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["event_id", "ts", "path", "yolo_conf", "model", "score", "input_tokens", "output_tokens",
                    "latency_s", "cost_usd", "error", "event_label"])
        for r in rows:
            w.writerow(list(r))
    print(f"{len(events)} events -> {ev_file}\n{len(rows)} scores -> {fr_file}")


if __name__ == "__main__":
    main(sys.argv)
