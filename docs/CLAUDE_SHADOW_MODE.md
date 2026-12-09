# Claude Shadow Mode

Fork-specific extension (philsynek/catflap-prey-detector). Instead of the original
Prey Detection API, cat images are scored by Claude vision models. In **shadow mode**
the flap is **never locked**: the system only observes, asks you for a label via
Telegram and collects data to choose a model and a threshold later.

## Why

Tests on the Roboflow "Catcam Mouse Detector" set (148 IR images, 45 with prey),
score prompt 0–100, tight crop scaled to 768 px:

| Model | AUC | Threshold 40: prey found / false alarms |
|---|---|---|
| claude-haiku-5-5 (effort low) | 0.93 | 44 % / 2 % |
| claude-sonnet-5-5 | 0.97 | 76 % / 1 % |

Real images from the own flap are needed to decide — hence shadow mode.

## How it works

1. YOLO detects a **cat** (persons never trigger scoring).
2. Frames are cropped tightly around the cat box and scaled (also up) to 768 px.
3. Per visit at most `MAX_FRAMES_PER_EVENT` (default 4) sufficiently different frames
   (SSIM) are sent to **all models in parallel**. Other frames are saved with suffix `_x`.
4. `DAILY_REQUEST_LIMIT` (default 300 requests/day, one request = one model × one frame)
   caps costs. Above the limit frames are only saved.
5. After the cat is gone for `EVENT_TIMEOUT` seconds, one Telegram message is sent:
   best frame, max score per model, YOLO cat confidence, cost of the visit,
   month-to-date cost, and buttons **🐭 Beute** / **✅ nichts** / **🚫 keine Katze**.
   Clicking stores the label (click again to change it).
6. Generic messages ("Cat detected", "Person detected") are suppressed in shadow mode.
   Set `NOTIFY_OTHER_CLASSES=true` to get "Person detected" messages again.
   Note: keep `person` in `classes_of_interest` anyway. YOLO assigns each box to the
   best-scoring class of interest; without `person` as alternative, people are more
   often classified as cats.
7. The original Prey Detection API is never called and the RFID jammer is never switched.

## Configuration (.envrc)

```bash
export PREY_BACKEND="claude_shadow"        # default "api" = original behaviour
export ANTHROPIC_API_KEY="sk-ant-..."      # dedicated key, ideally its own workspace
# optional overrides
export MAX_FRAMES_PER_EVENT=4
export DAILY_REQUEST_LIMIT=300
export NOTIFY_OTHER_CLASSES=false
```

All options with defaults: `ClaudeVisionConfig` in `src/catflap_prey_detector/detection/config.py`.

## Telegram commands

| Command | Purpose |
|---|---|
| `/kosten` | Estimated cost this month, requests today vs. limit |
| `/kosten_korrektur 1.23` | Enter the real month-to-date cost from the Claude Console (USD). The month total is then "Console value + estimates since then"; the ratio Console/estimate (clamped 0.5–2) is applied to future estimates. |

Tip: use a separate Console workspace for the live key, so the Console value contains
only live traffic (not test scripts).

## Data

```
runtime/shadow/
├── shadow.sqlite                      events, frames, scores, labels, cost calibration
└── 2026-12-09/
    ├── 2026-12-09_03-14-22-123_ev0042_f1.jpg     sent to Claude
    └── 2026-12-09_03-14-22-640_ev0042_f2_x.jpg   saved only
```

- Filename: date, time (ms), visit number, frame number. EXIF `DateTime` and
  `DateTimeOriginal` (+ `SubSecTimeOriginal`) carry the same timestamp.
- Labels: `prey`, `none`, `not_cat`. Visits labeled `not_cat` (YOLO false positives)
  must be excluded when comparing the Claude models; together with the stored YOLO
  confidence (`frames.yolo_conf`) they show which cat threshold avoids wasted API
  calls, and they are hard negatives for training an own model later.
- Export to CSV:
  `uv run python -m catflap_prey_detector.classification.claude_vision.export 2026-12`
  → `runtime/shadow/shadow_events_2026-12.csv` and `shadow_frames_2026-12.csv`.

## Modules

| File | Purpose |
|---|---|
| `classification/claude_vision/client.py` | API call, score prompt, parsing, cost estimate |
| `classification/claude_vision/imaging.py` | crop, upscale, JPEG + EXIF, file names, SSIM thumbs |
| `classification/claude_vision/store.py` | SQLite store, daily limit, cost calibration |
| `classification/claude_vision/shadow.py` | visit tracking, scoring, Telegram caption |
| `classification/claude_vision/runtime.py` | singletons / wiring from config |
| `classification/claude_vision/export.py` | CSV export |
| `tests/test_classification/test_claude_vision.py` | tests (no camera, no network) |

## Known limitations

- The daily limit counts finished requests; requests in flight can exceed it slightly
  (at most `MAX_FRAMES_PER_EVENT × number of models`).
- Cost estimates use list prices in `prices_usd_per_mtok`; correct them with
  `/kosten_korrektur`.
- Unsent frames (`_x`) take roughly 1 GB per month at ~30 visits/day. Disable with
  `SAVE_UNSENT_FRAMES=false`.
