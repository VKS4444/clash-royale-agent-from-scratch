"""Stage 4 check: live preview of what perception sees (elixir, hand, units, towers, FPS).

    python -m live.preview [--deck ...] [--capture screencap|scrcpy]
Keys: q quit, s save frame + perception json to runs/preview/, c reset clock (battle start).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from live.calibrate import Calibration
from live.device import open_capture, pick_serial
from live.perception import Perceiver, draw_perception

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DECK = "knight,archers,giant,fireball,musketeer,mini-pekka,baby-dragon,arrows"


def main() -> None:
    """Show the device screen with the perception overlay, for checking calibration."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default=DEFAULT_DECK)
    ap.add_argument("--serial")
    ap.add_argument("--capture", default="auto")
    ap.add_argument("--image", help="run perception on a saved screenshot instead of the device")
    a = ap.parse_args()
    per = Perceiver(Calibration.load(), a.deck.split(","))
    if not per.hand.templates:
        print("note: no hand templates yet (run live.capture_templates)")
    cap = None if a.image else open_capture(pick_serial(a.serial), a.capture)
    fps, last = 0.0, time.time()
    while True:
        img = cv2.imread(a.image) if a.image else cap.grab()
        p = per(img)
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(1e-3, now - last)
        last = now
        view = draw_perception(img, p, fps)
        h = view.shape[0]
        s = min(1.0, 900 / h)
        cv2.imshow("perception preview (q quit, s save, c clock)", cv2.resize(view, None, fx=s, fy=s))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            per.reset_clock()
        if k == ord("s"):
            d = ROOT / "runs" / "preview"
            d.mkdir(parents=True, exist_ok=True)
            ts = int(time.time())
            cv2.imwrite(str(d / f"{ts}.png"), img)
            (d / f"{ts}.json").write_text(json.dumps({k: v for k, v in p.items() if k != "cal"}, indent=1))
            print("saved", d / f"{ts}.png")
    if cap:
        cap.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
