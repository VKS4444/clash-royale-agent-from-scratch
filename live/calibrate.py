"""Calibration: click arena corners, hand slots and the elixir bar on a real screenshot.

Open a Training Camp match on the phone, then:
    python -m live.calibrate            # grabs a screenshot from the device
    python -m live.calibrate --image config/last_frame.png   # or use a saved one

Click, in order (the prompt at the top of the window tells you which):
  1-4  arena corners of the 18x32 tile grid: top-left, top-right, bottom-right, bottom-left
       (outer edge of the playable field, enemy side is the top)
  5-8  centres of the 4 hand-card slots, left to right
  9-10 elixir bar: left end, right end
Keys: u = undo last click, r = restart, s = save (after all 10), q = quit.
Writes config/calibration.json (+ config/calibration.png with the grid drawn on it).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CAL = ROOT / "config" / "calibration.json"
COLS, ROWS = 18, 32

STEPS = [
    "arena TOP-LEFT corner",
    "arena TOP-RIGHT corner",
    "arena BOTTOM-RIGHT corner",
    "arena BOTTOM-LEFT corner",
    "hand slot 1 (leftmost) centre",
    "hand slot 2 centre",
    "hand slot 3 centre",
    "hand slot 4 (rightmost) centre",
    "elixir bar LEFT end",
    "elixir bar RIGHT end",
]


class Calibration:
    """Screen geometry: tile<->pixel homography, hand-slot centres and the elixir bar."""

    def __init__(self, d: dict) -> None:
        """Build the homography and geometry from a calibration dict."""
        self.d = d
        src = np.float32([[0, 0], [COLS, 0], [COLS, ROWS], [0, ROWS]])
        dst = np.float32(d["arena_corners"])
        self.H = cv2.getPerspectiveTransform(src, dst)  # tile -> pixel
        self.Hinv = np.linalg.inv(self.H)
        self.hand = [tuple(p) for p in d["hand_slots"]]
        self.elixir = [tuple(p) for p in d["elixir_bar"]]
        self.size = tuple(d["image_size"])  # (w, h) of the calibration screenshot
        sp = np.mean(np.diff(np.array(self.hand)[:, 0]))
        self.card_w = int(sp * 0.85)
        self.card_h = int(self.card_w * 1.2)

    @classmethod
    def load(cls, path: str | Path = CAL) -> Calibration:
        """Load a calibration saved by this tool (default config/calibration.json)."""
        return cls(json.loads(Path(path).read_text()))

    def tile_to_px(self, x: float, y: float) -> tuple[float, float]:
        """Tile coordinates (floats, 0..18 / 0..32) -> pixel (x, y)."""
        p = self.H @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def tile_center_px(self, col: int, row: int) -> tuple[float, float]:
        """Pixel position of the centre of tile (col, row)."""
        return self.tile_to_px(col + 0.5, row + 0.5)

    def px_to_tile(self, px: float, py: float) -> tuple[float, float]:
        """Pixel (x, y) -> fractional tile coordinates."""
        p = self.Hinv @ np.array([px, py, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def hand_crop(self, img: np.ndarray, slot: int) -> np.ndarray:
        """Crop of hand-card slot ``slot`` (0..3) from a frame at calibration resolution."""
        cx, cy = self.hand[slot]
        x0, y0 = int(cx - self.card_w / 2), int(cy - self.card_h / 2)
        return img[max(0, y0) : y0 + self.card_h, max(0, x0) : x0 + self.card_w]

    def for_image(self, img: np.ndarray) -> Calibration:
        """This calibration if `img` has the calibrated size, else one rescaled to the image's size."""
        h, w = img.shape[:2]
        return self if tuple(self.size) == (w, h) else self.scaled_to(w, h)

    def scaled_to(self, w: int, h: int) -> Calibration:
        """Calibration for a different capture resolution (e.g. scrcpy max_size)."""
        sx, sy = w / self.size[0], h / self.size[1]

        def sc(pts: list[list[float]]) -> list[list[float]]:
            return [[p[0] * sx, p[1] * sy] for p in pts]

        return Calibration(
            {
                "arena_corners": sc(self.d["arena_corners"]),
                "hand_slots": sc(self.d["hand_slots"]),
                "elixir_bar": sc(self.d["elixir_bar"]),
                "image_size": [w, h],
                "device_size": self.d.get("device_size", self.size),
            }
        )

    def to_device(self, px: float, py: float) -> tuple[float, float]:
        """Pixel in calibration-image space -> device touch coordinates."""
        dw, dh = self.d.get("device_size", self.size)
        return px * dw / self.size[0], py * dh / self.size[1]


def draw_grid(img: np.ndarray, cal: Calibration) -> np.ndarray:
    """Copy of ``img`` with the tile grid, hand slots and elixir bar drawn on it (river rows in red)."""
    out = img.copy()
    for c in range(COLS + 1):
        a, b = cal.tile_to_px(c, 0), cal.tile_to_px(c, ROWS)
        cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), (0, 255, 255), 1)
    for r in range(ROWS + 1):
        a, b = cal.tile_to_px(0, r), cal.tile_to_px(COLS, r)
        col = (0, 0, 255) if r in (15, 17) else (0, 255, 255)
        cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), col, 1)
    for x, y in cal.hand:
        cv2.rectangle(
            out,
            (int(x - cal.card_w / 2), int(y - cal.card_h / 2)),
            (int(x + cal.card_w / 2), int(y + cal.card_h / 2)),
            (255, 0, 255),
            2,
        )
    (x0, y0), (x1, y1) = cal.elixir
    cv2.line(out, (int(x0), int(y0)), (int(x1), int(y1)), (255, 0, 200), 2)
    return out


def _capture_source(a: argparse.Namespace) -> tuple[np.ndarray, tuple[int, int] | None]:
    """The screenshot to calibrate on (from --image or the phone) and the device screen size, if known."""
    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            msg = f"could not read image {a.image}"
            raise SystemExit(msg)
        return img, None
    from live.device import ScreencapCapture, pick_serial, screen_size

    serial = pick_serial(a.serial)
    img = ScreencapCapture(serial).grab()
    (ROOT / "config").mkdir(exist_ok=True)
    cv2.imwrite(str(ROOT / "config" / "calibration_src.png"), img)
    return img, screen_size(serial)


def _points_to_config(pts: list[list[float]], w: int, h: int) -> dict:
    """Calibration dict from the clicked points so far (placeholders for points not clicked yet)."""
    return {
        "arena_corners": pts[:4],
        "hand_slots": pts[4:8] if len(pts) >= 8 else [[0, 0], [1, 0], [2, 0], [3, 0]],
        "elixir_bar": pts[8:10] if len(pts) >= 10 else [[0, 0], [1, 0]],
        "image_size": [w, h],
    }


def _render_clicks(img: np.ndarray, pts: list[list[float]], scale: float) -> np.ndarray:
    """Downscaled view with numbered clicks, the grid once all points are in, and the next instruction."""
    h, w = img.shape[:2]
    base = draw_grid(img, Calibration(_points_to_config(pts, w, h))) if len(pts) >= len(STEPS) else img
    view = cv2.resize(base, (int(w * scale), int(h * scale)))
    for i, (x, y) in enumerate(pts):
        pt = (int(x * scale), int(y * scale))
        cv2.circle(view, pt, 5, (0, 255, 0), -1)
        cv2.putText(view, str(i + 1), (pt[0] + 6, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    msg = f"click {len(pts) + 1}/10: {STEPS[len(pts)]}" if len(pts) < len(STEPS) else "done: press s to save"
    cv2.rectangle(view, (0, 0), (view.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(view, msg, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return view


def _save(img: np.ndarray, pts: list[list[float]], device_size: tuple[int, int] | None) -> None:
    h, w = img.shape[:2]
    d = {**_points_to_config(pts, w, h), "device_size": list(device_size) if device_size else [w, h]}
    CAL.parent.mkdir(exist_ok=True)
    CAL.write_text(json.dumps(d, indent=1))
    cv2.imwrite(str(CAL.with_suffix(".png")), draw_grid(img, Calibration(d)))
    print(f"saved {CAL} and {CAL.with_suffix('.png')}")


def main() -> None:
    """Interactive click-through calibration; see the module docstring."""
    ap = argparse.ArgumentParser(description="Click-through phone calibration.")
    ap.add_argument("--image")
    ap.add_argument("--serial")
    a = ap.parse_args()
    img, device_size = _capture_source(a)
    scale = min(1.0, 900 / img.shape[0])
    pts: list[list[float]] = []

    def on_mouse(ev: int, x: int, y: int, *_: object) -> None:
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < len(STEPS):
            pts.append([x / scale, y / scale])

    win = "calibrate (u=undo r=restart s=save q=quit)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        cv2.imshow(win, _render_clicks(img, pts, scale))
        k = cv2.waitKey(30) & 0xFF
        if k == ord("u") and pts:
            pts.pop()
        elif k == ord("r"):
            pts.clear()
        elif k == ord("q"):
            break
        elif k == ord("s") and len(pts) == len(STEPS):
            _save(img, pts, device_size)
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
