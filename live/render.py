"""Drawing for the live view: the agent's intended action on the phone frame, and the placement map."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np
import numpy.typing as npt

from live.calibrate import Calibration

TILES, COLS, ROWS = 576, 18, 32


def draw_intent(
    img: np.ndarray,
    cal: Calibration,
    action: int,
    p: np.ndarray,
    card: str | None,
    conf: float,
    lat_ms: float,
    dry: bool,
) -> np.ndarray:
    """Draw the chosen action (card slot -> tile arrow) or "wait" plus latency onto ``img`` in place."""
    out = img
    if action > 0:
        slot, t = (action - 1) // TILES, (action - 1) % TILES
        col, row = t % COLS, t // COLS
        sx, sy = map(int, cal.hand[slot])
        cv2.rectangle(
            out,
            (int(sx - cal.card_w / 2), int(sy - cal.card_h / 2)),
            (int(sx + cal.card_w / 2), int(sy + cal.card_h / 2)),
            (0, 255, 255),
            4,
        )
        corners = [cal.tile_to_px(col + dx, row + dy) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))]
        cv2.polylines(out, [np.int32(corners)], True, (0, 255, 255), 3)
        tx, ty = map(int, cal.tile_center_px(col, row))
        cv2.arrowedLine(out, (sx, int(sy - cal.card_h / 2)), (tx, ty), (0, 255, 255), 2, tipLength=0.04)
        label = f"{card} -> ({col},{row})  p_play {1 - p[0]:.2f} tile {conf:.2f}"
    else:
        label = f"wait  p_wait {p[0]:.2f}"
    label += f"  |  {lat_ms:.0f} ms  {'DRY-RUN' if dry else 'LIVE'}"
    y = out.shape[0] - 20
    cv2.putText(out, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
    cv2.putText(out, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


_BRIDGE_COLS = (2, 3, 4, 13, 14, 15)
_TOWERS = [  # (col0, row0, col1, row1, mine?)
    (2, 5, 5, 8, False),
    (13, 5, 16, 8, False),
    (7, 1, 11, 5, False),
    (2, 24, 5, 27, True),
    (13, 24, 16, 27, True),
    (7, 27, 11, 31, True),
]


MAP_BG = (234, 243, 238)  # light arena background (BGR)
MAP_HI = (156, 81, 8)  # darkest blue for the most likely tile (#08519c)
MY_TOWER_BGR, ENEMY_TOWER_BGR = (224, 125, 37), (71, 70, 236)


def _dashed_rect(img: np.ndarray, p0: tuple[int, int], p1: tuple[int, int], color: tuple, dash: int = 5) -> None:
    """Rectangle outline drawn as dashes (enemy towers), so mine and theirs differ by more than colour."""
    (x0, y0), (x1, y1) = p0, p1
    for x in range(x0, x1, 2 * dash):
        cv2.line(img, (x, y0), (min(x + dash, x1), y0), color, 2)
        cv2.line(img, (x, y1), (min(x + dash, x1), y1), color, 2)
    for y in range(y0, y1, 2 * dash):
        cv2.line(img, (x0, y), (x0, min(y + dash, y1)), color, 2)
        cv2.line(img, (x1, y), (x1, min(y + dash, y1)), color, 2)


def _draw_tile_probs(img: np.ndarray, tile_probs: npt.ArrayLike, cell: int) -> None:
    """Shade each tile by its probability, scaled to the most likely tile."""
    pr = np.asarray(tile_probs, np.float32).reshape(ROWS, COLS)
    t = np.clip(pr / max(float(pr.max()), 1e-6), 0, 1) ** 0.6
    lo, hi = np.array(MAP_BG, np.float32), np.array(MAP_HI, np.float32)
    for r, c in zip(*np.nonzero(pr > 0.002), strict=True):  # row/col index arrays of equal length
        col = (lo + (hi - lo) * t[r, c]).astype(int).tolist()
        cv2.rectangle(img, (c * cell, r * cell), ((c + 1) * cell - 1, (r + 1) * cell - 1), col, -1)


def _draw_arena(img: np.ndarray, cell: int) -> None:
    """River (with gaps at the bridges), tile grid, and towers: mine solid, enemy dashed."""
    h, w = img.shape[:2]
    for r in (15, 16):
        for c in (c for c in range(COLS) if c not in _BRIDGE_COLS):
            roi = img[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            roi[:] = (0.45 * roi + 0.55 * np.array([229, 178, 127])).astype(np.uint8)
    for k in range(1, COLS):
        cv2.line(img, (k * cell, 0), (k * cell, h), (215, 224, 219), 1)
    for k in range(1, ROWS):
        cv2.line(img, (0, k * cell), (w, k * cell), (215, 224, 219), 1)
    for c0, r0, c1, r1, mine in _TOWERS:
        p0, p1 = (c0 * cell, r0 * cell), (c1 * cell, r1 * cell)
        if mine:
            cv2.rectangle(img, p0, p1, MY_TOWER_BGR, 2)
        else:
            _dashed_rect(img, p0, p1, ENEMY_TOWER_BGR)


def render_map(
    tile_probs: npt.ArrayLike | None = None,
    chosen: tuple[int, int] | None = None,
    enemies: Iterable[tuple[float, float]] = (),
    cell: int = 14,
) -> np.ndarray:
    """Placement map as an image: 18x32 tiles, darker blue = more likely tile for the shown card.
    Colours are scaled to the most likely tile. Top = enemy side; enemy towers have dashed outlines.
    """
    img = np.full((ROWS * cell, COLS * cell, 3), MAP_BG, np.uint8)
    if tile_probs is not None:
        _draw_tile_probs(img, tile_probs, cell)
    _draw_arena(img, cell)
    for ex, ey in enemies:  # enemy troops the agent currently sees
        cv2.circle(img, (int(ex * cell), int(ey * cell)), 5, (255, 255, 255), -1)
        cv2.circle(img, (int(ex * cell), int(ey * cell)), 4, (60, 50, 225), -1)
    if chosen is not None:
        c, r = chosen
        p0, p1 = (c * cell - 2, r * cell - 2), ((c + 1) * cell + 1, (r + 1) * cell + 1)
        cv2.rectangle(img, p0, p1, (0, 0, 0), 3)
        cv2.rectangle(img, p0, p1, (0, 220, 255), 1)
    return img
