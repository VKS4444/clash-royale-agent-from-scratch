"""Stage 5: live play on the phone/emulator.

    python -m live.play --ckpt checkpoints/ppo/final.pt --dry-run     # draw intent, never tap
    python -m live.play --ckpt checkpoints/ppo/final.pt               # tap for real

ONLY use Training Camp or Friendly Battles, on a secondary account.
Loop: capture -> perceive -> obs/mask (same encoding as the sim) -> policy -> (re-check elixir) ->
tap card slot, then tile. At most one action every --min-interval seconds (0.5 s).
Keys in the window: q quit, c reset battle clock (press at battle start), p pause/unpause tapping.
Every decision is logged to runs/live.jsonl (action, confidence, latency) for the dashboard.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from agent.common import EVAL_TEMPS, load_policy, non_negative_float, positive_float
from live.calibrate import Calibration
from live.device import Capture, Tapper, open_capture, pick_serial
from live.locks import acquire_pidfile
from live.obs_builder import CARD_META, build_mask, build_obs
from live.perception import Perceiver, draw_perception, read_elixir, screen_state
from live.render import draw_intent, render_map
from live.stream import Streamer

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
LIVE_LOG = ROOT / "runs" / "live.jsonl"
LIVE_FRAME = ROOT / "runs" / "live_frame.jpg"  # latest annotated phone frame, for the dashboard
LIVE_STATE = ROOT / "runs" / "live_state.json"  # latest perception + model output, for the dashboard
UNLABELED = ROOT / "templates" / "unlabeled"  # crops of hand cards the matcher did not recognise
LIVE_PID = ROOT / "runs" / "live.pid"  # pid of the running agent (the launcher checks it)
LIVE_STOP = ROOT / "runs" / "live.stop"  # touch this file to stop a --no-window run
DEFAULT_DECK = "knight,archers,giant,fireball,musketeer,mini-pekka,baby-dragon,arrows"
TILES, COLS, ROWS = 576, 18, 32
VIEW_MAX_H = 900  # annotated frames are downscaled to at most this height for display/streaming
STREAM_FPS, MAP_FPS = 15, 6  # dashboard MJPEG rates for the phone view and the placement map
# A battle screen after this many seconds of menus is a new match: reset clock, towers and deck memory.
NEW_MATCH_GAP_S = 8
DISMISS_INTERVAL_S = 1.2  # min seconds between taps on tutorial speech bubbles
UNLABELED_INTERVAL_S, MAX_UNLABELED = 4, 60  # how often / how many unknown hand crops to save per run
MY_HALF_ROW = 16.5  # tile rows below this (larger y) are my side of the river
# --reserve is ignored in an emergency: an enemy this deep, this many enemies on my side, or elixir this full.
EMERGENCY_ROW, EMERGENCY_ENEMIES, EMERGENCY_ELIXIR = 21.0, 4, 9.5


# phone-deck card -> the training-deck card the policy should be shown in its place
HAND_ALIAS = {"minions": "baby-dragon"}


def publish(view: np.ndarray, state: dict) -> None:
    """Atomically write the annotated frame + model state for dashboard/app.py."""
    sc = min(1.0, VIEW_MAX_H / view.shape[0])
    tmp = LIVE_FRAME.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), cv2.resize(view, None, fx=sc, fy=sc), [cv2.IMWRITE_JPEG_QUALITY, 80])
    tmp.replace(LIVE_FRAME)
    tmp = LIVE_STATE.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(state))
    tmp.replace(LIVE_STATE)


def _elixir(value: str) -> float:
    """argparse type for --reserve: an elixir amount in [0, 10]."""
    x = non_negative_float(value)
    if x > 10:
        msg = f"elixir must be in [0, 10], got {value}"
        raise argparse.ArgumentTypeError(msg)
    return x


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for live play."""
    ap = argparse.ArgumentParser(description="Live play on a phone (Training Camp / Friendly Battles only).")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--dismiss-tutorial",
        action="store_true",
        help="tap away the tutorial King's speech bubbles during a battle (live mode only)",
    )
    ap.add_argument(
        "--no-window",
        action="store_true",
        help="headless: watch it in the dashboard instead; stop with `touch runs/live.stop`",
    )
    ap.add_argument(
        "--publish-hz", type=positive_float, default=4.0, help="how often the dashboard frame/state is refreshed"
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--deck", default=DEFAULT_DECK, help="comma list, or 'auto' = every card that has templates")
    ap.add_argument("--serial")
    ap.add_argument("--capture", default="auto", choices=("auto", "scrcpy", "screencap"))
    ap.add_argument("--min-interval", type=non_negative_float, default=0.5)
    ap.add_argument(
        "--tap-gap", type=non_negative_float, default=0.08, help="seconds between the card tap and the tile tap"
    )
    ap.add_argument(
        "--reserve",
        type=_elixir,
        default=0.0,
        help="hand-written guard, not learned: keep this much elixir after a play unless it is an emergency "
        "(enemy within reach of my towers, 4+ enemies on my side, or elixir nearly full). 0 = off",
    )
    return ap


def _infer_action(
    policy: torch.nn.Module, p: dict
) -> tuple[int, np.ndarray, float, torch.Tensor | None, torch.Tensor | None]:
    """Run policy inference on perceived state, aliasing unseen cards to trained ones."""
    mask = build_mask(build_obs(p))
    seen = {c for c in p["hand"] if c}
    alias = {k: v for k, v in HAND_ALIAS.items() if v not in seen}
    obs = build_obs(
        dict(
            p,
            hand=[alias.get(c, c) for c in p["hand"]],
            next_card=alias.get(p["next_card"], p["next_card"]),
        )
    )
    obs_t, mask_t = torch.from_numpy(obs)[None], torch.from_numpy(mask)[None]
    a_t, q, c = policy.act(obs_t, mask_t, **EVAL_TEMPS)
    return int(a_t[0]), q[0].numpy(), float(c[0]), obs_t, mask_t


def _commit_action(
    action: int,
    p: dict,
    a: argparse.Namespace,
    paused: bool,
    last_action_t: float,
    cap: Capture,
    cal0: Calibration,
    tapper: Tapper | None,
    still_valid: Callable[[np.ndarray, int, str], str | None] | None = None,
) -> tuple[bool, str | None, str | None, int, float]:
    """Evaluate reserve/interval guards and tap card+tile if not dry-run.

    Just before tapping, a fresh frame is checked again: enough elixir, and (via `still_valid`) the
    battle still on screen with the chosen card still in its slot. Any change cancels the tap.
    """
    on_my_half = [u["y"] for u in p["units"] if u["side"] == "enemy" and u["y"] > MY_HALF_ROW]
    n_enemy_my_half, deepest_enemy = len(on_my_half), max(on_my_half, default=0.0)
    if action <= 0:
        return False, None, None, n_enemy_my_half, deepest_enemy

    slot, t = (action - 1) // TILES, (action - 1) % TILES
    card = p["hand"][slot]
    emergency = (
        deepest_enemy >= EMERGENCY_ROW or n_enemy_my_half >= EMERGENCY_ENEMIES or p["elixir"] >= EMERGENCY_ELIXIR
    )
    skip_reason = None
    tapped = False
    if a.reserve > 0 and not emergency and p["elixir"] - CARD_META[card]["cost"] < a.reserve:
        skip_reason = f"keeping {a.reserve:g} elixir in reserve"
    elif time.time() - last_action_t < a.min_interval:
        skip_reason = "min-interval"
    elif paused:
        skip_reason = "paused"
    elif not a.dry_run and tapper is not None:
        fresh = cap.grab()
        el = read_elixir(fresh, cal0.for_image(fresh))
        changed = still_valid(fresh, slot, card) if still_valid else None
        if el + 0.05 < CARD_META[card]["cost"]:
            skip_reason = f"elixir {el:.1f} < {CARD_META[card]['cost']}"
        elif changed:
            skip_reason = changed
        else:
            sx, sy = cal0.to_device(*cal0.hand[slot])
            tx, ty = cal0.to_device(*cal0.tile_center_px(t % COLS, t // COLS))
            tapper.tap(sx, sy)
            time.sleep(a.tap_gap)
            tapper.tap(tx, ty)
            tapped = True
    return tapped, skip_reason, card, n_enemy_my_half, deepest_enemy


def _build_log_row(
    p: dict,
    action: int,
    card: str | None,
    probs: np.ndarray,
    conf: float,
    tapped: bool,
    dry_run: bool,
    skip_reason: str | None,
    n_enemy_my_half: int,
    deepest_enemy: float,
    in_battle: bool,
    scr: dict[str, bool],
    timings: tuple[float, float, float, float, float],
) -> dict:
    """Build one JSONL decision record."""
    t0, t_cap, t_per, t_model, t_end = timings
    lat = (t_end - t0) * 1000
    screen_name = (
        "battle"
        if in_battle
        else "dialog"
        if scr["dialog"]
        else "arena, no cards"
        if scr["arena"]
        else "not in a battle"
    )
    return {
        "ts": time.time(),
        "battle_t": round(p["time"], 2),
        "action": action,
        "card": card,
        "tile": [((action - 1) % TILES) % COLS, ((action - 1) % TILES) // COLS] if action else None,
        "p_play": float(1 - probs[0]),
        "tile_conf": conf,
        "elixir": p["elixir"],
        "hand": p["hand"],
        "units": len(p["units"]),
        "tapped": tapped,
        "dry_run": dry_run,
        "skip": skip_reason,
        "enemy_my_half": n_enemy_my_half,
        "enemy_deepest_row": round(deepest_enemy, 1),
        "in_battle": in_battle,
        "screen": screen_name,
        "latency_ms": {
            "capture": (t_cap - t0) * 1000,
            "perceive": (t_per - t_cap) * 1000,
            "model": (t_model - t_per) * 1000,
            "act": (t_end - t_model) * 1000,
            "total": lat,
        },
    }


def load_dialog_config(path: Path = ROOT / "config" / "launcher.json") -> tuple[list | None, list | None]:
    """(tutorial dialog region, tap point) from config/launcher.json; (None, None) if unavailable."""
    try:
        cfg = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        log.warning("no tutorial-dialog settings (%s): speech bubbles will not be dismissed", e)
        return None, None
    return cfg.get("tutorial_dialog_roi"), cfg.get("taps", {}).get("tutorial_dialog")


def show_slot(action: int, probs: np.ndarray, have_obs: bool) -> int | None:
    """Hand slot whose placement map to show: the played card, else the likeliest card, else none."""
    if action > 0:
        return (action - 1) // TILES
    if have_obs and float(probs[1:].max()) > 0:
        return int(probs[1:].argmax())
    return None


@dataclass
class _LoopClock:
    """Timestamps and counters the play loop keeps between frames."""

    last_action: float = 0.0
    last_frame: float = 0.0
    last_publish: float = 0.0
    last_dismiss: float = 0.0
    last_unlabeled: float = 0.0
    n_unlabeled: int = 0
    last_battle_screen: float = 0.0
    last_stream: float = 0.0
    last_map: float = 0.0
    fps: float = 0.0
    last_tick: float = field(default_factory=time.time)


@dataclass
class _Frame:
    """Everything one loop iteration learned and decided, for drawing, streaming and logging."""

    img: np.ndarray
    p: dict
    scr: dict[str, bool]
    in_battle: bool
    action: int = 0
    probs: np.ndarray = field(default_factory=lambda: np.array([1.0, 0, 0, 0, 0]))
    conf: float = 0.0
    obs_t: torch.Tensor | None = None
    mask_t: torch.Tensor | None = None
    card: str | None = None
    skip: str | None = None
    tapped: bool = False
    row: dict = field(default_factory=dict)
    latency_ms: float = 0.0


class LiveSession:
    """The capture -> perceive -> policy -> tap loop, one method per stage."""

    def __init__(self, a: argparse.Namespace) -> None:
        """Hold the parsed options; devices and the policy are opened in run()."""
        self.a = a
        self.cap: Capture | None = None
        self.tapper: Tapper | None = None
        self.streamer: Streamer | None = None
        self.policy, self.meta = load_policy(ROOT / a.ckpt, torch.device("cpu"))
        serial = pick_serial(a.serial)
        try:
            self._open(serial)
        except BaseException:
            self.close()  # release whatever was already opened (phone capture, tap shell, port)
            raise

    def _open(self, serial: str) -> None:
        a = self.a
        self.cap = open_capture(serial, a.capture)
        self.tapper = None if a.dry_run else Tapper(serial)
        self.cal0 = Calibration.load()
        from live.perception import TEMPLATES

        deck = sorted(d.name for d in TEMPLATES.iterdir() if d.is_dir()) if a.deck == "auto" else a.deck.split(",")
        self.per = Perceiver(self.cal0, deck)
        self.dialog_roi, self.dialog_tap = load_dialog_config()
        self.clock = _LoopClock()
        self.paused = False
        self.map_probs: np.ndarray | None = None
        self.map_card: str | None = None
        self.streamer = Streamer()
        self.streamer.push("map", render_map())

    # ------------------------------------------------------------------ loop
    def run(self) -> None:
        """Loop until q, the stop file (runs/live.stop), or Ctrl-C."""
        LIVE_LOG.parent.mkdir(exist_ok=True)
        if not acquire_pidfile(LIVE_PID):
            msg = "another live agent is already running (runs/live.pid); stop it first"
            raise SystemExit(msg)
        LIVE_STOP.unlink(missing_ok=True)
        mode = "DRY-RUN" if self.a.dry_run else "LIVE"
        print(f"policy {self.a.ckpt} ({self.meta}), capture={self.cap.name}, mode={mode}; press c at battle start")
        with LIVE_LOG.open("a") as logf:
            while not self._stop_requested():
                self._wait_for_new_frame()
                fr = self.step()
                logf.write(json.dumps(fr.row) + "\n")
                logf.flush()
                view = self._render(fr)
                self._push_streams(view, fr)
                self._publish(view, fr)
                if not self.a.no_window and not self._window(view):
                    break

    def _stop_requested(self) -> bool:
        if LIVE_STOP.exists():
            LIVE_STOP.unlink(missing_ok=True)
            return True
        return False

    def _wait_for_new_frame(self) -> None:
        """scrcpy decodes in the background: wait (up to 0.1 s) for a frame newer than the last one."""
        if self.cap.name != "scrcpy":
            return
        t_wait = time.time()
        while self.cap.frame_time == self.clock.last_frame and time.time() - t_wait < 0.1:
            time.sleep(0.003)
        self.clock.last_frame = self.cap.frame_time

    def step(self) -> _Frame:
        """Capture, perceive, decide and (maybe) tap once; returns the frame record with its log row."""
        t0 = time.perf_counter()
        img = self.cap.grab()
        t_cap = time.perf_counter()
        fr = self._perceive(img)
        t_per = time.perf_counter()
        self._dismiss_tutorial(fr)
        self._save_unlabeled(fr)
        if fr.in_battle and any(c is not None for c in fr.p["hand"]):
            fr.action, fr.probs, fr.conf, fr.obs_t, fr.mask_t = _infer_action(self.policy, fr.p)
        t_model = time.perf_counter()
        fr.tapped, fr.skip, fr.card, n_enemy, deepest = _commit_action(
            fr.action,
            fr.p,
            self.a,
            self.paused,
            self.clock.last_action,
            self.cap,
            self.cal0,
            self.tapper,
            self.still_valid,
        )
        if fr.action > 0 and fr.skip is None:
            self.clock.last_action = time.time()
        t_end = time.perf_counter()
        fr.latency_ms = (t_end - t0) * 1000
        fr.row = _build_log_row(
            fr.p,
            fr.action,
            fr.card,
            fr.probs,
            fr.conf,
            fr.tapped,
            self.a.dry_run,
            fr.skip,
            n_enemy,
            deepest,
            fr.in_battle,
            fr.scr,
            (t0, t_cap, t_per, t_model, t_end),
        )
        if fr.action > 0 and fr.skip is None:
            print(
                f"[{fr.p['time']:6.1f}s] {'TAP' if fr.tapped else 'DRY'} {fr.card:>12s} -> tile {fr.row['tile']}  "
                f"p_play {fr.row['p_play']:.2f} conf {fr.conf:.2f}  {fr.latency_ms:.0f} ms"
            )
        return fr

    # ------------------------------------------------------------------ stages
    def still_valid(self, fresh: np.ndarray, slot: int, card: str) -> str | None:
        """Why a planned tap is no longer safe on the fresh frame, or None if it still is."""
        cal = self.cal0.for_image(fresh)
        if not screen_state(fresh, cal, self.dialog_roi)["hud"]:
            return "battle no longer on screen"
        now, _ = self.per.hand.match(cal.hand_crop(fresh, slot))
        if now is not None and now != card:
            return f"slot {slot + 1} now holds {now}"
        return None

    def _perceive(self, img: np.ndarray) -> _Frame:
        """Read the screen; a battle screen after NEW_MATCH_GAP_S of menus starts a new match."""
        p = self.per(img)
        scr = screen_state(img, p["cal"], self.dialog_roi, hsv=p.get("hsv"))
        in_battle = scr["hud"] and (scr["arena"] or any(c is not None for c in p["hand"]))
        if scr["arena"] or scr["dialog"] or in_battle:
            if time.time() - self.clock.last_battle_screen > NEW_MATCH_GAP_S:
                self.per.reset_clock()
                p["time"], p["towers"] = 0.0, {k: list(v) for k, v in self.per.towers.items()}
            self.clock.last_battle_screen = time.time()
        return _Frame(img=img, p=p, scr=scr, in_battle=in_battle)

    def _dismiss_tutorial(self, fr: _Frame) -> None:
        c = self.clock
        if not (fr.scr["dialog"] and self.a.dismiss_tutorial and self.tapper and self.dialog_tap):
            return
        if time.time() - c.last_dismiss > DISMISS_INTERVAL_S:
            self.tapper.tap(*self.dialog_tap)
            c.last_dismiss = time.time()

    def _save_unlabeled(self, fr: _Frame) -> None:
        """Keep a few crops of hand cards the matcher did not recognise, for labelling later."""
        c = self.clock
        if not fr.in_battle or time.time() - c.last_unlabeled <= UNLABELED_INTERVAL_S or c.n_unlabeled >= MAX_UNLABELED:
            return
        for k_slot, c_name in enumerate(fr.p["hand"]):
            if c_name is None:
                UNLABELED.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(UNLABELED / f"{int(time.time())}_{k_slot}.png"), fr.p["cal"].hand_crop(fr.img, k_slot))
                c.n_unlabeled += 1
        c.last_unlabeled = time.time()

    def _render(self, fr: _Frame) -> np.ndarray:
        """Annotated frame: perception overlay, intended action, and a PAUSED banner when paused."""
        now = time.time()
        c = self.clock
        c.fps = 0.9 * c.fps + 0.1 / max(1e-3, now - c.last_tick)
        c.last_tick = now
        view = draw_perception(fr.img, fr.p, c.fps)
        shown = fr.action if fr.skip in (None, "min-interval") else 0
        view = draw_intent(view, fr.p["cal"], shown, fr.probs, fr.card, fr.conf, fr.latency_ms, self.a.dry_run)
        if self.paused:
            cv2.putText(view, "PAUSED (p)", (10, view.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        return view

    def _push_streams(self, view: np.ndarray, fr: _Frame) -> None:
        """Feed the dashboard's phone video and placement-map streams at their own rates."""
        now, c = time.time(), self.clock
        if now - c.last_stream >= 1 / STREAM_FPS:
            c.last_stream = now
            sc = min(1.0, VIEW_MAX_H / view.shape[0])
            self.streamer.push("phone", cv2.resize(view, None, fx=sc, fy=sc))
        if now - c.last_map < 1 / MAP_FPS:
            return
        c.last_map = now
        slot = show_slot(fr.action, fr.probs, fr.obs_t is not None)
        if slot is not None:
            with torch.no_grad():
                _, _, ctx = self.policy(fr.obs_t, fr.mask_t)
                tl = self.policy.tile_logits(ctx, torch.tensor([slot]))
                self.map_probs = torch.softmax(tl.float() / EVAL_TEMPS["tile_temp"], 1)[0].numpy()
            self.map_card = fr.p["hand"][slot]
        elif time.time() - c.last_battle_screen > 5:
            self.map_probs, self.map_card = None, None
        chosen = (((fr.action - 1) % TILES) % COLS, ((fr.action - 1) % TILES) // COLS) if fr.action > 0 else None
        enemies = [(u["x"], u["y"]) for u in fr.p["units"] if u["side"] == "enemy"]
        self.streamer.push("map", render_map(self.map_probs, chosen, enemies), quality=90)

    def dashboard_state(self, fr: _Frame) -> dict[str, Any]:
        """The runs/live_state.json payload: the log row plus what the dashboard's live view shows."""
        mp = self.map_probs
        best = None if mp is None else int(mp.argmax())
        return {
            **fr.row,
            "mode": "DRY-RUN" if self.a.dry_run else "LIVE",
            "paused": self.paused,
            "ckpt": self.a.ckpt,
            "ckpt_meta": self.meta,
            "probs": [float(v) for v in fr.probs],
            "hand_scores": [float(v) for v in fr.p["hand_scores"]],
            "next_card": fr.p["next_card"],
            "towers": fr.p["towers"],
            "tile_card": self.map_card,
            "tile_probs": None if mp is None else [round(float(v), 4) for v in mp],
            "tile_max": None if mp is None else float(mp.max()),
            "tile_best": None if best is None else [best % COLS, best // COLS],
            "loop_fps": self.clock.fps,
            "capture": self.cap.name,
            "unit_source": self.per.unit_source,
            "stream": f"http://127.0.0.1:{self.streamer.port}" if self.streamer.ok else None,
            "pid": os.getpid(),
        }

    def _publish(self, view: np.ndarray, fr: _Frame) -> None:
        now = time.time()
        if now - self.clock.last_publish >= 1.0 / self.a.publish_hz:
            self.clock.last_publish = now
            publish(view, self.dashboard_state(fr))

    def _window(self, view: np.ndarray) -> bool:
        """Show the frame and handle keys (q quit, c reset clock, p pause); False means quit."""
        s = min(1.0, VIEW_MAX_H / view.shape[0])
        cv2.imshow("cr-agent live (q quit, c clock, p pause)", cv2.resize(view, None, fx=s, fy=s))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("c"):
            self.per.reset_clock()
            print("battle clock reset")
        elif k == ord("p"):
            self.paused = not self.paused
        return k != ord("q")

    def close(self) -> None:
        """Release the phone, the stream server and the window, and remove the pid file."""
        LIVE_PID.unlink(missing_ok=True)
        for resource in (self.streamer, self.cap, self.tapper):
            if resource is not None:
                resource.close()
        cv2.destroyAllWindows()


def main() -> None:  # pragma: no cover - needs a phone streaming frames over scrcpy/adb
    """CLI entry point: run the capture -> perceive -> policy -> tap loop until stopped."""
    a = _build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    print(
        "REMINDER: Training Camp / Friendly Battles only, on a secondary account. Automation can break Supercell's ToS."
    )
    session = LiveSession(a)
    try:
        session.run()
    finally:
        session.close()


if __name__ == "__main__":
    main()
