"""Open Clash Royale on the device, start a TRAINING match, and hand over to the agent.

    python -m live.launcher [--serial ...] [--dry-run]

Used by the dashboard's "Start match" button. It only ever presses buttons it has positively
recognised (templates in templates/ui/, regions in config/launcher.json):
  * result screen  -> OK
  * home screen WITH the "Training Progress ... to unlock multiplayer battles" banner -> Battle
    (while that banner shows, Battle starts a tutorial training match)
  * home screen WITHOUT that banner -> menu -> Training Camp. It never presses Battle there,
    because Battle would start a multiplayer match.
As soon as the arena is on screen it starts `live.play` (live, headless) and exits.
Progress is written to runs/launcher_status.json for the dashboard.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from agent.common import CheckpointError, positive_float, resolve_checkpoint_path
from live.calibrate import Calibration
from live.device import AdbError, Capture, ScreencapCapture, adb, pick_serial, screen_coord, validate_serial
from live.locks import acquire_pidfile, pid_alive
from live.obs_builder import CARD_IDS
from live.perception import screen_state

ROOT = Path(__file__).resolve().parent.parent
STATUS = ROOT / "runs" / "launcher_status.json"
UI = ROOT / "templates" / "ui"


def status(state: str, msg: str) -> None:
    """Atomically publish launcher progress for the dashboard and echo it to stdout."""
    STATUS.parent.mkdir(exist_ok=True)
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps({"ts": time.time(), "state": state, "msg": msg}))
    tmp.replace(STATUS)
    print(f"[launcher] {state}: {msg}", flush=True)


class Matcher:
    """Template matcher for the menu/UI buttons the launcher is allowed to press."""

    def __init__(self, cfg: dict) -> None:
        """Load the button templates named in the launcher config."""
        self.regions = cfg["templates"]
        self.tpl = {k: cv2.imread(str(UI / f"{k}.png")) for k in self.regions}
        self.size = cfg["frame_size"]

    def score(self, img: np.ndarray, name: str, margin: int = 8) -> float:
        """Best normalised match score of template ``name`` around its configured region."""
        t = self.tpl.get(name)
        if t is None:
            return 0.0
        if [img.shape[1], img.shape[0]] != self.size:
            img = cv2.resize(img, tuple(self.size))
        x0, y0, x1, y1 = self.regions[name]
        roi = img[max(0, y0 - margin) : y1 + margin, max(0, x0 - margin) : x1 + margin]
        if roi.shape[0] < t.shape[0] or roi.shape[1] < t.shape[1]:
            return 0.0
        return float(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED).max())

    def has(self, img: np.ndarray, name: str, thr: float = 0.75) -> bool:
        """True if template ``name`` is visible at its configured region."""
        return self.score(img, name) >= thr

    def locate(self, img: np.ndarray, name: str, region: list[int]) -> tuple[float, tuple[int, int] | None]:
        """Best match of a template anywhere inside region (frame coords) -> (score, (cx, cy)) in frame coords.
        Used for menu buttons whose position shifts as the account unlocks more menu entries.
        """
        t = self.tpl.get(name)
        if t is None:
            return 0.0, None
        if [img.shape[1], img.shape[0]] != self.size:
            img = cv2.resize(img, tuple(self.size))
        x0, y0, x1, y1 = region
        roi = img[max(0, y0) : y1, max(0, x0) : x1]
        if roi.shape[0] < t.shape[0] or roi.shape[1] < t.shape[1]:
            return 0.0, None
        res = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)
        _, best, _, (bx, by) = cv2.minMaxLoc(res)
        return float(best), (max(0, x0) + bx + t.shape[1] // 2, max(0, y0) + by + t.shape[0] // 2)


AGENT_PID = ROOT / "runs" / "live.pid"
LAUNCHER_PID = ROOT / "runs" / "launcher.pid"
LIVE_STOP = ROOT / "runs" / "live.stop"
DEFAULT_CKPT, FALLBACK_CKPT = "checkpoints/ppo/final.pt", "checkpoints/bc/final.pt"
# The app component started with `am start -n`; checked so config text cannot inject shell syntax.
ACTIVITY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.]*/[A-Za-z0-9_.$]+")
KEYCODES = frozenset({"KEYCODE_WAKEUP", "KEYCODE_BACK"})  # the only keys the launcher sends
MAX_BATTLE_PRESSES, MAX_MENU_TRIES, MAX_MENU_RETRIES = 3, 4, 2
SCREEN_ERRORS = (RuntimeError, OSError, subprocess.SubprocessError)  # AdbError is a RuntimeError


def agent_running() -> bool:
    """True if the live agent process recorded in runs/live.pid is alive."""
    return pid_alive(AGENT_PID)


def agent_checkpoint(cfg: dict) -> str:
    """The checkpoint the agent should load: config "ckpt" if it is a valid repo checkpoint, else BC's."""
    for ckpt in (cfg.get("ckpt", DEFAULT_CKPT), FALLBACK_CKPT):
        try:
            resolve_checkpoint_path(ckpt)
        except CheckpointError:
            continue
        return ckpt
    msg = "no usable checkpoint: expected checkpoints/ppo/final.pt or checkpoints/bc/final.pt"
    raise SystemExit(msg)


def start_agent(cfg: dict, serial: str, dry_run: bool) -> str:
    """Start `live.play` detached (logging to logs/live_auto.log) and return the checkpoint it uses."""
    ckpt = agent_checkpoint(cfg)
    deck = str(cfg.get("deck", "auto"))
    reserve = float(cfg.get("reserve", 0))
    cmd = [sys.executable, "-u", "-m", "live.play", "--ckpt", ckpt, "--no-window", "--serial", validate_serial(serial)]
    cmd += ["--deck", deck, "--dismiss-tutorial", "--reserve", f"{reserve:g}"] + (["--dry-run"] if dry_run else [])
    (ROOT / "logs").mkdir(exist_ok=True)
    # The child gets its own copy of the log descriptor, so this handle can be closed straight away.
    with (ROOT / "logs" / "live_auto.log").open("a") as log:
        # This repo's own module under the current interpreter; every argument is validated above.
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)  # noqa: S603
    AGENT_PID.write_text(str(proc.pid))  # mark it running at once, so a second click cannot start a duplicate
    return ckpt


TEMPLATE_NAME_RE = re.compile(r"[a-z0-9_]{1,40}")  # file names under templates/ui/


def _config_error(msg: str) -> SystemExit:
    return SystemExit(f"config/launcher.json: {msg}")


def load_config(path: Path = ROOT / "config" / "launcher.json") -> dict:
    """Read and check config/launcher.json before anything in it reaches a file path or adb.

    Checked: it is an object; the activity name; tap coordinates (bounded integers); template names
    (plain names, so `templates/ui/<name>.png` cannot point elsewhere) with 4-number regions; the
    deck ("auto" or known card ids) and the elixir reserve (0-10) that are passed to the agent.
    """
    cfg = json.loads(path.read_text())
    if not isinstance(cfg, dict):
        msg = "must be a JSON object"
        raise _config_error(msg)
    if not ACTIVITY_RE.fullmatch(str(cfg.get("activity", ""))):
        msg = f"invalid activity {cfg.get('activity')!r}"
        raise _config_error(msg)
    taps, templates = cfg.get("taps", {}), cfg.get("templates", {})
    if not isinstance(taps, dict) or not isinstance(templates, dict):
        msg = "taps and templates must be objects"
        raise _config_error(msg)
    _check_taps(taps)
    _check_templates(templates)
    _check_agent_options(cfg)
    return cfg


def _check_taps(taps: dict) -> None:
    for name, xy in taps.items():
        if not (isinstance(xy, list) and len(xy) == 2):
            msg = f"tap {name!r} must be [x, y]"
            raise _config_error(msg)
        taps[name] = [screen_coord(xy[0]), screen_coord(xy[1])]


def _check_templates(templates: dict) -> None:
    for name, region in templates.items():
        if not TEMPLATE_NAME_RE.fullmatch(str(name)):
            msg = f"template name {name!r} must be a plain lower-case name"
            raise _config_error(msg)
        if not (isinstance(region, list) and len(region) == 4):
            msg = f"template {name!r} region must be [x0, y0, x1, y1]"
            raise _config_error(msg)
        templates[name] = [screen_coord(v) for v in region]


def _check_agent_options(cfg: dict) -> None:
    """The deck and elixir reserve that start_agent passes on to live.play."""
    deck = str(cfg.get("deck", "auto"))
    if deck != "auto" and not all(c in CARD_IDS for c in deck.split(",")):
        msg = f"deck must be 'auto' or known card ids, got {deck!r}"
        raise _config_error(msg)
    reserve = cfg.get("reserve", 0)
    if isinstance(reserve, bool) or not isinstance(reserve, (int, float)) or not 0 <= reserve <= 10:
        msg = f"reserve must be an elixir amount in [0, 10], got {reserve!r}"
        raise _config_error(msg)


class Launcher:
    """Drives the game's menus, one recognised screen per step, until a training match is on screen.

    Every button it may press is recognised by template first. On the home screen it presses Battle
    only while the "Training Progress" banner is visible (Battle then starts a tutorial training
    match); otherwise it goes through the side menu to Training Camp and never presses Battle.
    """

    def __init__(
        self, a: argparse.Namespace, cfg: dict, serial: str, cal: Calibration, matcher: Matcher, cap: Capture
    ) -> None:
        """Hold the device, geometry and matcher the launcher steps act through."""
        self.a, self.cfg, self.serial, self.cal, self.m, self.cap = a, cfg, validate_serial(serial), cal, matcher, cap
        self.ckpt = cfg.get("ckpt", "?")
        self.tried_camp = self.battle_presses = 0
        self.menu_tapped = False
        self.sleep = time.sleep  # replaced in tests

    # ------------------------------------------------------------------ device actions
    def tap(self, name: str) -> None:
        """Tap a configured button (coordinates validated by load_config)."""
        x, y = self.cfg["taps"][name]
        self.tap_xy(x, y)

    def tap_xy(self, x: float, y: float) -> None:
        """Tap a screen point given in validated device pixels."""
        adb("shell", "input", "tap", str(screen_coord(x)), str(screen_coord(y)), serial=self.serial)

    def key(self, code: str) -> None:
        """Send an allow-listed Android key event."""
        if code not in KEYCODES:
            msg = f"key {code!r} is not allowed"
            raise ValueError(msg)
        adb("shell", "input", "keyevent", code, serial=self.serial)

    def save_debug(self, img: np.ndarray, name: str) -> None:
        """Best-effort: keep a screenshot in runs/ for debugging."""
        with contextlib.suppress(cv2.error, OSError):
            cv2.imwrite(str(ROOT / "runs" / name), img)

    # ------------------------------------------------------------------ flow
    def prepare_agent(self) -> None:
        """(Re)start the agent; it is also the dashboard's live feed and only taps during a battle."""
        if self.a.restart_agent and agent_running():
            LIVE_STOP.touch()
            t_stop = time.time()
            while agent_running() and time.time() - t_stop < 5:
                self.sleep(0.2)
        if not agent_running():
            self.ckpt = start_agent(self.cfg, self.serial, self.a.dry_run)

    def run(self) -> int:
        """Open the game and step through its screens; returns the process exit code."""
        self.prepare_agent()
        status("opening", "Opening Clash Royale on the phone")
        self.key("KEYCODE_WAKEUP")
        adb("shell", "am", "start", "-n", self.cfg["activity"], serial=self.serial)
        t_end, img = time.time() + self.a.timeout, None
        while time.time() < t_end:
            try:
                img = self.cap.grab()
            except SCREEN_ERRORS as e:
                status("waiting", f"Could not read the screen yet ({e})")
                self.sleep(1)
                continue
            code = self.step(img)
            if code is not None:
                return code
        if img is not None:
            self.save_debug(img, "launcher_debug.png")
        status(
            "error",
            "Timed out on a screen I don't recognise (saved to runs/launcher_debug.png). "
            "Clear it on the phone, then press Start match again.",
        )
        return 1

    def step(self, img: np.ndarray) -> int | None:
        """Act on one screen: an exit code when finished, None to keep going."""
        handlers = (
            self._battle,
            self._result_screen,
            self._training_confirm,
            self._side_menu,
            self._menu_retry,
            self._home_screen,
            self._other_tab,
        )
        for handler in handlers:
            handled, code = handler(img)
            if handled:
                return code
        status("waiting", "Waiting for a screen I recognise (loading, or a pop-up I won't press)")
        self.sleep(1)
        return None

    # ------------------------------------------------------------------ one handler per screen
    def _battle(self, img: np.ndarray) -> tuple[bool, int | None]:
        """Arena, tutorial dialog or elixir bar on screen: hand over to the agent."""
        scr = screen_state(img, self.cal.for_image(img), self.cfg.get("tutorial_dialog_roi"))
        if not (scr["arena"] or scr["dialog"] or scr["hud"]):
            return False, None
        if not agent_running():
            self.ckpt = start_agent(self.cfg, self.serial, self.a.dry_run)
        mode = " in dry-run (no taps)." if self.a.dry_run else "."
        status("in_battle", f"Match started. The agent ({self.ckpt}) is playing{mode}")
        return True, 0

    def _result_screen(self, img: np.ndarray) -> tuple[bool, int | None]:
        if not self.m.has(img, "result_ok"):
            return False, None
        status("menu", "Closing the last match's result screen")
        self.tap("result_ok")
        self.sleep(3)
        return True, None

    def _training_confirm(self, img: np.ndarray) -> tuple[bool, int | None]:
        if not self.m.has(img, "training_confirm", 0.85):
            return False, None
        status("menu", "Training Camp asks 'start a training match?': pressing OK (no rewards, not multiplayer)")
        self.tap("training_confirm_ok")
        self.sleep(4)
        return True, None

    def _camp_scores(self, img: np.ndarray) -> tuple[float, float, tuple[int, int] | None]:
        """Training Camp entry scores (unlocked, locked) anywhere in the side menu panel."""
        panel = self.cfg.get("menu_panel", [0, 250, self.cfg["frame_size"][0], 2300])
        camp_on, camp_xy = self.m.locate(img, "menu_training_camp", panel)
        camp_off, _ = self.m.locate(img, "menu_training_camp_locked", panel)
        return camp_on, camp_off, camp_xy

    def _side_menu(self, img: np.ndarray) -> tuple[bool, int | None]:
        """Side menu open: press Training Camp, or stop if it is still locked."""
        camp_on, camp_off, camp_xy = self._camp_scores(img)
        if max(camp_on, camp_off) < 0.8:  # the two button states score ~0.87 on each other
            return False, None
        self.menu_tapped = False
        if camp_off > camp_on or camp_xy is None:
            status(
                "error", "Training Camp is still locked in the menu. Not pressing Battle (it would start multiplayer)."
            )
            self.key("KEYCODE_BACK")
            return True, 2
        sx, sy = img.shape[1] / self.cfg["frame_size"][0], img.shape[0] / self.cfg["frame_size"][1]
        status("menu", f"Side menu open: pressing Training Camp at ({camp_xy[0]}, {camp_xy[1]})")
        self.tap_xy(camp_xy[0] * sx, camp_xy[1] * sy)
        self.sleep(2.5)
        return True, None

    def _menu_retry(self, img: np.ndarray) -> tuple[bool, int | None]:
        """Menu pressed last step but no Training Camp entry found: close it and retry, or give up."""
        if not self.menu_tapped:
            return False, None
        self.menu_tapped = False  # pressing the menu button again would just close the menu
        self.save_debug(img, "launcher_menu_debug.png")
        self.key("KEYCODE_BACK")
        if self.tried_camp >= MAX_MENU_RETRIES:
            camp_on, camp_off, _ = self._camp_scores(img)
            status(
                "error",
                "Opened the side menu but could not find the Training Camp entry "
                f"(best scores: camp {camp_on:.2f}, locked {camp_off:.2f}). Not pressing Battle. "
                "What the menu looked like: runs/launcher_menu_debug.png",
            )
            return True, 2
        self.sleep(1.5)
        return True, None

    def _home_screen(self, img: np.ndarray) -> tuple[bool, int | None]:
        """Home screen: Battle only while the training banner shows; otherwise open the side menu."""
        if not self.m.has(img, "home_nav"):
            return False, None
        if self.m.has(img, "training_banner"):
            if self.battle_presses >= MAX_BATTLE_PRESSES:
                status(
                    "error",
                    f"Pressed Battle {MAX_BATTLE_PRESSES} times and no match started. The game's tutorial probably "
                    "wants another step first (follow the pointing hand on the phone), then press Start match again.",
                )
                return True, 2
            self.battle_presses += 1
            status("menu", "Home screen with the Training Progress banner: pressing Battle (a training match)")
            self.tap("battle_button")
            self.sleep(4)
            return True, None
        # Tutorial finished: Battle now means multiplayer, so use Training Camp from the menu instead.
        if self.tried_camp >= MAX_MENU_TRIES:
            self.save_debug(img, "launcher_debug.png")
            status(
                "error",
                f"Opened the menu {MAX_MENU_TRIES} times but no training match started. Not pressing Battle. "
                "Check the phone (screenshot in runs/launcher_debug.png).",
            )
            return True, 2
        self.tried_camp += 1
        status("menu", "No training banner, so not pressing Battle. Opening the side menu for Training Camp")
        self.tap("menu_button")
        self.menu_tapped = True
        self.sleep(2)
        return True, None

    def _other_tab(self, img: np.ndarray) -> tuple[bool, int | None]:
        if not self.m.has(img, "nav_battle_tab", 0.8):
            return False, None
        status("menu", "Another menu tab is open: switching to the Battle tab (the home screen)")
        self.tap("nav_battle_tab")
        self.sleep(2.5)
        return True, None


def main() -> int:
    """CLI entry point; returns the process exit code."""
    ap = argparse.ArgumentParser(description="Open Clash Royale and start a Training Camp match.")
    ap.add_argument("--serial")
    ap.add_argument("--dry-run", action="store_true", help="start the agent in dry-run (no card taps)")
    ap.add_argument("--timeout", type=positive_float, default=150)
    ap.add_argument(
        "--restart-agent",
        action="store_true",
        help="restart a running agent (needed after labelling new card templates)",
    )
    a = ap.parse_args()
    try:
        cfg = load_config()
        serial = pick_serial(a.serial or cfg.get("serial"))
    except (SystemExit, ValueError, OSError, json.JSONDecodeError) as e:
        status("error", str(e))
        return 1
    # Only one Start match at a time: a second click must not fight the first.
    if not acquire_pidfile(LAUNCHER_PID):
        print("[launcher] another Start match is already in progress; leaving it alone", flush=True)
        return 0
    try:
        return Launcher(a, cfg, serial, Calibration.load(), Matcher(cfg), ScreencapCapture(serial)).run()
    except (AdbError, OSError, ValueError, subprocess.SubprocessError) as e:  # tell the dashboard, not just stderr
        status("error", f"Start match failed: {e}")
        return 1
    finally:
        LAUNCHER_PID.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
