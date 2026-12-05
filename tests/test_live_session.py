"""The live loop without a phone: real perception on a synthetic battle frame, and one full
capture -> perceive -> policy -> log -> publish iteration of LiveSession with fake devices.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from agent.model import Policy
from dashboard import data
from live import perception, play
from live.calibrate import Calibration

CAL = Calibration(
    {
        "arena_corners": [[40, 200], [1040, 200], [1040, 1800], [40, 1800]],
        "hand_slots": [[300, 2050], [500, 2050], [700, 2050], [900, 2050]],
        "elixir_bar": [[260, 2250], [1000, 2250]],
        "image_size": [1080, 2400],
        "device_size": [1080, 2400],
    }
)
DECK = ["knight", "archers", "giant", "fireball"]


def hsv_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
    px = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(px[0]), int(px[1]), int(px[2])


def battle_frame(enemies: list[tuple[float, float]]) -> np.ndarray:
    """A frame with river water, a full elixir bar and crimson level badges at the given tiles."""
    img = np.zeros((2400, 1080, 3), np.uint8)
    (x0, y0), (x1, y1) = CAL.tile_to_px(0, 16.2), CAL.tile_to_px(18, 17.3)
    cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), hsv_bgr(96, 220, 220), -1)
    (ex0, ey), (ex1, _) = CAL.elixir
    cv2.rectangle(img, (int(ex0) - 5, int(ey) - 6), (int(ex1) + 5, int(ey) + 6), hsv_bgr(150, 200, 200), -1)
    tile_w = abs(CAL.tile_to_px(1, 16)[0] - CAL.tile_to_px(0, 16)[0])
    side = int(0.55 * tile_w)
    for tx, ty in enemies:
        cx, cy = CAL.tile_to_px(tx, ty - 1.3)  # badges float above the troop's feet
        half = side / 2
        top_left, bottom_right = (int(cx - half), int(cy - half)), (int(cx + half), int(cy + half))
        cv2.rectangle(img, top_left, bottom_right, hsv_bgr(176, 230, 230), -1)
    return img


def test_perceiver_reads_a_synthetic_battle_frame():
    img = battle_frame([(9.0, 12.0), (5.0, 20.0)])
    scr = perception.screen_state(img, CAL)
    assert scr["arena"]
    assert scr["hud"]
    per = perception.Perceiver(CAL, DECK)
    p = per(img)
    assert p["elixir"] >= 9.0
    assert len(p["units"]) == 2
    assert all(u["side"] == "enemy" for u in p["units"])
    assert {round(u["x"]) for u in p["units"]} == {9, 5}
    assert all(u["card"] == "skeletons" for u in p["units"])  # not bunched: reported as a cheap troop
    assert perception.draw_perception(img, p, fps=10.0).shape == img.shape


def test_bunched_badges_are_reported_as_spell_worthy():
    pts = [(9.0 + dx, 12.0 + dy) for dx in (-1, 0, 1) for dy in (-0.8, 0.8)]
    units = perception.enemy_units(battle_frame(pts), CAL)
    assert len(units) >= 5
    assert any(u["card"] == "knight" for u in units)


def test_destroyed_princess_tower_stays_destroyed():
    per = perception.Perceiver(CAL, DECK)
    per.towers["enemy"][0] = 0.0
    per._update_towers(np.zeros((2400, 1080, 3), np.uint8), CAL)
    assert per.towers["enemy"][0] == 0.0


# --------------------------------------------------------------------------- one LiveSession iteration
class FakeCapture:
    name = "screencap"

    def __init__(self, on_grab=None) -> None:
        self.on_grab, self.closed = on_grab, False

    def grab(self) -> np.ndarray:
        if self.on_grab:
            self.on_grab()
        return np.zeros((2400, 1080, 3), np.uint8)

    def close(self) -> None:
        self.closed = True


class FakePerceiver:
    """Always sees a battle: full hand, 8 elixir, one enemy troop on my side."""

    unit_source = "badges"

    def __init__(self) -> None:
        self.towers = {"my": [1.0, 1.0, 1.0], "enemy": [1.0, 1.0, 1.0]}
        self.resets = 0

    def reset_clock(self) -> None:
        self.resets += 1

    def __call__(self, img: np.ndarray) -> dict:
        return {
            "elixir": 8.0,
            "hand": list(DECK),
            "hand_scores": [0.9] * 4,
            "next_card": "musketeer",
            "time": 12.0,
            "towers": {k: list(v) for k, v in self.towers.items()},
            "units": [{"card": "knight", "side": "enemy", "x": 9.0, "y": 22.0, "hp": 1.0, "box": [0, 0, 1, 1]}],
            "perceive_ms": 1.0,
            "cal": CAL,
        }


class FakeStreamer:
    ok, port = True, 8502

    def __init__(self) -> None:
        self.pushed: list[str] = []

    def push(self, name: str, img: np.ndarray, quality: int = 78) -> None:
        self.pushed.append(name)

    def close(self) -> None:
        self.ok = False


@pytest.fixture
def session(tmp_path, monkeypatch):
    for name in ("LIVE_LOG", "LIVE_FRAME", "LIVE_STATE", "LIVE_PID", "LIVE_STOP"):
        monkeypatch.setattr(play, name, tmp_path / getattr(play, name).name)
    monkeypatch.setattr(play, "screen_state", lambda *a, **k: {"arena": True, "hud": True, "dialog": False})
    torch.manual_seed(0)
    s = object.__new__(play.LiveSession)  # skip __init__: it would look for a phone
    s.a = play._build_arg_parser().parse_args(["--ckpt", "x.pt", "--dry-run", "--no-window", "--publish-hz", "100"])
    s.policy, s.meta = Policy().eval(), {"phase": "test"}
    s.cap, s.tapper, s.cal0 = FakeCapture(), None, CAL
    s.per, s.dialog_roi, s.dialog_tap = FakePerceiver(), None, None
    s.clock, s.paused, s.map_probs, s.map_card = play._LoopClock(), False, None, None
    s.streamer = FakeStreamer()
    return s


def test_one_live_iteration_decides_logs_and_publishes(session):
    fr = session.step()
    assert fr.in_battle
    assert fr.obs_t is not None
    assert fr.row["in_battle"]
    assert fr.row["screen"] == "battle"
    assert not fr.row["tapped"]
    assert set(fr.row["latency_ms"]) == {"capture", "perceive", "model", "act", "total"}
    view = session._render(fr)
    assert view.shape == fr.img.shape
    session.clock.last_map = session.clock.last_stream = 0.0
    session._push_streams(view, fr)
    assert set(session.streamer.pushed) == {"phone", "map"}
    session._publish(view, fr)
    published = json.loads(play.LIVE_STATE.read_text())
    clean = data.sanitize_live_state(published)  # what the agent writes is exactly what the dashboard accepts
    assert clean["hand"] == DECK
    assert clean["mode"] == "DRY-RUN"
    assert len(clean["probs"]) == 5
    if session.map_probs is not None:
        assert len(clean["tile_probs"]) == 576
        assert clean["tile_best"] == published["tile_best"]


def test_live_run_loop_stops_on_the_stop_file_and_cleans_up(session):
    session.cap = FakeCapture(on_grab=lambda: play.LIVE_STOP.touch())
    session.run()
    rows = [json.loads(line) for line in play.LIVE_LOG.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["dry_run"] is True
    assert play.LIVE_PID.exists()
    session.close()
    assert not play.LIVE_PID.exists()
    assert session.cap.closed
    assert not session.streamer.ok


def test_paused_session_draws_a_banner_and_never_acts(session):
    session.paused = True
    session.a.dry_run = False
    session.tapper = SimpleNamespace(tap=lambda *a: pytest.fail("a paused agent must not tap"))
    fr = session.step()
    if fr.action > 0:
        assert fr.skip == "paused"
    assert session._render(fr).shape == fr.img.shape


class RecordingTapper:
    def __init__(self) -> None:
        self.taps: list[tuple[float, float]] = []

    def tap(self, x: float, y: float) -> None:
        self.taps.append((x, y))


@pytest.mark.parametrize(("reason", "expected_taps"), [(None, 2), ("slot 1 now holds giant", 0)])
def test_tap_is_cancelled_when_the_fresh_frame_disagrees(reason, expected_taps):
    a = play._build_arg_parser().parse_args(["--ckpt", "x.pt", "--min-interval", "0", "--tap-gap", "0"])
    p = {"elixir": 9.0, "hand": list(DECK), "units": []}
    cap = SimpleNamespace(grab=lambda: battle_frame([]))  # full elixir bar on the fresh frame
    tapper = RecordingTapper()
    tapped, skip, card, _, _ = play._commit_action(1, p, a, False, 0.0, cap, CAL, tapper, lambda *_: reason)
    assert card == "knight"
    assert len(tapper.taps) == expected_taps
    assert tapped is (reason is None)
    assert skip == reason


def test_live_session_rechecks_battle_and_hand(session, monkeypatch):
    session.per.hand = SimpleNamespace(match=lambda crop: ("giant", 0.9))
    assert session.still_valid(np.zeros((2400, 1080, 3), np.uint8), 0, "knight") == "slot 1 now holds giant"
    assert session.still_valid(np.zeros((2400, 1080, 3), np.uint8), 2, "giant") is None
    monkeypatch.setattr(play, "screen_state", lambda *a, **k: {"arena": False, "hud": False, "dialog": False})
    assert session.still_valid(np.zeros((2400, 1080, 3), np.uint8), 0, "knight") == "battle no longer on screen"


def test_a_second_live_agent_refuses_to_start(session):
    play.LIVE_PID.write_text(str(os.getppid()))  # another live process holds the agent lock
    with pytest.raises(SystemExit, match="already running"):
        session.run()


def test_session_start_up_opens_everything_and_cleans_up_on_failure(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(play, "load_policy", lambda path, dev: (Policy().eval(), {"phase": "test"}))
    monkeypatch.setattr(play, "pick_serial", lambda s=None: "emulator-5554")
    monkeypatch.setattr(play, "open_capture", lambda serial, prefer: opened.append("cap") or FakeCapture())
    monkeypatch.setattr(play, "Perceiver", lambda cal, deck: FakePerceiver())
    monkeypatch.setattr(play, "Streamer", lambda: FakeStreamer())
    monkeypatch.setattr(play, "LIVE_PID", tmp_path / "live.pid")
    a = play._build_arg_parser().parse_args(["--ckpt", "x.pt", "--dry-run", "--deck", "knight,archers"])
    monkeypatch.setattr(play.Calibration, "load", staticmethod(lambda: CAL))
    s = play.LiveSession(a)
    assert opened == ["cap"]
    assert s.tapper is None
    assert s.streamer.pushed == ["map"]
    s.close()

    def broken_calibration():
        msg = "config/calibration.json"
        raise FileNotFoundError(msg)

    monkeypatch.setattr(play.Calibration, "load", staticmethod(broken_calibration))
    with pytest.raises(FileNotFoundError):
        play.LiveSession(a)  # the capture opened before the failure is closed again


def test_waits_for_a_new_scrcpy_frame(session):
    session.cap = SimpleNamespace(name="scrcpy", frame_time=5.0)
    session.clock.last_frame = 4.0
    session._wait_for_new_frame()
    assert session.clock.last_frame == 5.0


def test_tutorial_bubbles_are_dismissed_at_a_limited_rate(session):
    taps = []
    session.a.dismiss_tutorial = True
    session.tapper = SimpleNamespace(tap=lambda x, y: taps.append((x, y)))
    session.dialog_tap = [540, 1800]
    fr = play._Frame(img=np.zeros((4, 4, 3), np.uint8), p={}, scr={"dialog": True}, in_battle=False)
    session._dismiss_tutorial(fr)
    session._dismiss_tutorial(fr)  # too soon: no second tap
    assert taps == [(540, 1800)]


def test_unrecognised_hand_cards_are_saved_for_labelling(session, tmp_path, monkeypatch):
    monkeypatch.setattr(play, "UNLABELED", tmp_path / "unlabeled")
    p = {"hand": ["knight", None, None, "giant"], "cal": CAL}
    fr = play._Frame(img=np.zeros((2400, 1080, 3), np.uint8), p=p, scr={}, in_battle=True)
    session._save_unlabeled(fr)
    assert len(list((tmp_path / "unlabeled").glob("*.png"))) == 2
    assert session.clock.n_unlabeled == 2


def test_act_runs_the_tile_head_only_for_cards_played():
    torch.manual_seed(0)
    policy = Policy().eval()
    obs = torch.zeros(6, 399)
    mask = torch.zeros(6, 2305, dtype=torch.bool)
    mask[:, 0] = True  # only "wait" is legal: no row can play
    actions, _, conf = policy.act(obs, mask)
    assert (actions == 0).all()
    assert (conf == 0).all()
    mask[:, 1:] = True
    mask[:, 0] = False  # waiting is illegal: every row plays
    actions, _, conf = policy.act(obs, mask)
    assert (actions > 0).all()
    assert ((conf > 0) & (conf <= 1)).all()
