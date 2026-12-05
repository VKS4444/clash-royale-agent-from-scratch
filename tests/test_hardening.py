"""Hardening: argument and config validation, untrusted-file handling, the launcher's safety rules
and the local video server. None of these need a phone or the simulator.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from streamlit.testing.v1 import AppTest

from agent import common, train_ppo
from agent.common import CheckpointError, load_checkpoint, validate_config
from dashboard import data
from live import device, launcher, locks, play, stream

REPO = Path(__file__).resolve().parent.parent
APP = str(REPO / "dashboard" / "app.py")


# --------------------------------------------------------------------------- checkpoint config
@pytest.mark.parametrize(
    ("config", "message"),
    [
        (None, "must be a dict"),
        (7, "must be a dict"),
        ({"d": True}, "must be an int"),
        ({"d": 4}, "must be an int"),
        ({"layers": 1.5}, "must be an int"),
        ({"d": 130, "heads": 4}, "divisible"),
        ({"dropout": float("nan")}, "dropout"),
        ({"dropout": 1.0}, "dropout"),
        ({"d": 1024, "layers": 12, "ff": 8192}, "parameters"),
        ({"__class__": "os.system"}, "unexpected config keys"),
        ({"d": None}, "must be an int"),
        ({"ff": None}, "must be an int"),
    ],
)
def test_validate_config_rejects_bad_architectures(config, message):
    with pytest.raises(CheckpointError, match=message):
        validate_config(config)


def test_validate_config_accepts_the_shipped_architecture():
    assert validate_config({"d": 128, "layers": 3, "heads": 4, "ff": 512, "dropout": 0.0})["d"] == 128


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "ROOT", tmp_path)
    return tmp_path


def test_checkpoint_with_non_tensor_weights_or_bad_meta_is_refused(repo):
    torch.save({"model": {"w": [1, 2, 3]}, "config": {}}, repo / "a.pt")
    with pytest.raises(CheckpointError, match="tensors"):
        load_checkpoint(repo / "a.pt")
    torch.save({"model": {"w": torch.zeros(1)}, "config": {}, "meta": ["x"]}, repo / "b.pt")
    with pytest.raises(CheckpointError, match="meta"):
        load_checkpoint(repo / "b.pt")
    torch.save({"model": {"w": torch.zeros(1)}, "config": None}, repo / "c.pt")
    with pytest.raises(CheckpointError, match="must be a dict"):
        load_checkpoint(repo / "c.pt")


def test_oversized_checkpoint_is_refused_before_loading(repo, monkeypatch):
    torch.save({"model": {"w": torch.zeros(64)}}, repo / "big.pt")
    monkeypatch.setattr(common, "MAX_CHECKPOINT_BYTES", 16)
    with pytest.raises(CheckpointError, match="limit"):
        load_checkpoint(repo / "big.pt")


# --------------------------------------------------------------------------- CLI argument types
@pytest.mark.parametrize("bad", ["../escape", "a/b", ".hidden", "", "x" * 65, "run name"])
def test_run_names_cannot_leave_the_checkpoint_folder(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        common.run_name(bad)


def test_run_dir_stays_inside_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "CKPT", tmp_path / "checkpoints")
    assert common.run_dir("ppo-2") == tmp_path / "checkpoints" / "ppo-2"
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "link").symlink_to(tmp_path)  # a run folder that points elsewhere
    with pytest.raises(CheckpointError, match="escapes"):
        common.run_dir("link")


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        (common.positive_int, "0"),
        (common.positive_int, "x"),
        (common.non_negative_int, "-1"),
        (common.positive_float, "nan"),
        (common.positive_float, "-0.1"),
        (common.non_negative_float, "inf"),
        (common.fraction, "1.5"),
        (common.fraction, "nan"),
        (common.json_out_name, "../x.json"),
        (common.json_out_name, "x.txt"),
    ],
)
def test_numeric_and_file_name_arguments_are_validated(kind, value):
    with pytest.raises(argparse.ArgumentTypeError):
        kind(value)


def test_ppo_cli_rejects_impossible_settings():
    with pytest.raises(SystemExit):
        train_ppo.parse_args(["--envs", "1", "--selfplay-epochs", "1"])  # self-play needs two env groups
    with pytest.raises(SystemExit):
        train_ppo.parse_args(["--bot-epochs", "0", "--selfplay-epochs", "0"])
    with pytest.raises(SystemExit):
        train_ppo.parse_args(["--run", "../../tmp"])
    assert train_ppo.parse_args(["--bot-epochs", "1", "--selfplay-epochs", "0"]).run == "ppo"


def test_play_cli_bounds_the_elixir_reserve():
    ap = play._build_arg_parser()
    assert ap.parse_args(["--ckpt", "x.pt", "--reserve", "3"]).reserve == 3.0
    with pytest.raises(SystemExit):
        ap.parse_args(["--ckpt", "x.pt", "--reserve", "11"])


@pytest.mark.parametrize(("args", "message"), [(["http://evil"], "https"), ([None, "main"], "40-character")])
def test_simulator_setup_refuses_unpinned_sources(args, message):
    url = args[0] or "https://github.com/Tamoura/clash-royale-clone.git"
    cmd = ["bash", str(REPO / "scripts" / "setup_sim.sh"), url, *args[1:]]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    assert out.returncode == 1
    assert message in out.stderr


# --------------------------------------------------------------------------- dashboard inputs
@pytest.mark.parametrize("url", ["http://[", "http://[::1", "http://127.0.0.1:99999", "javascript:alert(1)"])
def test_malformed_stream_urls_are_dropped_not_raised(url):
    assert data.safe_stream_url(url) is None


def test_live_state_with_wrong_types_is_cleaned():
    state = {
        "ts": 1.0,
        "action": "1; drop",
        "probs": [0.5, "x", 0, 0, 0],
        "hand": ["knight", {"a": 1}, None, None],
        "tile_card": "<b>knight</b>",
        "elixir": 12,
        "towers": {"my": [1.0, 2.0]},
        "mode": "LIVE",
    }
    clean = data.sanitize_live_state(state)
    assert clean == {"ts": 1.0, "mode": "LIVE"}
    assert data.sanitize_live_state({"action": 1}) is None  # no timestamp
    assert data.sanitize_live_state(["not", "a", "dict"]) is None


def test_jsonl_reader_reads_only_a_bounded_tail(tmp_path, monkeypatch):
    p = tmp_path / "big.jsonl"
    p.write_text("\n".join(json.dumps({"i": i}) for i in range(1000)) + "\n" + json.dumps({"x": "y" * 200}))
    monkeypatch.setattr(data, "MAX_JSONL_BYTES", 400)
    monkeypatch.setattr(data, "MAX_LINE_BYTES", 100)
    rows = data.read_jsonl(p)
    assert rows
    assert rows[-1] == {"i": 999}
    assert all("x" not in r for r in rows)
    assert len(rows) < 50


def test_top_tiles_is_the_text_version_of_the_map():
    probs = np.zeros(576)
    probs[20 * 18 + 4] = 0.7
    probs[5] = 0.2
    top = data.top_tiles(probs.tolist(), k=2)
    assert top.iloc[0].to_dict() == {"Column": 4, "Row": 20, "Probability": 0.7}
    assert top.iloc[1]["Column"] == 5


def test_start_match_is_refused_while_a_launcher_runs(tmp_path, monkeypatch):
    pidfile = tmp_path / "launcher.pid"
    pidfile.write_text(str(os.getpid()))  # this test process: certainly alive
    monkeypatch.setattr(data, "LAUNCHER_PID", pidfile)
    monkeypatch.setenv(data.CONTROLS_ENV, "1")

    def no_spawn(*a, **k):
        msg = "a second launcher must not be started"
        raise AssertionError(msg)

    monkeypatch.setattr(subprocess, "Popen", no_spawn)
    at = AppTest.from_file(APP, default_timeout=60).run()
    next(b for b in at.button if b.label == "Start match").click().run()
    assert not at.exception
    assert data.launcher_running()


def test_live_updates_can_be_paused():
    at = AppTest.from_file(APP, default_timeout=60).run()
    toggle = next(t for t in at.toggle if t.label == "Pause live updates")
    toggle.set_value(True).run()
    assert not at.exception
    assert at.toggle[0].value is True


# --------------------------------------------------------------------------- phone access
@pytest.mark.parametrize("serial", ["RZCX904D1QV", "emulator-5554", "192.168.1.5:5555"])
def test_real_adb_serials_are_accepted(serial):
    assert device.validate_serial(serial) == serial


@pytest.mark.parametrize("serial", ["a; reboot", "$(id)", "x y", "", "a" * 65, None])
def test_shell_metacharacters_never_reach_adb(serial):
    with pytest.raises(ValueError):
        device.validate_serial(serial)


def test_tap_coordinates_are_bounded_integers():
    assert device.screen_coord(540.7) == 540
    for bad in (-1, 99999):
        with pytest.raises(ValueError):
            device.screen_coord(bad)


def test_screencap_decoding_checks_the_header():
    w, h = 4, 2
    good = struct.pack("<III", w, h, 1) + bytes(w * h * 4)
    assert device.decode_screencap(good).shape == (h, w, 3)
    for raw in (b"", struct.pack("<III", 0, 2, 1), struct.pack("<III", 99999, 2, 1), good[:-1]):
        with pytest.raises(RuntimeError):
            device.decode_screencap(raw)


# --------------------------------------------------------------------------- launcher safety
def test_launcher_config_rejects_shell_text_in_the_activity(tmp_path):
    cfg = json.loads((REPO / "config" / "launcher.json").read_text())
    assert launcher.load_config(REPO / "config" / "launcher.json")["activity"] == cfg["activity"]
    bad = tmp_path / "l.json"
    bad.write_text(json.dumps({**cfg, "activity": "x/y; reboot"}))
    with pytest.raises(SystemExit, match="activity"):
        launcher.load_config(bad)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"templates": {"../../etc/x": [0, 0, 1, 1]}}, "template name"),
        ({"templates": {"ok": [0, 0, 1]}}, "region"),
        ({"deck": "knight,$(reboot)"}, "deck"),
        ({"reserve": 99}, "reserve"),
        ({"taps": []}, "objects"),
    ],
)
def test_launcher_config_values_are_validated(tmp_path, change, message):
    cfg = json.loads((REPO / "config" / "launcher.json").read_text())
    bad = tmp_path / "l.json"
    bad.write_text(json.dumps({**cfg, **change}))
    with pytest.raises(SystemExit, match=message):
        launcher.load_config(bad)
    bad.write_text("[1, 2]")
    with pytest.raises(SystemExit, match="object"):
        launcher.load_config(bad)


def test_pidfile_lock_is_exclusive_and_recovers_from_a_crash(tmp_path):
    lock = tmp_path / "launcher.pid"
    assert locks.acquire_pidfile(lock)
    lock.write_text(str(os.getppid()))  # now held by another live process (pytest's parent)
    assert not locks.acquire_pidfile(lock)
    lock.write_text("999999999")  # a crashed launcher's leftover
    assert locks.acquire_pidfile(lock)


class FakeMatcher:
    """Pretends the given templates are on screen."""

    def __init__(self, visible: set[str], camp: tuple[float, float] = (0.0, 0.0)) -> None:
        self.visible, self.camp = visible, camp

    def has(self, img, name, thr=0.75):
        return name in self.visible

    def locate(self, img, name, region):
        score = self.camp[0] if name == "menu_training_camp" else self.camp[1]
        return score, (500, 800)


@pytest.fixture
def make_launcher(monkeypatch, tmp_path):
    taps: list = []
    monkeypatch.setattr(launcher, "ROOT", tmp_path)  # debug screenshots go here, never into the repo
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(launcher, "adb", lambda *a, **k: taps.append(a) or "")
    monkeypatch.setattr(launcher, "status", lambda *a: None)
    monkeypatch.setattr(launcher, "screen_state", lambda *a: {"arena": False, "dialog": False, "hud": False})

    def build(visible: set[str], camp: tuple[float, float] = (0.0, 0.0)) -> launcher.Launcher:
        cfg = launcher.load_config(REPO / "config" / "launcher.json")
        cal = play.Calibration.load()
        ns = argparse.Namespace(dry_run=True, restart_agent=False, timeout=1)
        lnch = launcher.Launcher(ns, cfg, "emulator-5554", cal, FakeMatcher(visible, camp), cap=None)
        lnch.sleep = lambda s: None
        lnch.taps = taps
        return lnch

    return build


def _battle_tapped(lnch: launcher.Launcher) -> bool:
    bx, by = lnch.cfg["taps"]["battle_button"]
    return any(a[:3] == ("shell", "input", "tap") and a[3:5] == (str(bx), str(by)) for a in lnch.taps)


def test_home_screen_without_training_banner_never_presses_battle(make_launcher):
    lnch = make_launcher({"home_nav"})
    img = np.zeros((2460, 1080, 3), np.uint8)
    for _ in range(10):
        if lnch.step(img) is not None:
            break
    assert not _battle_tapped(lnch)
    assert lnch.tried_camp >= 1


def test_training_banner_allows_battle_a_bounded_number_of_times(make_launcher):
    lnch = make_launcher({"home_nav", "training_banner"})
    img = np.zeros((2460, 1080, 3), np.uint8)
    codes = [lnch.step(img) for _ in range(launcher.MAX_BATTLE_PRESSES + 1)]
    assert _battle_tapped(lnch)
    assert codes[-1] == 2


def test_locked_training_camp_stops_with_an_error(make_launcher):
    lnch = make_launcher(set(), camp=(0.81, 0.9))
    assert lnch.step(np.zeros((2460, 1080, 3), np.uint8)) == 2
    assert not _battle_tapped(lnch)


def test_launcher_only_sends_allow_listed_keys(make_launcher):
    lnch = make_launcher(set())
    with pytest.raises(ValueError):
        lnch.key("KEYCODE_POWER")


# --------------------------------------------------------------------------- local video server
@pytest.fixture
def streamer():
    s = stream.Streamer(port=0)
    assert s.ok
    yield s
    s.close()


def _get(s: stream.Streamer, path: str, host: str | None = None) -> http.client.HTTPResponse:
    conn = http.client.HTTPConnection("127.0.0.1", s.port, timeout=5)
    conn.putrequest("GET", path, skip_host=True)
    conn.putheader("Host", host or f"127.0.0.1:{s.port}")
    conn.endheaders()
    return conn.getresponse()


def test_stream_serves_frames_with_safe_headers(streamer):
    streamer.push("phone", np.zeros((8, 8, 3), np.uint8))
    r = _get(streamer, "/phone")
    assert r.status == 200
    assert r.getheader("X-Content-Type-Options") == "nosniff"
    assert r.getheader("Cache-Control") == "no-store"
    assert r.read(64).startswith(b"--frame")


def test_stream_rejects_foreign_hosts_and_unknown_paths(streamer):
    assert _get(streamer, "/phone", host="evil.example.com").status == 403  # DNS rebinding
    assert _get(streamer, "/secret").status == 404


def test_stream_refuses_cross_site_embeds(streamer):
    conn = http.client.HTTPConnection("127.0.0.1", streamer.port, timeout=5)
    conn.request("GET", "/phone", headers={"Sec-Fetch-Site": "cross-site", "Referer": "https://evil.example.com/"})
    assert conn.getresponse().status == 403


def test_stream_serves_the_dashboard_opened_as_localhost(streamer):
    # localhost:8501 -> 127.0.0.1:8502 is "cross-site" to a browser, but the page is on this machine
    streamer.push("map", np.zeros((8, 8, 3), np.uint8))
    conn = http.client.HTTPConnection("127.0.0.1", streamer.port, timeout=5)
    conn.request("GET", "/map", headers={"Sec-Fetch-Site": "cross-site", "Referer": "http://localhost:8501/"})
    assert conn.getresponse().status == 200


def test_stream_caps_concurrent_viewers(streamer, monkeypatch):
    for _ in range(stream.MAX_VIEWERS):
        assert streamer.slots.acquire(blocking=False)
    assert _get(streamer, "/phone").status == 503


def test_show_slot_and_dialog_config(tmp_path):
    probs = np.array([0.2, 0.1, 0.6, 0.1, 0.0])
    assert play.show_slot(1 + 2 * play.TILES, probs, True) == 2
    assert play.show_slot(0, probs, True) == 1
    assert play.show_slot(0, probs, False) is None
    assert play.load_dialog_config(tmp_path / "missing.json") == (None, None)


def test_malformed_perception_never_crashes_the_observation_builder():
    from live.obs_builder import OBS_DIM, build_obs, sanitize_state

    junk = {
        "hand": [["knight"], {"a": 1}, "knight", None, "extra"],
        "next_card": ["unhashable"],
        "towers": "not-a-dict",
        "units": [{"card": ["x"], "side": "enemy"}, "junk", {"card": "knight", "side": "enemy", "x": "nan"}] * 200,
        "elixir": float("inf"),
    }
    clean = sanitize_state(junk)
    assert clean["hand"] == [None, None, "knight", None]
    assert clean["next_card"] is None
    assert clean["elixir"] == 0.0
    assert clean["towers"] == {"my": [0.0, 0.0, 0.0], "enemy": [0.0, 0.0, 0.0]}
    assert 0 < len(clean["units"]) <= 256
    assert build_obs(junk).shape == (OBS_DIM,)
    assert sanitize_state(None)["hand"] == [None] * 4


@pytest.mark.sim
def test_simulator_bridge_rejects_malformed_commands_without_stack_traces():
    from sim.env import _Worker

    w = _Worker()
    try:
        for msg, needle in [
            ({"cmd": "step", "actions": [0]}, "init"),
            ({"cmd": "init", "n": 0}, "n must be"),
            ({"cmd": "init", "n": 2, "enemy": "remote"}, "enemy must be"),
            ({"cmd": "init", "n": 2, "player_deck": ["knight"]}, "player_deck"),
        ]:
            w.send(msg)
            with pytest.raises(RuntimeError, match=needle) as e:
                w.recv()
            assert "at " not in str(e.value)
            assert ".ts:" not in str(e.value)
        w.send({"cmd": "init", "n": 2})
        w.recv()
        w.send({"cmd": "reset", "seeds": [1, 2]})
        w.recv()
        w.send({"cmd": "step", "actions": [0, 99999]})
        with pytest.raises(RuntimeError, match=r"actions\[1\]"):
            w.recv()
    finally:
        w.close()


def test_null_numbers_in_live_state_are_dropped():
    clean = data.sanitize_live_state({"ts": 1.0, "elixir": None, "paused": None, "card": None, "tile_probs": None})
    assert "elixir" not in clean
    assert "paused" not in clean
    assert clean["card"] is None
    assert clean["tile_probs"] is None


def test_training_rows_with_missing_or_junk_fields_do_not_crash():
    df = data.training_frame([{"win_rate": 0.5}, {"win_rate": "junk", "phase": "bc"}, {"win_rate": 7}])
    assert len(df) == 1
    assert df.iloc[0]["phase"] == "unknown"
    assert df.iloc[0]["step"] == 0


def test_ppo_loss_is_finite_for_a_single_sample():
    from agent.train_ppo import clipped_policy_loss

    loss, clipfrac = clipped_policy_loss(torch.zeros(1), torch.zeros(1), torch.tensor([0.7]), clip=0.1)
    assert torch.isfinite(loss)
    assert clipfrac == 0.0


def test_lock_file_never_exists_without_its_pid(tmp_path):
    lock = tmp_path / "launcher.pid"
    assert locks.acquire_pidfile(lock)
    assert lock.read_text() == str(os.getpid())
    assert not list(tmp_path.glob(".*.tmp"))  # the temporary file is cleaned up


def test_dashboard_survives_partial_run_files():
    live = [{"latency_ms": {"total": 40}}, {"latency_ms": {"total": "x"}}, {"latency_ms": "bad"}]
    df = data.latency_frame(live)
    assert len(df) == 1
    assert df.iloc[0]["action"] == 0
    assert df.iloc[0]["skip"] is None
    assert data.latency_report({"ms_mean": 1.2}) is None
    assert data.latency_report({"ms_mean": 1.2, "ms_p95": 1.4})["ms_p95"] == 1.4
    assert not data.has_heatmap({"heatmap": [[0] * 18] * 31})
    assert data.has_heatmap({"heatmap": [[0] * 18] * 32})
    assert data.sanitize_live_state({"ts": 1.0, "tile": [18, 5]}) == {"ts": 1.0}  # column 18 does not exist


def test_unreadable_frame_is_not_shown(tmp_path):
    assert data.read_frame(tmp_path / "missing.jpg") is None
    big = tmp_path / "big.jpg"
    big.write_bytes(b"0" * 64)
    assert data.read_frame(big, max_bytes=16) is None
    assert data.read_frame(big) == b"0" * 64


def test_launcher_adopts_the_lock_the_dashboard_wrote_for_it(tmp_path):
    lock = tmp_path / "launcher.pid"
    lock.write_text(str(os.getpid()))
    assert locks.acquire_pidfile(lock)


def test_corrupt_template_files_are_skipped(tmp_path, monkeypatch):
    from live import perception

    (tmp_path / "knight").mkdir()
    (tmp_path / "knight" / "broken.png").write_bytes(b"not a png")
    monkeypatch.setattr(perception, "TEMPLATES", tmp_path)
    assert perception.HandMatcher(["knight"]).templates == []


def test_failed_first_reset_shuts_the_simulator_workers_down(monkeypatch):
    closed = []

    class FailingEnv:
        def __init__(self, *a, **k) -> None:
            pass

        def reset(self, seeds):
            msg = "simulator crashed"
            raise RuntimeError(msg)

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(train_ppo, "CREnv", FailingEnv)
    with pytest.raises(RuntimeError, match="crashed"):
        train_ppo._EnvPools(train_ppo.parse_args(["--envs", "4", "--workers", "2"]))
    assert closed == [True]


def test_heatmaps_with_malformed_cells_are_skipped():
    good = [[0] * 18 for _ in range(32)]
    bad = [row[:] for row in good]
    bad[3][4] = -1
    worse = [row[:] for row in good]
    worse[0][0] = "x"
    assert data.has_heatmap({"heatmap": good})
    assert not data.has_heatmap({"heatmap": bad})
    assert not data.has_heatmap({"heatmap": worse})


def test_launcher_status_file_is_validated():
    assert data.sanitize_launch_status({"ts": "x", "state": "menu", "msg": "hi"}) is None
    assert data.sanitize_launch_status({"ts": 1.0, "state": ["menu"], "msg": "hi"}) is None
    assert data.sanitize_launch_status({"ts": 1.0, "state": "menu", "msg": "x" * 999})["msg"] == "x" * 300


def test_live_refresh_only_while_a_feed_is_active():
    assert not data.live_feed_active(None)
    assert data.live_feed_active({"ts": 100.0}, now=101.0)
    assert not data.live_feed_active({"ts": 100.0}, now=200.0)


def test_best_epoch_is_reported_within_its_phase():
    rows = [
        {"phase": "bc", "epoch": 0, "win_rate": 0.0},
        {"phase": "bc", "epoch": 1, "win_rate": 0.3},
        {"phase": "ppo-bot", "epoch": 1, "win_rate": 0.6},
    ]
    s = data.training_summary(data.training_frame(rows))
    assert s["best_step"] == 2
    assert s["best_epoch"] == 1
    assert s["best_phase"] == "PPO vs bot"


def test_weights_that_do_not_fit_the_model_raise_a_checkpoint_error(repo):
    torch.save({"model": {"w": torch.zeros(1)}, "config": {}}, repo / "mismatch.pt")
    with pytest.raises(CheckpointError, match="do not match"):
        common.load_policy(repo / "mismatch.pt", torch.device("cpu"))


def test_validation_on_an_empty_split_returns_nan_not_an_error():
    from agent import train_bc
    from agent.model import Policy

    out = train_bc.validate(Policy(), {}, np.array([], dtype=int), torch.device("cpu"))
    assert set(out) == {"val_loss", "val_gate_acc", "val_tile_acc", "val_tile_within1"}
    assert all(np.isnan(v) for v in out.values())
