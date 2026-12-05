"""Phone access and the match launcher with adb faked out: parsing, error handling, the tap shell,
capture fallbacks, and each launcher screen handler. No phone, no adb binary needed.
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from live import device, launcher
from live.calibrate import Calibration

REPO = Path(__file__).resolve().parent.parent
FRAME = np.zeros((2460, 1080, 3), np.uint8)


def completed(stdout: bytes = b"", returncode: int = 0, stderr: bytes = b"") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


# --------------------------------------------------------------------------- adb wrapper
def test_adb_passes_a_validated_argument_list(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return completed(b"ok\n")

    monkeypatch.setattr(device.subprocess, "run", fake_run)
    assert device.adb("shell", "wm", "size", serial="emulator-5554") == "ok\n"
    assert seen["cmd"][1:] == ["-s", "emulator-5554", "shell", "wm", "size"]
    assert "shell" not in seen["kw"]  # never through a local shell
    with pytest.raises(ValueError):
        device.adb("devices", serial="x; reboot")


def test_adb_failure_raises_with_its_message(monkeypatch):
    monkeypatch.setattr(device.subprocess, "run", lambda cmd, **kw: completed(returncode=1, stderr=b"device offline"))
    with pytest.raises(device.AdbError, match="device offline"):
        device.adb("shell", "true", serial="emulator-5554")


def test_device_listing_and_serial_choice(monkeypatch):
    listing = b"List of devices attached\nRZCX904D1QV device usb:1 model:SM_S711B\nemulator-5554 offline\n\n"
    monkeypatch.setattr(device.subprocess, "run", lambda cmd, **kw: completed(listing))
    devs = device.list_devices()
    assert devs[0] == {"serial": "RZCX904D1QV", "state": "device", "desc": "usb:1 model:SM_S711B"}
    assert device.pick_serial() == "RZCX904D1QV"  # the first one that is ready
    assert device.pick_serial("emulator-5554") == "emulator-5554"
    monkeypatch.setattr(device.subprocess, "run", lambda cmd, **kw: completed(b"List of devices attached\n"))
    with pytest.raises(SystemExit, match="No ADB device"):
        device.pick_serial()


def test_screen_size_prefers_the_override(monkeypatch):
    out = b"Physical size: 1080x2400\nOverride size: 720x1280\n"
    monkeypatch.setattr(device.subprocess, "run", lambda cmd, **kw: completed(out))
    assert device.screen_size("emulator-5554") == (720, 1280)


def test_screencap_capture_decodes_a_frame(monkeypatch):
    raw = struct.pack("<III", 3, 2, 1) + bytes(range(24))
    monkeypatch.setattr(device.subprocess, "run", lambda cmd, **kw: completed(raw))
    cap = device.ScreencapCapture("emulator-5554")
    assert cap.grab().shape == (2, 3, 3)
    cap.close()


class FakeShell:
    """Stands in for the persistent `adb shell` process."""

    def __init__(self, broken: bool = False) -> None:
        self.lines: list[str] = []
        self.killed = self.waited = False
        self.broken = broken
        self.stdin = self

    def write(self, text: str) -> None:
        if self.broken:
            raise BrokenPipeError
        self.lines.append(text)

    def flush(self) -> None:
        pass

    def wait(self, timeout: float | None = None) -> int:
        self.waited = True
        return 0

    def kill(self) -> None:
        self.killed = True


def test_tapper_sends_only_bounded_integer_taps(monkeypatch):
    shell = FakeShell()
    monkeypatch.setattr(device.subprocess, "Popen", lambda cmd, **kw: shell)
    t = device.Tapper("emulator-5554")
    t.tap(100.9, 2000.2)
    with pytest.raises(ValueError):
        t.tap(-5, 10)
    t.close()
    assert shell.lines == ["input tap 100 2000\n", "exit\n"]
    assert shell.waited


def test_tapper_kills_a_shell_that_is_already_gone(monkeypatch):
    shell = FakeShell(broken=True)
    monkeypatch.setattr(device.subprocess, "Popen", lambda cmd, **kw: shell)
    device.Tapper("emulator-5554").close()
    assert shell.killed


def test_capture_falls_back_to_screencap(monkeypatch):
    monkeypatch.setattr(device.shutil, "which", lambda name: None)
    assert isinstance(device.open_capture("emulator-5554"), device.ScreencapCapture)

    def broken(serial):
        msg = "no frames"
        raise RuntimeError(msg)

    monkeypatch.setattr(device.shutil, "which", lambda name: "/usr/bin/scrcpy")
    monkeypatch.setattr(device, "ScrcpyCapture", broken)
    assert isinstance(device.open_capture("emulator-5554", "auto"), device.ScreencapCapture)


# --------------------------------------------------------------------------- launcher building blocks
def test_status_is_written_atomically(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "STATUS", tmp_path / "runs" / "launcher_status.json")
    launcher.status("menu", "pressing OK")
    st = json.loads(launcher.STATUS.read_text())
    assert st["state"] == "menu"
    assert st["msg"] == "pressing OK"
    assert st["ts"] > 0


def test_matcher_finds_a_template_in_its_region(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    tpl = rng.integers(0, 255, (40, 60, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "ok_button.png"), tpl)
    monkeypatch.setattr(launcher, "UI", tmp_path)
    m = launcher.Matcher({"templates": {"ok_button": [100, 200, 160, 240]}, "frame_size": [1080, 2460]})
    img = FRAME.copy()
    img[200:240, 100:160] = tpl
    assert m.has(img, "ok_button")
    assert not m.has(FRAME, "ok_button")
    score, xy = m.locate(img, "ok_button", [0, 0, 1080, 1000])
    assert score > 0.99
    assert xy == (130, 220)
    assert m.score(img, "missing") == 0.0
    assert m.locate(img, "missing", [0, 0, 10, 10]) == (0.0, None)


def test_agent_checkpoint_falls_back_to_imitation():
    assert launcher.agent_checkpoint({}) == launcher.DEFAULT_CKPT
    assert launcher.agent_checkpoint({"ckpt": "../../etc/passwd.pt"}) == launcher.FALLBACK_CKPT


def test_start_agent_builds_a_validated_command(tmp_path, monkeypatch):
    seen = {}

    class Proc:
        pid = 4242

    def fake_popen(cmd, **kw):
        seen["cmd"] = cmd
        return Proc()

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(launcher, "AGENT_PID", tmp_path / "live.pid")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    ckpt = launcher.start_agent({"deck": "auto", "reserve": 2}, "emulator-5554", dry_run=True)
    assert ckpt == launcher.DEFAULT_CKPT
    assert seen["cmd"][-1] == "--dry-run"
    assert "--serial" in seen["cmd"]
    assert "2" in seen["cmd"]
    assert (tmp_path / "live.pid").read_text() == "4242"


# --------------------------------------------------------------------------- launcher screens
class FakeMatcher:
    def __init__(self, visible: set[str], camp: tuple[float, float] = (0.0, 0.0)) -> None:
        self.visible, self.camp = visible, camp

    def has(self, img, name, thr=0.75):
        return name in self.visible

    def locate(self, img, name, region):
        return (self.camp[0] if name == "menu_training_camp" else self.camp[1]), (540, 900)


class FakeCap:
    def __init__(self, fail_first: int = 0) -> None:
        self.fail_first = fail_first

    def grab(self):
        if self.fail_first:
            self.fail_first -= 1
            msg = "screen off"
            raise RuntimeError(msg)
        return FRAME


@pytest.fixture
def lnch(monkeypatch, tmp_path):
    calls: list[tuple] = []
    monkeypatch.setattr(launcher, "adb", lambda *a, **k: calls.append(a) or "")
    monkeypatch.setattr(launcher, "status", lambda state, msg: calls.append(("status", state)))
    monkeypatch.setattr(launcher, "agent_running", lambda: True)
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    (tmp_path / "runs").mkdir()
    scr = {"arena": False, "dialog": False, "hud": False}
    monkeypatch.setattr(launcher, "screen_state", lambda *a: scr)

    def build(visible=frozenset(), camp=(0.0, 0.0), cap=None) -> launcher.Launcher:
        cfg = launcher.load_config(REPO / "config" / "launcher.json")
        a = argparse.Namespace(dry_run=True, restart_agent=False, timeout=0.2)
        lch = launcher.Launcher(a, cfg, "emulator-5554", Calibration.load(), FakeMatcher(set(visible), camp), cap)
        lch.sleep = lambda s: None
        lch.calls, lch.scr = calls, scr
        return lch

    return build


def taps_of(lch: launcher.Launcher, name: str) -> int:
    x, y = lch.cfg["taps"][name]
    return sum(c[:3] == ("shell", "input", "tap") and c[3:5] == (str(x), str(y)) for c in lch.calls)


@pytest.mark.parametrize(
    ("visible", "button"),
    [
        ({"result_ok"}, "result_ok"),
        ({"training_confirm"}, "training_confirm_ok"),
        ({"nav_battle_tab"}, "nav_battle_tab"),
    ],
)
def test_recognised_screens_press_only_their_button(lnch, visible, button):
    lch = lnch(visible)
    assert lch.step(FRAME) is None
    assert taps_of(lch, button) == 1
    assert taps_of(lch, "battle_button") == 0


def test_unlocked_training_camp_is_pressed_where_it_was_found(lnch):
    lch = lnch(camp=(0.95, 0.85))
    assert lch.step(FRAME) is None
    assert ("shell", "input", "tap", "540", "900") in lch.calls


def test_menu_retry_then_gives_up_without_pressing_battle(lnch):
    lch = lnch({"home_nav"})
    codes = [lch.step(FRAME) for _ in range(12)]
    assert 2 in codes
    assert taps_of(lch, "battle_button") == 0
    assert ("shell", "input", "keyevent", "KEYCODE_BACK") in lch.calls


def test_battle_screen_hands_over_to_the_agent(lnch):
    lch = lnch()
    lch.scr["arena"] = True
    assert lch.step(FRAME) == 0
    assert ("status", "in_battle") in lch.calls


def test_run_waits_through_capture_errors_then_times_out(lnch):
    lch = lnch(cap=FakeCap(fail_first=2))
    assert lch.run() == 1
    states = [c[1] for c in lch.calls if c[0] == "status"]
    assert states[0] == "opening"
    assert "waiting" in states
    assert states[-1] == "error"
    assert ("shell", "am", "start", "-n", lch.cfg["activity"]) in lch.calls


def test_run_returns_once_a_match_is_on_screen(lnch):
    lch = lnch(cap=FakeCap())
    lch.scr["hud"] = True
    assert lch.run() == 0


def test_main_leaves_a_running_launcher_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "load_config", lambda: {"serial": "emulator-5554"})
    monkeypatch.setattr(launcher, "pick_serial", lambda s=None: "emulator-5554")
    monkeypatch.setattr(launcher, "acquire_pidfile", lambda path: False)
    monkeypatch.setattr("sys.argv", ["launcher"])
    assert launcher.main() == 0


def test_main_reports_a_broken_config(monkeypatch, tmp_path):
    def bad():
        msg = "config/launcher.json: invalid activity"
        raise SystemExit(msg)

    reported = []
    monkeypatch.setattr(launcher, "load_config", bad)
    monkeypatch.setattr(launcher, "status", lambda state, msg: reported.append(state))
    monkeypatch.setattr("sys.argv", ["launcher"])
    assert launcher.main() == 1
    assert reported == ["error"]
