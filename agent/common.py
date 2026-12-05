"""Shared paths, checkpoint I/O, metrics logging and evaluation against the built-in bot."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from sim.env import COLS, ROWS, TILES, CREnv

if TYPE_CHECKING:
    from agent.model import Policy

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
CKPT = ROOT / "checkpoints"
METRICS = RUNS / "metrics.jsonl"
# Game seeds. Training only ever uses seeds from 20M up (PPO) and 50M up (imitation teacher games),
# so both ranges below are untouched by training. Per-epoch evaluation (and the shipped
# eval_baselines*.json) uses the validation range; the test range is used once, for a final check.
EVAL_SEED0 = 10_000_000  # validation seeds
TEST_SEED0 = 5_000_000  # test seeds: never used in training or in per-epoch evaluation

# Evaluation decoding: near-greedy play/wait (temperature 0.1); card and tile choice sharpened too.
EVAL_TEMPS = {"wait_temp": 0.1, "card_temp": 0.3, "tile_temp": 0.3}

# Architecture keys a checkpoint may set, with inclusive bounds; anything else is rejected.
CONFIG_INT_BOUNDS = {"d": (8, 1024), "layers": (1, 12), "heads": (1, 16), "ff": (8, 8192)}
ALLOWED_CONFIG_KEYS = frozenset({*CONFIG_INT_BOUNDS, "dropout"})
CHECKPOINT_SUFFIX = ".pt"
MAX_CHECKPOINT_BYTES = 64 * 1024 * 1024  # shipped checkpoints are 3.4 MB; refuse anything absurd


RUN_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")  # checkpoint folder names: no dots or slashes


class CheckpointError(ValueError):
    """Raised for a checkpoint that is missing, outside the repo, or malformed."""


# --------------------------------------------------------------------------- CLI argument types
def run_name(value: str) -> str:
    """argparse type for --run: a plain folder name, so checkpoints cannot be written outside checkpoints/."""
    if not RUN_NAME_RE.fullmatch(value):
        msg = f"run name must match {RUN_NAME_RE.pattern} (letters, digits, - and _)"
        raise argparse.ArgumentTypeError(msg)
    return value


def _parse_int(value: str) -> int:
    """Parse an argparse value as an int, with a clear error message."""
    try:
        return int(value)
    except ValueError as exc:
        msg = f"expected an integer, got {value!r}"
        raise argparse.ArgumentTypeError(msg) from exc


def _parse_float(value: str) -> float:
    """Parse an argparse value as a float, with a clear error message."""
    try:
        return float(value)
    except ValueError as exc:
        msg = f"expected a number, got {value!r}"
        raise argparse.ArgumentTypeError(msg) from exc


def positive_int(value: str) -> int:
    """argparse type: an integer >= 1."""
    n = _parse_int(value)
    if n < 1:
        msg = f"must be >= 1, got {n}"
        raise argparse.ArgumentTypeError(msg)
    return n


def non_negative_int(value: str) -> int:
    """argparse type: an integer >= 0."""
    n = _parse_int(value)
    if n < 0:
        msg = f"must be >= 0, got {n}"
        raise argparse.ArgumentTypeError(msg)
    return n


def non_negative_float(value: str) -> float:
    """argparse type: a finite number >= 0."""
    x = _parse_float(value)
    if not math.isfinite(x) or x < 0:
        msg = f"must be a finite number >= 0, got {value}"
        raise argparse.ArgumentTypeError(msg)
    return x


def positive_float(value: str) -> float:
    """argparse type: a finite number > 0."""
    x = _parse_float(value)
    if not math.isfinite(x) or x <= 0:
        msg = f"must be a finite number > 0, got {value}"
        raise argparse.ArgumentTypeError(msg)
    return x


def fraction(value: str) -> float:
    """argparse type: a finite number in [0, 1]."""
    x = _parse_float(value)
    if not 0.0 <= x <= 1.0:  # also false for NaN
        msg = f"must be in [0, 1], got {value}"
        raise argparse.ArgumentTypeError(msg)
    return x


def json_out_name(value: str) -> str:
    """argparse type for result files: a plain *.json file name (they are always written under runs/)."""
    if Path(value).name != value or not value.endswith(".json") or value.startswith("."):
        msg = "must be a plain .json file name; results are always written under runs/"
        raise argparse.ArgumentTypeError(msg)
    return value


def run_dir(run: str) -> Path:
    """checkpoints/<run>, refusing names that would resolve outside checkpoints/."""
    path = CKPT / run_name(run)
    if not path.resolve().is_relative_to(CKPT.resolve()):  # e.g. checkpoints/<run> is a symlink elsewhere
        msg = f"run directory escapes {CKPT}: {run}"
        raise CheckpointError(msg)
    return path


def log_metrics(row: dict[str, Any]) -> None:
    """Append one JSON row (with a timestamp) to runs/metrics.jsonl."""
    RUNS.mkdir(exist_ok=True)
    row = {"ts": time.time(), **row}
    with METRICS.open("a") as f:
        f.write(json.dumps(row) + "\n")


def save_ckpt(policy: Policy, path: Path, meta: dict[str, Any]) -> None:
    """Save weights, the architecture config and metadata. Plain tensors and dicts only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": policy.state_dict(), "config": dict(policy.config), "meta": meta}, path)


def resolve_checkpoint_path(path: str | Path, root: Path | None = None) -> Path:
    """Return an absolute path to a .pt file inside `root` (default: the repository), or raise CheckpointError."""
    root = root or ROOT
    p = Path(path)
    p = (p if p.is_absolute() else root / p).resolve()
    if p.suffix != CHECKPOINT_SUFFIX:
        msg = f"checkpoint must be a {CHECKPOINT_SUFFIX} file: {p.name}"
        raise CheckpointError(msg)
    if not p.is_relative_to(root.resolve()):
        msg = f"checkpoint must be inside the repository ({root}): {p}"
        raise CheckpointError(msg)
    if not p.is_file():
        msg = f"checkpoint not found: {p}"
        raise CheckpointError(msg)
    return p


def validate_config(config: object, name: str = "checkpoint") -> dict[str, Any]:
    """Check an architecture config before it reaches the model constructor; raise CheckpointError.

    Keys must come from the allow-list, integers must be real ints inside CONFIG_INT_BOUNDS,
    `d` must divide evenly into `heads`, dropout must be a finite number in [0, 1), and the model
    it describes must stay under the 10M-parameter budget. The parameter count is taken on
    PyTorch's "meta" device, so an oversized config is refused without allocating any memory.
    """
    from agent.model import DEFAULT_CONFIG, PARAM_LIMIT, Policy, param_count

    if not isinstance(config, dict):
        msg = f"{name}: config must be a dict, got {type(config).__name__}"
        raise CheckpointError(msg)
    unknown = sorted(str(k) for k in set(config) - ALLOWED_CONFIG_KEYS)
    if unknown:
        msg = f"{name}: unexpected config keys {unknown}"
        raise CheckpointError(msg)
    for key, (lo, hi) in CONFIG_INT_BOUNDS.items():
        if key not in config:
            continue
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
            msg = f"{name}: config[{key!r}] must be an int in [{lo}, {hi}], got {value!r}"
            raise CheckpointError(msg)
    if "dropout" in config:
        dropout = config["dropout"]
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
            msg = f"{name}: config['dropout'] must be a number in [0, 1), got {dropout!r}"
            raise CheckpointError(msg)
    d, heads = config.get("d", DEFAULT_CONFIG["d"]), config.get("heads", DEFAULT_CONFIG["heads"])
    if d % heads:
        msg = f"{name}: config 'd' ({d}) must be divisible by 'heads' ({heads})"
        raise CheckpointError(msg)
    with torch.device("meta"):
        n_params = param_count(Policy(**config))
    if n_params >= PARAM_LIMIT:
        msg = f"{name}: config describes {n_params:,} parameters (limit {PARAM_LIMIT:,})"
        raise CheckpointError(msg)
    return dict(config)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint safely.

    `weights_only=True` makes torch refuse anything but tensors and plain containers, so a
    tampered .pt file cannot run code on load (pickle deserialization). Oversized files are refused
    before loading, the state dict must map names to tensors, and the config is validated
    (validate_config) before it is passed to the model constructor.
    """
    p = resolve_checkpoint_path(path)
    size = p.stat().st_size
    if size > MAX_CHECKPOINT_BYTES:
        msg = f"{p.name}: {size:,} bytes is over the {MAX_CHECKPOINT_BYTES:,}-byte limit"
        raise CheckpointError(msg)
    ck = torch.load(p, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or not isinstance(ck.get("model"), dict):
        msg = f"{p.name}: expected a dict with a 'model' state dict"
        raise CheckpointError(msg)
    if not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in ck["model"].items()):
        msg = f"{p.name}: 'model' must map parameter names to tensors"
        raise CheckpointError(msg)
    if not isinstance(ck.get("meta", {}), dict):
        msg = f"{p.name}: 'meta' must be a dict"
        raise CheckpointError(msg)
    ck["config"] = validate_config(ck.get("config", {}), p.name)
    return ck


def load_policy(path: str | Path, dev: torch.device | None = None) -> tuple[Policy, dict[str, Any]]:
    """Build a Policy from a checkpoint; returns (policy in eval mode on `dev`, metadata)."""
    from agent.model import Policy, device

    dev = dev or device()
    ck = load_checkpoint(path)
    p = Policy(**ck.get("config", {}))
    try:
        p.load_state_dict(ck["model"])
    except RuntimeError as e:  # missing / unexpected / wrongly shaped tensors
        msg = f"{Path(path).name}: weights do not match the model ({str(e).splitlines()[0]})"
        raise CheckpointError(msg) from e
    return p.to(dev).eval(), ck.get("meta", {})


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a win rate (95% by default); (0, 0) when n == 0."""
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def summarize_results(results: list[dict[str, Any]]) -> dict[str, float]:
    """Win/loss/draw rates and mean crowns from a list of finished-game infos."""
    n = len(results)
    if n == 0:
        msg = "no finished games to summarize"
        raise ValueError(msg)
    wins = sum(r["winner"] == "player" for r in results)
    losses = sum(r["winner"] == "enemy" for r in results)
    return {
        "win_rate": wins / n,
        "loss_rate": losses / n,
        "draw_rate": (n - wins - losses) / n,
        "crowns_for": float(np.mean([r["crowns"][0] for r in results])),
        "crowns_against": float(np.mean([r["crowns"][1] for r in results])),
    }


@torch.no_grad()
def evaluate(
    policy: Policy,
    n_games: int = 200,
    enemy_deck: str = "default",
    workers: int = 8,
    temps: dict[str, float] | None = None,
    seed0: int = EVAL_SEED0,
    opponent: Policy | None = None,
) -> dict[str, Any]:
    """Play n_games (one per env, fixed seeds) against the built-in bot, or against `opponent`.

    Returns win/loss/draw rates, mean crowns, cards per game and a [32][18] placement heatmap.
    """
    temps = temps or EVAL_TEMPS
    dev = next(policy.parameters()).device
    was_training = policy.training
    policy.eval()
    enemy = "policy" if opponent is not None else "bot"
    heat = np.zeros((ROWS, COLS), dtype=np.int64)
    results: list[dict[str, Any] | None] = [None] * n_games
    with CREnv(n_games, workers, enemy_deck=enemy_deck, enemy=enemy) as env:
        obs, mask = env.reset(seeds=[seed0 + i for i in range(n_games)])
        active = np.ones(n_games, dtype=bool)
        while active.any():
            a, _, _ = policy.act(torch.from_numpy(obs).to(dev), torch.from_numpy(mask).to(dev), **temps)
            a = a.cpu().numpy()
            ea = None
            if opponent is not None:
                ea, _, _ = opponent.act(
                    torch.from_numpy(env.enemy_obs).to(dev), torch.from_numpy(env.enemy_mask).to(dev), **temps
                )
                ea = ea.cpu().numpy()
            obs, mask, _, done, infos = env.step(a, ea)
            for i in np.flatnonzero(active & env.played):
                t = (a[i] - 1) % TILES
                heat[t // COLS, t % COLS] += 1
            for i in np.flatnonzero(active & done):
                results[i] = infos[i]
                active[i] = False
    if was_training:
        policy.train()
    return {
        **summarize_results(results),
        "cards_per_game": float(np.mean([r["cards_played"] for r in results])),
        "heatmap": heat.tolist(),
    }
