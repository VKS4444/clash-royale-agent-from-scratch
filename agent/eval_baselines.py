"""Evaluate a checkpoint against naive opponents, on fixed held-out seeds.

Opponents (the enemy side of every game):
  random  - uniformly random legal action every step (plays a card whenever one is affordable)
  idle    - never plays a card (always "wait")
  bot     - the simulator's built-in scripted bot (same as agent.common.evaluate)

Validation seeds start at EVAL_SEED0, test seeds (--split test) at TEST_SEED0; training never uses either.
Writes runs/<--out> (default runs/eval_baselines.json).

  .venv/bin/python -m agent.eval_baselines --ckpt checkpoints/ppo/final.pt --games 1000
  .venv/bin/python -m agent.eval_baselines --ckpt init --games 1000 --out eval_baselines_init.json
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import torch

from agent.common import (
    EVAL_SEED0,
    EVAL_TEMPS,
    RUNS,
    TEST_SEED0,
    evaluate,
    json_out_name,
    load_policy,
    positive_int,
    summarize_results,
    wilson,
)
from agent.model import Policy, device, param_count
from sim.env import CREnv, random_masked_actions

OPPONENTS = ("random", "idle", "bot")
SPLITS = {"validation": EVAL_SEED0, "test": TEST_SEED0}


@torch.no_grad()
def vs_scripted_enemy(policy: Policy, kind: str, n_games: int, workers: int, seed0: int) -> dict[str, Any]:
    """Play n_games against a scripted enemy: "random" (random legal moves) or "idle" (always waits)."""
    if kind not in ("random", "idle"):
        msg = f"unknown scripted enemy {kind!r}"
        raise ValueError(msg)
    dev = next(policy.parameters()).device
    rng = np.random.default_rng(seed0)
    results: list[dict[str, Any] | None] = [None] * n_games
    with CREnv(n_games, workers, enemy="policy") as env:
        obs, mask = env.reset(seeds=[seed0 + i for i in range(n_games)])
        active = np.ones(n_games, dtype=bool)
        while active.any():
            a, _, _ = policy.act(torch.from_numpy(obs).to(dev), torch.from_numpy(mask).to(dev), **EVAL_TEMPS)
            ea = random_masked_actions(env.enemy_mask, rng) if kind == "random" else np.zeros(n_games, dtype=np.int64)
            obs, mask, _, done, infos = env.step(a.cpu().numpy(), ea)
            for i in np.flatnonzero(active & done):
                results[i] = infos[i]
                active[i] = False
    return summarize_results(results)


def _opponent_list(value: str) -> list[str]:
    """argparse type for --opponents: a comma list drawn from OPPONENTS."""
    names = [v for v in value.split(",") if v]
    unknown = sorted(set(names) - set(OPPONENTS))
    if not names or unknown:
        msg = f"unknown opponents {unknown}; choose from {OPPONENTS}"
        raise argparse.ArgumentTypeError(msg)
    return names


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--ckpt", default="checkpoints/ppo/final.pt", help='checkpoint path, or "init" for the untrained model'
    )
    ap.add_argument("--out", type=json_out_name, default="eval_baselines.json", help="file name under runs/")
    ap.add_argument("--games", type=positive_int, default=500)
    ap.add_argument("--workers", type=positive_int, default=4)
    ap.add_argument("--opponents", type=_opponent_list, default="random,idle,bot")
    ap.add_argument(
        "--split",
        choices=SPLITS,
        default="validation",
        help="validation seeds (as used for every shipped result) or the untouched test seeds",
    )
    return ap


def build_policy(ckpt: str) -> tuple[Policy, dict[str, Any]]:
    """The policy to evaluate: a checkpoint, or "init" for the untrained network (built as train_bc builds it)."""
    if ckpt == "init":
        torch.manual_seed(0)
        return Policy().to(device()).eval(), {"phase": "random init", "seed": 0}
    return load_policy(ckpt)


def evaluate_opponent(policy: Policy, opp: str, games: int, workers: int, seed0: int = EVAL_SEED0) -> dict[str, Any]:
    """Results against one opponent, with the win count, a Wilson 95% interval and the wall time."""
    t0 = time.time()
    if opp == "bot":
        r = evaluate(policy, n_games=games, workers=workers, seed0=seed0)
        r.pop("heatmap", None)
    else:
        r = vs_scripted_enemy(policy, opp, games, workers, seed0)
    w = round(r["win_rate"] * games)
    lo, hi = wilson(w, games)
    r.update(wins=w, games=games, wilson95=[round(lo, 4), round(hi, 4)], seconds=round(time.time() - t0, 1))
    return r


def main() -> None:
    """Evaluate one checkpoint against each opponent on held-out seeds and write runs/<out>."""
    a = _build_arg_parser().parse_args()
    seed0 = SPLITS[a.split]
    policy, meta = build_policy(a.ckpt)
    n_params = param_count(policy)
    out: dict[str, Any] = {
        "checkpoint": a.ckpt,
        "meta": meta,
        "n_params": n_params,
        "games_per_opponent": a.games,
        "split": a.split,
        "seed0": seed0,
        "decoding": EVAL_TEMPS,
        "results": {},
    }
    print(f"{a.ckpt}: {n_params:,} parameters, {a.games} games per opponent, {a.split} seeds {seed0}..")
    for opp in a.opponents:
        r = out["results"][opp] = evaluate_opponent(policy, opp, a.games, a.workers, seed0)
        lo, hi = r["wilson95"]
        print(
            f"  vs {opp:6s}  {r['wins']}/{a.games} = {r['win_rate']:.1%}  (95% CI {lo:.1%}-{hi:.1%})  "
            f"draws {r['draw_rate']:.1%}  crowns {r['crowns_for']:.2f}-{r['crowns_against']:.2f}  ({r['seconds']}s)"
        )
    RUNS.mkdir(exist_ok=True)
    (RUNS / a.out).write_text(json.dumps(out, indent=1))
    print(f"wrote runs/{a.out}")


if __name__ == "__main__":
    main()
