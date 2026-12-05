"""Stage 2a: behaviour cloning of the built-in bot (mirrored onto the player side).

1. Generate: play --games games where the player side is driven by the mirrored built-in
   bot ("teacher"); log (obs, legal mask, teacher action). All play steps are kept; wait
   steps are subsampled (--keep-wait) and re-weighted so the loss stays unbiased.
2. Train the randomly initialised Policy to copy the teacher (cross-entropy on the gate
   [wait, slot0..3] and on the 576-tile head for play steps).
3. Every epoch: checkpoint, eval 200 games vs bot, append to runs/metrics.jsonl.

    python -m agent.train_bc --games 20000 --epochs 8
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from agent.common import (
    ROOT,
    evaluate,
    log_metrics,
    positive_float,
    positive_int,
    run_dir,
    run_name,
    save_ckpt,
)
from agent.model import COLS, N_ACTIONS, TILES, Policy, device, param_count
from sim.env import CREnv

DATA = ROOT / "data"
DECK_SEED_BASE = 50_000_000  # teacher-game seeds: deck 1 uses 50M.., deck 2 uses 100M..
GRAD_CLIP_NORM = 1.0
MAX_VAL_SAMPLES = 20_000
VAL_BATCH = 4096


def generate(games: int, keep_wait: float, envs: int, workers: int, out: Path) -> dict[str, np.ndarray]:
    """Record teacher (mirrored built-in bot) games: obs, packed legal mask, action and sample weight.

    Every card play is kept; wait steps are subsampled with probability `keep_wait` and up-weighted
    by 1/keep_wait so the imitation loss stays unbiased.
    """
    rng = np.random.default_rng(0)
    obs_l, mask_l, act_l, w_l = [], [], [], []
    done_games, t0 = 0, time.time()
    for deck, g in (("default", games // 2), ("random", games - games // 2)):
        if g == 0:  # e.g. --games 1: every game uses the random deck
            continue
        n = min(envs, g)
        with CREnv(n, workers, enemy_deck=deck, teacher=True) as env:
            obs, mask = env.reset(seeds=[(1 if deck == "default" else 2) * DECK_SEED_BASE + i for i in range(n)])
            finished = 0
            while finished < g:
                t = env.teacher.copy()
                keep = (t > 0) | (rng.random(n) < keep_wait)
                if keep.any():
                    obs_l.append(obs[keep].astype(np.float16))
                    mask_l.append(np.packbits(mask[keep], axis=1))
                    act_l.append(t[keep])
                    w_l.append(np.where(t[keep] > 0, 1.0, 1.0 / keep_wait).astype(np.float32))
                obs, mask, _, done, _ = env.step(t)
                finished += int(done.sum())
            done_games += finished
            print(f"  [{deck}] {finished} games, {time.time() - t0:.0f}s", flush=True)
    data = {
        "obs": np.concatenate(obs_l),
        "mask": np.concatenate(mask_l),
        "act": np.concatenate(act_l),
        "w": np.concatenate(w_l),
    }
    out.parent.mkdir(exist_ok=True)
    np.savez(out, **data)
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out.name  # never log a home-directory path
    print(
        f"dataset: {len(data['act']):,} samples ({(data['act'] > 0).sum():,} plays) from {done_games} games -> {shown}"
    )
    return data


def bc_loss(
    policy: Policy, obs: torch.Tensor, mask: torch.Tensor, act: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, float, float, dict[str, float]]:
    """Weighted cross-entropy on the decision head plus cross-entropy on the tile head for play rows.

    Returns (total loss, gate loss, tile loss, accuracy stats).
    """
    gate, _, ctx = policy(obs, mask)
    play = act > 0
    slot = torch.where(play, (act - 1) // TILES, torch.zeros_like(act))
    tile = torch.where(play, (act - 1) % TILES, torch.zeros_like(act))
    gate_t = torch.where(play, slot + 1, torch.zeros_like(act))
    lg = F.log_softmax(gate.float(), 1)
    gate_nll = -lg.gather(1, gate_t[:, None])[:, 0]
    loss_gate = (gate_nll * w).sum() / w.sum()
    stats = {"gate_acc": ((gate.argmax(1) == gate_t).float() * w).sum().item() / w.sum().item()}
    if play.any():
        tl = policy.tile_logits({k: (v[play] if torch.is_tensor(v) else v) for k, v in ctx.items()}, slot[play])
        tile_t = tile[play]
        loss_tile = F.cross_entropy(tl.float(), tile_t)
        pred = tl.argmax(1)
        near = ((pred % COLS - tile_t % COLS).abs() <= 1) & ((pred // COLS - tile_t // COLS).abs() <= 1)
        stats.update(tile_acc=(pred == tile_t).float().mean().item(), tile_within1=near.float().mean().item())
    else:
        loss_tile = torch.zeros((), device=obs.device)
    return loss_gate + loss_tile, loss_gate.item(), loss_tile.item(), stats


Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _keep_wait(value: str) -> float:
    """argparse type for --keep-wait: in (0, 1], because kept wait steps are re-weighted by 1/keep_wait."""
    x = positive_float(value)
    if x > 1:
        msg = f"must be in (0, 1], got {value}"
        raise argparse.ArgumentTypeError(msg)
    return x


def _build_arg_parser() -> argparse.ArgumentParser:
    """CLI options; numeric options are validated by their argparse types."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games", type=positive_int, default=20000)
    ap.add_argument("--keep-wait", type=_keep_wait, default=0.1)
    ap.add_argument("--epochs", type=positive_int, default=8)
    ap.add_argument("--batch", type=positive_int, default=1024)
    ap.add_argument("--lr", type=positive_float, default=3e-4)
    ap.add_argument("--envs", type=positive_int, default=200)
    ap.add_argument("--workers", type=positive_int, default=8)
    ap.add_argument("--eval-games", type=positive_int, default=200)
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--run", type=run_name, default="bc")
    return ap


def load_or_generate(a: argparse.Namespace) -> dict[str, np.ndarray]:
    """Teacher data from data/bc_<games>.npz, generating it first if missing (or with --regen)."""
    path = DATA / f"bc_{a.games}.npz"
    if path.exists() and not a.regen:
        with np.load(path) as d:
            data = {k: d[k] for k in d.files}
        print(f"loaded {path}: {len(data['act']):,} samples")
        return data
    print(f"generating BC data from {a.games} teacher games…")
    return generate(a.games, a.keep_wait, a.envs, a.workers, path)


def split_indices(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed (seed 0) validation / training split: 5% for validation, at most MAX_VAL_SAMPLES."""
    perm = np.random.default_rng(0).permutation(n)
    n_val = min(MAX_VAL_SAMPLES, n // 20)
    return perm[:n_val], perm[n_val:]


def make_batch(data: dict[str, np.ndarray], idx: np.ndarray, dev: torch.device) -> Batch:
    """Tensors (obs, legal mask, teacher action, weight) for the samples at `idx`."""
    obs = torch.from_numpy(data["obs"][idx].astype(np.float32)).to(dev)
    mask = torch.from_numpy(np.unpackbits(data["mask"][idx], axis=1, count=N_ACTIONS).astype(bool)).to(dev)
    return obs, mask, torch.from_numpy(data["act"][idx]).to(dev), torch.from_numpy(data["w"][idx]).to(dev)


def train_epoch(
    policy: Policy,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler,
    batches: list[np.ndarray],
    data: dict[str, np.ndarray],
    dev: torch.device,
) -> dict[str, float]:
    """One pass over `batches` (index arrays); returns mean total, gate and tile losses."""
    policy.train()
    tot = gl = tl = 0.0
    for idx in batches:
        loss, lg_, lt_, _ = bc_loss(policy, *make_batch(data, idx, dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), GRAD_CLIP_NORM)
        opt.step()
        sched.step()
        tot += loss.item()
        gl += lg_
        tl += lt_
    n = max(1, len(batches))
    return {"loss": tot / n, "loss_gate": gl / n, "loss_tile": tl / n}


@torch.no_grad()
def validate(policy: Policy, data: dict[str, np.ndarray], val_idx: np.ndarray, dev: torch.device) -> dict[str, float]:
    """Validation loss and gate / exact-tile / within-one-tile accuracy on the held-out split."""
    policy.eval()
    if len(val_idx) == 0:  # tiny datasets have no validation split
        nan = float("nan")
        return {"val_loss": nan, "val_gate_acc": nan, "val_tile_acc": nan, "val_tile_within1": nan}
    vs = [
        bc_loss(policy, *make_batch(data, np.sort(val_idx[i : i + VAL_BATCH]), dev))
        for i in range(0, len(val_idx), VAL_BATCH)
    ]
    stats = {k: float(np.mean([v[3][k] for v in vs if k in v[3]])) for k in ("gate_acc", "tile_acc", "tile_within1")}
    return {"val_loss": float(np.mean([v[0].item() for v in vs])), **{f"val_{k}": v for k, v in stats.items()}}


def _print_epoch(row: dict) -> None:
    print(
        f"epoch {row['epoch']}: loss {row['loss']:.3f} (gate {row['loss_gate']:.3f} tile {row['loss_tile']:.3f}) "
        f"val {row['val_loss']:.3f} gate_acc {row['val_gate_acc']:.3f} tile_acc {row['val_tile_acc']:.3f} "
        f"within1 {row['val_tile_within1']:.3f} | win {row['win_rate']:.1%} draw {row['draw_rate']:.1%} "
        f"cards/game {row['cards_per_game']:.1f} | {row['train_sec']:.0f}s",
        flush=True,
    )


def main() -> None:
    """Generate (or load) teacher data, then train a randomly initialised Policy by imitation."""
    a = _build_arg_parser().parse_args()
    out_dir = run_dir(a.run)
    torch.manual_seed(0)  # the random init every result is measured from
    data = load_or_generate(a)
    dev = device()
    val_idx, tr_idx = split_indices(len(data["act"]))

    policy = Policy().to(dev)
    print(f"Policy params: {param_count(policy):,} (random init), device={dev}")
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=0.01)
    steps_per_epoch = len(tr_idx) // a.batch
    if steps_per_epoch < 1:
        msg = f"only {len(tr_idx)} training samples: fewer than one --batch of {a.batch}"
        raise SystemExit(msg)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps_per_epoch, pct_start=0.05)

    ev = evaluate(policy, a.eval_games, workers=a.workers)
    log_metrics({"run": a.run, "phase": "bc", "epoch": 0, "loss": None, **ev})
    print(f"epoch 0 (random init): win {ev['win_rate']:.1%}  cards/game {ev['cards_per_game']:.1f}")

    rng = np.random.default_rng(1)
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        order = rng.permutation(tr_idx)
        batches = [np.sort(order[s * a.batch : (s + 1) * a.batch]) for s in range(steps_per_epoch)]
        losses = train_epoch(policy, opt, sched, batches, data, dev)
        val = validate(policy, data, val_idx, dev)
        train_time = time.time() - t0
        ckpt = out_dir / f"epoch{ep:02d}.pt"
        save_ckpt(policy, ckpt, {"phase": "bc", "epoch": ep})
        ev = evaluate(policy, a.eval_games, workers=a.workers)
        row = {"run": a.run, "phase": "bc", "epoch": ep, **losses, **val, "train_sec": train_time}
        row |= {"ckpt": str(ckpt.relative_to(ROOT)), **ev}
        log_metrics(row)
        _print_epoch(row)
    save_ckpt(policy, out_dir / "final.pt", {"phase": "bc", "epoch": a.epochs})


if __name__ == "__main__":
    main()
