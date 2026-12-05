"""End-to-end smoke tests on a tiny budget: random init -> imitation -> PPO + self-play -> evaluation.

These drive the real simulator (marked `sim`), write only into a temporary directory, and check that
each stage produces what the next one consumes. They take a few seconds each.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
import torch

from agent import common, eval_baselines, train_bc, train_ppo
from agent.common import evaluate, load_policy
from agent.model import Policy
from sim import bench_random, bench_teacher

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Redirect every output path (data, checkpoints, metrics) into tmp_path."""
    for mod in (common, train_bc, train_ppo):
        monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(common, "METRICS", tmp_path / "runs" / "metrics.jsonl")
    monkeypatch.setattr(eval_baselines, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(train_bc, "DATA", tmp_path / "data")
    monkeypatch.setattr(common, "CKPT", tmp_path / "checkpoints")  # run_dir() resolves every run folder here
    return tmp_path


def metrics(root: Path) -> list[dict]:
    return [json.loads(line) for line in (root / "runs" / "metrics.jsonl").read_text().splitlines()]


def test_evaluate_reports_rates_and_heatmap():
    torch.manual_seed(0)
    r = evaluate(Policy().eval(), n_games=4, workers=2)
    assert r["win_rate"] + r["loss_rate"] + r["draw_rate"] == pytest.approx(1.0)
    assert len(r["heatmap"]) == 32
    assert len(r["heatmap"][0]) == 18
    assert r["cards_per_game"] > 0


def test_shipped_policy_beats_random_moves():
    policy, _ = load_policy("checkpoints/ppo/final.pt", torch.device("cpu"))
    r = eval_baselines.vs_scripted_enemy(policy, "random", n_games=8, workers=2, seed0=common.EVAL_SEED0)
    assert r["win_rate"] >= 0.75  # 99.6% over 1,000 games; 8 games is a coarse smoke check


def test_imitation_training_runs_from_random_init(sandbox, monkeypatch):
    argv = ["train_bc", "--games", "4", "--epochs", "1", "--batch", "16", "--envs", "4", "--workers", "2"]
    monkeypatch.setattr(sys, "argv", [*argv, "--eval-games", "4", "--keep-wait", "0.2"])
    train_bc.main()
    rows = metrics(sandbox)
    assert [r["epoch"] for r in rows] == [0, 1]  # epoch 0 is the untrained network
    assert rows[1]["loss"] is not None
    assert rows[1]["val_gate_acc"] > 0
    assert (sandbox / "checkpoints" / "bc" / "final.pt").exists()
    assert (sandbox / "data" / "bc_4.npz").exists()


def test_ppo_and_selfplay_run_from_a_bc_checkpoint(sandbox, monkeypatch):
    bc = sandbox / "checkpoints" / "bc" / "final.pt"
    bc.parent.mkdir(parents=True)
    shutil.copy(REPO / "checkpoints" / "bc" / "final.pt", bc)
    args = "--bot-epochs 1 --selfplay-epochs 1 --iters-per-epoch 1 --envs 4 --workers 2 --horizon 4"
    args += " --minibatch 8 --ppo-epochs 1 --eval-games 4 --value-warmup-iters 0 --device cpu"
    monkeypatch.setattr(sys, "argv", ["train_ppo", "--bc", "checkpoints/bc/final.pt", *args.split()])
    train_ppo.main()
    rows = metrics(sandbox)
    assert [r["phase"] for r in rows] == ["ppo-bot", "ppo-selfplay"]
    for r in rows:
        assert all(r[k] is not None for k in ("pg", "vf", "ent", "kl_bc", "clipfrac"))
    assert (sandbox / "checkpoints" / "ppo" / "final.pt").exists()


def test_eval_baselines_cli_writes_results(sandbox, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval_baselines", "--ckpt", "init", "--games", "4", "--workers", "2"])
    eval_baselines.main()
    out = json.loads((sandbox / "runs" / "eval_baselines.json").read_text())
    assert set(out["results"]) == {"random", "idle", "bot"}
    assert out["n_params"] == 847_619


def test_eval_baselines_cli_rejects_path_traversal(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval_baselines", "--out", "../../outside.json"])
    with pytest.raises(SystemExit):
        eval_baselines.main()


def test_benchmark_scripts_run(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["bench_random", "--games", "4", "--envs", "4", "--workers", "2"])
    bench_random.main()
    monkeypatch.setattr(bench_teacher, "GAMES", 4)
    monkeypatch.setattr(bench_teacher, "ENVS", 4)
    monkeypatch.setattr(bench_teacher, "WORKERS", 2)
    bench_teacher.main()
    out = capsys.readouterr().out
    assert "random policy vs bot" in out
    assert "mirrored-bot teacher" in out
