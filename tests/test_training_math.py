"""Training and evaluation maths: GAE, the PPO-clip loss, the KL anchor and the statistics we report."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from agent.common import summarize_results, wilson
from agent.train_ppo import clipped_policy_loss, compute_gae, kl_to_reference, win_rate
from sim.env import decode_action, encode_action, random_masked_actions


def test_gae_matches_hand_computation():
    rew = np.array([[0.0], [0.0], [1.0]], dtype=np.float32)
    val = np.array([[0.5], [0.6], [0.7]], dtype=np.float32)
    done = np.array([[0.0], [0.0], [1.0]], dtype=np.float32)
    last_val = np.array([0.9], dtype=np.float32)
    gamma, lam = 0.9, 0.8
    adv, ret = compute_gae(rew, val, done, last_val, gamma, lam)
    d2 = 1.0 - 0.7  # terminal step: no bootstrap from last_val
    d1 = 0.0 + gamma * 0.7 - 0.6
    d0 = 0.0 + gamma * 0.6 - 0.5
    a2 = d2
    a1 = d1 + gamma * lam * a2
    a0 = d0 + gamma * lam * a1
    assert np.allclose(adv[:, 0], [a0, a1, a2], atol=1e-6)
    assert np.allclose(ret, adv + val)


def test_gae_does_not_leak_across_episode_boundaries():
    rew = np.array([[5.0], [0.0]], dtype=np.float32)
    val = np.zeros((2, 1), dtype=np.float32)
    done = np.array([[1.0], [0.0]], dtype=np.float32)
    adv, _ = compute_gae(rew, val, done, np.array([100.0], dtype=np.float32), 0.99, 0.95)
    assert adv[0, 0] == pytest.approx(5.0)  # the next episode's large value must not flow back


def test_clipped_loss_is_zero_mean_at_ratio_one():
    logp = torch.log(torch.tensor([0.2, 0.5, 0.3, 0.9]))
    adv = torch.tensor([1.0, -1.0, 2.0, -2.0])
    loss, clipfrac = clipped_policy_loss(logp, logp.clone(), adv, clip=0.1)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)  # normalized advantages average to zero
    assert clipfrac == 0.0


def test_clipped_loss_reports_clipped_fraction():
    old = torch.zeros(4)
    new = torch.tensor([0.0, 0.5, -0.5, 0.01])  # ratios 1, 1.65, 0.61, 1.01
    _, clipfrac = clipped_policy_loss(new, old, torch.tensor([1.0, 1.0, -1.0, -1.0]), clip=0.1)
    assert clipfrac == pytest.approx(0.5)


def test_kl_to_reference_is_zero_for_identical_policies_and_positive_otherwise():
    lq = torch.log_softmax(torch.randn(6, 5), 1)
    lt = torch.log_softmax(torch.randn(2, 576), 1)
    assert kl_to_reference(lq, lq, lt, lt).item() == pytest.approx(0.0, abs=1e-6)
    other = torch.log_softmax(torch.randn(6, 5), 1)
    assert kl_to_reference(lq, other, None, None).item() > 0


def test_win_rate_helper():
    assert win_rate([]) is None
    assert win_rate([{"winner": "player"}, {"winner": "enemy"}, {"winner": "draw"}, {"winner": "player"}]) == 0.5


def test_wilson_interval_known_values():
    lo, hi = wilson(996, 1000)
    assert (round(lo, 4), round(hi, 4)) == (0.9898, 0.9984)  # matches runs/eval_baselines.json
    lo, hi = wilson(520, 1000)
    assert lo < 0.52 < hi
    assert hi - lo < 0.07
    assert wilson(0, 0) == (0.0, 0.0)


def test_summarize_results():
    games = [
        {"winner": "player", "crowns": [3, 0]},
        {"winner": "enemy", "crowns": [0, 1]},
        {"winner": "draw", "crowns": [1, 1]},
        {"winner": "player", "crowns": [2, 1]},
    ]
    s = summarize_results(games)
    assert s == {"win_rate": 0.5, "loss_rate": 0.25, "draw_rate": 0.25, "crowns_for": 1.5, "crowns_against": 0.75}
    with pytest.raises(ValueError):
        summarize_results([])


def test_action_codec_round_trip():
    assert decode_action(0) is None
    for slot, col, row in [(0, 0, 0), (3, 17, 31), (2, 9, 16)]:
        assert decode_action(encode_action(slot, col, row)) == (slot, col, row)


def test_random_masked_actions_only_picks_legal_moves():
    rng = np.random.default_rng(0)
    mask = np.zeros((50, 2305), dtype=bool)
    mask[:, 0] = True
    mask[:, 100:110] = True
    acts = random_masked_actions(mask, rng)
    assert mask[np.arange(50), acts].all()
    assert (random_masked_actions(mask, rng, p_wait=1.0) == 0).all()
