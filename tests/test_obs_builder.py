"""Live obs/mask builder must agree with the simulator's own masks."""

import numpy as np

from live.obs_builder import CARD_IDS, CARD_META, DeckTracker, build_mask
from sim.env import TILES, CREnv, random_masked_actions


def test_python_mask_matches_server_mask():
    rng = np.random.default_rng(0)
    checked = towers_down = 0
    with CREnv(16, 4, enemy_deck="random") as env:
        obs, mask = env.reset(seeds=range(500, 516))
        for _ in range(700):
            for i in range(16):
                diff = np.flatnonzero(build_mask(obs[i]) != mask[i])
                for a in diff:  # only float32 elixir==cost boundary cases may differ
                    card = CARD_IDS[int(obs[i, 394 + (a - 1) // TILES]) - 1]
                    assert abs(obs[i, 384] * 10 - CARD_META[card]["cost"]) < 1e-3, (a, card)
                checked += 1
                towers_down += int((obs[i, 384 + 7 : 384 + 9] == 0).any())
            # teacher-free: random play so enemy towers sometimes fall
            obs, mask, *_ = env.step(random_masked_actions(mask, rng))
    assert checked > 10000
    assert towers_down > 100


def test_deck_tracker_cycle():
    deck = ["a", "b", "c", "d", "e", "f", "g", "h"]
    t = DeckTracker(deck)
    assert t.update(["a", "b", "c", "d"]) == "e"
    assert t.update(["e", "b", "c", "d"]) == "f"  # played a, e came in; a to the back
    assert t.queue == ["f", "g", "h", "a"]
