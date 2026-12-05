"""Live observation builder: screen-read state is sanitized and encoded exactly as the simulator does."""

from __future__ import annotations

import math

import numpy as np
import pytest

from live.obs_builder import (
    CARD_IDS,
    CARD_META,
    N_ACTIONS,
    OBS_DIM,
    TILES,
    G,
    build_mask,
    build_obs,
    elixir_mult,
    sanitize_state,
    troop_grid,
)

SPELL = next(c for c in CARD_IDS if CARD_META[c]["kind"] == "spell")
TROOP = next(c for c in CARD_IDS if CARD_META[c]["kind"] != "spell")


def state(**overrides):
    base = {
        "elixir": 7.0,
        "time": 30.0,
        "towers": {"my": [1.0, 1.0, 1.0], "enemy": [1.0, 1.0, 1.0]},
        "hand": [TROOP, SPELL, TROOP, SPELL],
        "next_card": TROOP,
        "units": [{"card": TROOP, "side": "enemy", "x": 9.0, "y": 20.0, "hp": 0.5}],
    }
    base.update(overrides)
    return base


def test_obs_has_contract_shape_and_dtype():
    obs = build_obs(state())
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert obs[G] == pytest.approx(0.7)
    assert np.isfinite(obs).all()


@pytest.mark.parametrize(
    "junk",
    [
        {"elixir": math.nan},
        {"elixir": math.inf},
        {"elixir": "seven"},
        {"elixir": -3},
        {"elixir": 99},
        {"time": -10},
        {"towers": {"my": [2.0, -1.0], "enemy": None}},
        {"hand": ["not-a-card", None]},
        {"next_card": "<script>"},
        {"units": [{"card": TROOP, "side": "enemy", "x": 1e9, "y": -1e9, "hp": 7}]},
        {"units": [{"card": "unknown", "side": "enemy", "x": 1, "y": 1}, "not-a-dict", {"side": "sideways"}]},
    ],
)
def test_malformed_perception_is_clamped_not_propagated(junk):
    obs = build_obs(state(**junk))
    assert obs.shape == (OBS_DIM,)
    assert np.isfinite(obs).all()
    assert 0.0 <= obs[G] <= 1.0  # elixir fraction
    assert (obs[G + 4 : G + 10] >= 0).all()
    assert (obs[G + 4 : G + 10] <= 1).all()
    assert build_mask(obs)[0]  # waiting is always legal


def test_sanitize_drops_unknown_cards_and_fills_missing_fields():
    clean = sanitize_state({"hand": ["bogus"], "units": [{"card": "bogus", "side": "my"}]})
    assert clean["hand"] == [None, None, None, None]
    assert clean["units"] == []
    assert clean["towers"] == {"my": [0.0, 0.0, 0.0], "enemy": [0.0, 0.0, 0.0]}
    assert clean["elixir"] == 0.0


def test_mask_gates_cards_by_elixir_cost():
    cheap_state = state(elixir=0.0)
    mask = build_mask(build_obs(cheap_state))
    assert mask[0]
    assert not mask[1:].any()
    rich = build_mask(build_obs(state(elixir=10.0)))
    assert rich.shape == (N_ACTIONS,)
    assert rich[1:].any()


def test_spells_can_target_anywhere_but_troops_only_own_half():
    mask = build_mask(build_obs(state(elixir=10.0)))
    troop_tiles = mask[1 : 1 + TILES].reshape(32, 18)  # slot 0 holds a troop
    spell_tiles = mask[1 + TILES : 1 + 2 * TILES].reshape(32, 18)  # slot 1 holds a spell
    assert spell_tiles.all()
    assert not troop_tiles[:15].any()  # enemy half is closed while both princess towers stand
    assert troop_tiles[20:].all()


def test_destroyed_princess_tower_opens_that_lane():
    closed = troop_grid([True, True, True])
    left_open = troop_grid([False, True, True])
    assert not closed[10, 2]
    assert left_open[10, 2]
    assert not left_open[10, 15]  # the right lane stays closed


def test_elixir_multiplier_schedule():
    assert [elixir_mult(t) for t in (0, 119.9, 120, 239.9, 240, 300)] == [1, 1, 2, 2, 3, 3]
