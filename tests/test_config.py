"""Config tests — the decisions file is load-bearing, so it gets proof.

Frozen facts asserted here come from the milestone rulings (M01
prompts 4-6) and CHANNELS.md; a config drift fails here before it can
scramble any physics.
"""

import numpy as np

from tll import config


def test_channel_names_frozen_order():
    assert config.CHANNEL_NAMES == ("grip", "connective", "cardiovascular", "decision")


def test_decay_tau_matches_frozen_numbers():
    assert config.DECAY_TAU_HOURS == {
        "grip": 6.0,
        "connective": 96.0,
        "cardiovascular": 20.0,
        "decision": 40.0,
    }


def test_all_taus_positive():
    assert all(t > 0 for t in config.DECAY_TAU_HOURS.values())


def test_camp_days_is_twelve_weeks():
    assert config.CAMP_DAYS == 84


def test_round_types_frozen_list():
    assert config.ROUND_TYPES == (
        "drilling",
        "hardrolling",
        "lightrolling",
        "conditioning",
        "strength",
    )


# --- the tables of numbers (M01 Prompt 5 zone) -------------------------


def test_round_type_mix_exists_and_sums_to_one():
    # The frozen mix: drilling 0.35, hardrolling 0.20, lightrolling 0.20,
    # conditioning 0.15, strength 0.10.
    assert hasattr(config, "ROUND_TYPE_MIX"), (
        "config.ROUND_TYPE_MIX missing — M01 Prompt 5 assigned task"
    )
    assert config.ROUND_TYPE_MIX == {
        "drilling": 0.35,
        "hardrolling": 0.20,
        "lightrolling": 0.20,
        "conditioning": 0.15,
        "strength": 0.10,
    }
    assert abs(sum(config.ROUND_TYPE_MIX.values()) - 1.0) < 1e-9


def test_round_minutes_mean_table_exists_and_sane():
    assert hasattr(config, "ROUND_MINUTES_MEAN"), (
        "config.ROUND_MINUTES_MEAN missing — M01 Prompt 5 assigned task"
    )
    assert set(config.ROUND_MINUTES_MEAN) == set(config.ROUND_TYPES)
    assert all(m > 0 for m in config.ROUND_MINUTES_MEAN.values())


def test_athlete_sampling_ranges_exist_and_are_frozen():
    # Recovery multipliers: lognormal sigma 0.25 per channel. Sensitivity:
    # normal(1.0, 0.15) clipped [0.6, 1.4]. Biases: normal(0, 0.2).
    assert hasattr(config, "RECOVERY_LOGNORMAL_SIGMA"), (
        "config.RECOVERY_LOGNORMAL_SIGMA missing — M01 Prompt 5 assigned task"
    )
    assert config.RECOVERY_LOGNORMAL_SIGMA == 0.25
    assert config.SENSITIVITY_MEAN == 1.0
    assert config.SENSITIVITY_SIGMA == 0.15
    assert config.SENSITIVITY_CLIP == (0.6, 1.4)
    assert config.BIAS_SIGMA == 0.2


# --- the coupling matrix (M01 Prompt 6) --------------------------------


def test_coupling_matrix_shape_and_zero_diagonal():
    assert config.COUPLING_MATRIX.shape == (4, 4)
    assert np.all(np.diag(config.COUPLING_MATRIX) == 0.0)


def test_coupling_entries_small_and_storied():
    # Every nonzero entry has magnitude under 0.05 — couplings this
    # small keep the system stable and the linearization honest.
    nz = config.COUPLING_MATRIX[np.nonzero(config.COUPLING_MATRIX)]
    assert np.all(np.abs(nz) < 0.05)
    # The four storied couplings exist (connective->grip, connective->cardio,
    # decision->cardio 0.01, cardio->decision 0.03):
    i = {name: k for k, name in enumerate(config.CHANNEL_NAMES)}
    assert config.COUPLING_MATRIX[i["grip"], i["connective"]] == 0.02
    assert config.COUPLING_MATRIX[i["cardiovascular"], i["connective"]] == 0.02
    assert config.COUPLING_MATRIX[i["cardiovascular"], i["decision"]] == 0.01
    assert config.COUPLING_MATRIX[i["decision"], i["cardiovascular"]] == 0.03
