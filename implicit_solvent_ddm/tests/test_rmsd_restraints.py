"""Pure unit tests for the RMSD conformational restraint (both ladders).

``conformational_restraint: rmsd`` keeps the force-constant ladder and swaps the pairwise network for
per-group flat-bottom RMSD colvars; ``rmsd_tolerance_windows`` walks the flat-bottom edge at fixed k.
Both must render the same Hamiltonian into the MD ``cv.in`` that post-analysis scores, which is what
these tests pin down. No Toil, no AMBER. Run with::

    pytest implicit_solvent_ddm/tests/test_rmsd_restraints.py -v
"""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from implicit_solvent_ddm.config import IntermediateStateArgs
from implicit_solvent_ddm.matrix_order import cycle_steps_from_config
from implicit_solvent_ddm.nfe_energy import band_restraint_energy, flat_bottom_energy, group_restraint_energy
from implicit_solvent_ddm.restraints import render_cv_text

MDIN = os.path.join(os.path.dirname(os.path.realpath(__file__)), "input_files", "intermediate.mdin")

CON = [-8.0, -7.571428571428571, -2.0, 4.0]
ORIENT = [-4.0, -3.5714285714285716, 2.0, 8.0]


def _args(**overrides):
    kwargs = dict(
        exponent_conformational_forces=list(CON),
        exponent_orientational_forces=list(ORIENT),
        restraint_type=2,
        igb_solvent=2,
        mdin_intermediate_file=MDIN,
        temperature=298,
    )
    kwargs.update(overrides)
    return IntermediateStateArgs(**kwargs)


# --------------------------------------------------------------------------------------------------
# Config: the force-constant ladder is pairwise mode with a different restraint form
# --------------------------------------------------------------------------------------------------
def test_pairwise_is_the_default():
    args = _args()
    assert args.conformational_restraint == "pairwise"
    assert not args.rmsd_restraints
    assert not args.rmsd_mode


def test_force_ladder_keeps_the_pairwise_schedule():
    pairwise, rmsd = _args(), _args(conformational_restraint="rmsd")
    assert rmsd.rmsd_restraints and not rmsd.rmsd_mode
    np.testing.assert_array_equal(rmsd.conformational_restraints_forces, pairwise.conformational_restraints_forces)
    assert rmsd.exponent_conformational_forces_list == pairwise.exponent_conformational_forces_list
    assert rmsd.strongest_conformational_restraint == pairwise.strongest_conformational_restraint == 16.0
    # the Boresch distance ladder is untouched
    np.testing.assert_array_equal(rmsd.boresch_distance_forces, pairwise.boresch_distance_forces)


def test_force_ladder_keeps_force_ordering_in_the_cycle():
    config = SimpleNamespace(
        intermediate_args=_args(conformational_restraint="rmsd", decouple_in_solvent=True,
                                lj_scale_windows=[0.2], screening_windows=[0.5]),
        endstate_method=SimpleNamespace(endstate_state_label="endstate"),
    )
    steps = cycle_steps_from_config(config)
    assert steps.restraint_coordinate == "force"
    assert steps.receptor_order[-1] == ("lambda_window", "78.5", "1.0", "4.0")


def test_tolerance_ladder_implies_rmsd():
    args = _args(rmsd_tolerance_windows=[1.5, 1.0, 0.5, 0.0])
    assert args.rmsd_mode and args.rmsd_restraints
    assert args.conformational_restraint == "rmsd"


@pytest.mark.parametrize(
    "overrides",
    [
        dict(conformational_restraint="positional"),
        dict(conformational_restraint="rmsd", rmsd_ligand_tolerance=-0.1),
        dict(conformational_restraint="rmsd", rmsd_force_scale=0.0),
        dict(conformational_restraint="rmsd", receptor_ramp_mask=":1-5"),
    ],
)
def test_rejects_bad_rmsd_settings(overrides):
    with pytest.raises(ValueError):
        _args(**overrides)


# --------------------------------------------------------------------------------------------------
# Per-group anchors: one table for the MD cv.in and the post-analysis energy
# --------------------------------------------------------------------------------------------------
def test_force_ladder_anchors_fix_r3_and_walk_k():
    args = _args(conformational_restraint="rmsd", rmsd_receptor_tolerance=0.4,
                 rmsd_ligand_tolerance=0.2, rmsd_force_scale=2.0)
    anchors = args.rmsd_group_anchors(16.0)
    assert anchors["receptor"] == (0.4, 32.0)
    assert anchors["ligand"] == (0.2, 32.0)
    assert anchors["site"] == (0.4, 32.0)  # defaults to the receptor edge
    assert args.rmsd_group_anchors(2.0 ** -8)["receptor"] == (0.4, 2.0 * 2.0 ** -8)


def test_tolerance_ladder_anchors_scale_r3_at_fixed_k():
    args = _args(rmsd_tolerance_windows=[1.5, 1.0, 0.5, 0.0], rmsd_force_constant=100.0,
                 rmsd_ligand_tolerance_scale=0.5)
    anchors = args.rmsd_group_anchors(1.0)
    assert anchors["receptor"] == (1.0, 100.0)
    assert anchors["ligand"] == (0.5, 100.0)


def test_label_lookup_returns_the_exact_spring_constant():
    args = _args(conformational_restraint="rmsd")
    # -7.571428... is labelled -7.571; recomputing 2**-7.571 would be ~0.003% off the MD's k
    assert args.ladder_value_for_label("-7.571") == pytest.approx(2.0 ** -7.571428571428571, rel=0, abs=0)
    assert args.ladder_value_for_label(4.0) == 16.0
    with pytest.raises(ValueError):
        args.ladder_value_for_label("3.0")


def test_label_lookup_on_the_tolerance_ladder():
    args = _args(rmsd_tolerance_windows=[1.5, 1.0, 0.5, 0.0])
    assert args.ladder_value_for_label("0.5") == 0.5


# --------------------------------------------------------------------------------------------------
# Energies
# --------------------------------------------------------------------------------------------------
def test_flat_bottom_is_half_k_beyond_the_edge():
    # pmemd reports the &pmd bias as exactly 0.5*k*(R - r3)^2 (checked against RESTRAINT in mdout)
    rmsd = np.array([0.1, 0.4, 0.6, 1.0])
    np.testing.assert_allclose(flat_bottom_energy(rmsd, r3=0.4, k1=50.0), [0.0, 0.0, 1.0, 9.0])


def test_group_energy_sums_each_group_at_its_own_anchor():
    series = {"receptor": np.array([0.5, 0.3]), "ligand": np.array([0.3, 0.1])}
    anchors = {"receptor": (0.4, 100.0), "ligand": (0.2, 100.0)}
    energy = group_restraint_energy(series, anchors)
    np.testing.assert_allclose(energy, [0.5 * 100 * 0.1 ** 2 * 2, 0.0])


def test_group_energy_refuses_a_group_without_an_anchor():
    with pytest.raises(ValueError):
        group_restraint_energy({"receptor": [0.5], "ligand": [0.1]}, {"receptor": (0.4, 1.0)})


def test_band_energy_is_the_shared_k_special_case():
    series = {"receptor": np.array([0.9, 1.4]), "ligand": np.array([0.2, 0.8])}
    band = band_restraint_energy(series, 1.0, 10.0, scales={"ligand": 0.5})
    group = group_restraint_energy(series, {"receptor": (1.0, 10.0), "ligand": (0.5, 10.0)})
    np.testing.assert_allclose(band, group)


# --------------------------------------------------------------------------------------------------
# cv.in rendering
# --------------------------------------------------------------------------------------------------
def _spec():
    return {
        "members:complex": np.array(["receptor", "ligand"], dtype=object),
        "members:receptor": np.array(["receptor"], dtype=object),
        "members:ligand": np.array(["ligand"], dtype=object),
        "idx:complex:receptor": np.array([0, 1]),
        "idx:complex:ligand": np.array([2]),
        "idx:receptor:receptor": np.array([0, 1]),
        "idx:ligand:ligand": np.array([0]),
        "ref:receptor": np.zeros((2, 3)),
        "ref:ligand": np.ones((1, 3)),
    }


def _anchor_lines(text):
    return [line.strip() for line in text.splitlines() if line.strip().startswith("anchor_")]


def test_cv_text_gives_each_group_its_own_edge_and_spring():
    text = render_cv_text(_spec(), "complex", {"receptor": (0.4, 16.0), "ligand": (0.2, 16.0)})
    assert text.count("&colvar") == 2
    assert _anchor_lines(text) == [
        "anchor_position = -10.0, 0.0, 0.4, 1000.0",
        "anchor_strength = 16.0, 16.0",
        "anchor_position = -10.0, 0.0, 0.2, 1000.0",
        "anchor_strength = 16.0, 16.0",
    ]
    # complex indices are written one-based in the complex frame
    assert "cv_i = 3," in text


def test_apo_legs_carry_only_their_own_group():
    anchors = {"receptor": (0.4, 1.0), "ligand": (0.2, 1.0)}
    assert render_cv_text(_spec(), "receptor", anchors).count("&colvar") == 1
    ligand = render_cv_text(_spec(), "ligand", anchors)
    assert ligand.count("&colvar") == 1 and "cv_i = 1," in ligand


def test_cv_text_refuses_a_missing_anchor():
    with pytest.raises(ValueError):
        render_cv_text(_spec(), "complex", {"receptor": (0.4, 1.0)})
