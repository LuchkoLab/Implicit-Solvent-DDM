"""End-to-end CB7 run with ``conformational_restraint: rmsd`` on the in-solvent cycle.

Runs the same short CB7 system as ``run_workflow`` (sander, 100 steps per window) but with the
pairwise network replaced by RMSD colvars, and checks the wiring the unit tests cannot: every MD
window ran with NFE active, no pairwise ``&rst`` record reached any window, and post-analysis scored
the restraint band so the cycle closes on a finite free energy. Writes under ``mdgb_rmsd/`` with its
own jobstore, so it cannot collide with ``run_workflow``.

    pytest implicit_solvent_ddm/tests/test_rmsd_workflow.py -m workflow
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import pytest
import yaml
from toil.common import Toil
from toil.job import Job

from implicit_solvent_ddm.config import Config
from implicit_solvent_ddm.implicit_ddm_workflow import ddm_workflow

pytestmark = pytest.mark.workflow

TESTS = os.path.dirname(os.path.realpath(__file__))
OUT = "mdgb_rmsd"


@pytest.fixture(scope="module")
def rmsd_workflow():
    with open(os.path.join(TESTS, "input_files", "config.yaml")) as handle:
        raw = yaml.safe_load(handle)
    raw["hardware_parameters"]["output_directory_name"] = OUT
    raw["hardware_parameters"]["cache_directory_output"] = OUT
    raw["workflow"]["intermediate_states_arguments"].update(
        conformational_restraint="rmsd",
        rmsd_receptor_tolerance=0.4,
        rmsd_ligand_tolerance=0.2,
        decouple_in_solvent=True,
        lj_scale_windows=[0.2],
        screening_windows=[0.5],
    )
    config = Config.from_config(raw)
    config.workflow.ignore_receptor_endstate = False
    os.makedirs(config.system_settings.top_directory_path, exist_ok=True)

    options = Job.Runner.getDefaultOptions("./toilRmsdWorkflowRun")
    options.logLevel = "INFO"
    options.clean = "always"
    options.workDir = os.getcwd()
    with Toil(options) as toil:
        config.endstate_files.toil_import_parameters(toil=toil)
        config.intermediate_args.toil_import_user_mdin(toil=toil)
        config.inputs["min_mdin"] = str(
            toil.import_file("file://" + os.path.join(TESTS, "input_files", "min.mdin"))
        )
        toil.start(Job.wrapJobFn(ddm_workflow, config))
    return config


def _window_dirs(system):
    return sorted({os.path.dirname(p) for p in glob.glob(f"{OUT}/{system}/**/mdout", recursive=True)})


@pytest.mark.parametrize("system", ["cb7-mol01", "CB7", "M01"])
def test_every_window_ran_with_the_rmsd_colvar(rmsd_workflow, system):
    windows = _window_dirs(system)
    assert windows, f"no MD windows were exported for {system}"
    for window in windows:
        with open(os.path.join(window, "mdout")) as handle:
            mdout = handle.read()
        assert "MULTI_RMSD" in mdout, f"{window} ran without the NFE colvar"


@pytest.mark.parametrize("system", ["cb7-mol01", "CB7", "M01"])
def test_no_pairwise_record_reached_a_window(rmsd_workflow, system):
    for window in _window_dirs(system):
        path = os.path.join(window, "restraint.RST")
        if not os.path.exists(path):
            continue
        with open(path) as handle:
            records = len(re.findall(r"&rst", handle.read()))
        # the complex keeps exactly the six Boresch terms; the apo legs keep none
        assert records == (6 if system == "cb7-mol01" else 0), f"{path}: {records} &rst records"


def test_cycle_closes_on_a_finite_free_energy(rmsd_workflow):
    deltas = glob.glob(f"{OUT}/.cache/cb7-mol01/deltaG_*.h5")
    assert deltas, "no deltaG table was written"
    delta = pd.read_hdf(deltas[0])
    assert np.isfinite(delta["deltaG"].values).all()


def test_the_restraint_band_is_scored(rmsd_workflow):
    # Without the analytic term every band window is the same Hamiltonian and MBAR returns a
    # restraint free energy of exactly zero across the receptor ladder.
    fe = pd.read_hdf(glob.glob(f"{OUT}/.cache/cb7-mol01/receptor_*_fe.h5")[0])
    assert abs(float(fe.values[0, -1])) > 1e-6
