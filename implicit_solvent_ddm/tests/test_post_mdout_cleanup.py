"""The post-analysis ``mdout`` is deleted once its parquet exists.

An ``imin=5`` re-score prints a 20-line FINAL RESULTS block per frame, so a 10k-frame mdout
spends ~7.4 MB of text on the 10k energies ``simulation_mdout.parquet.gzip`` stores in ~0.6 MB.
MBAR needs N^2 of those per leg, which made post-processing ~85% of a finished run's disk
(measured: 7.3 of 11.6 GB for one beta-cyclodextrin guest).

``os.remove(mdout)`` was the behaviour from 49be875 until f34b778 commented it out while
debugging a Fortran crash in post-analysis and never restored it. These tests pin the
restored behaviour and, just as importantly, the two cases that must NOT delete:

* ``compress=False`` -- no parquet is written, so the text is the only copy on disk.
* ``mdout_id`` set -- the file came from the Toil jobStore, which owns it (``readGlobalFile``
  may hand back a hard link into its cache) and writes no network parquet to replace it.

Run with::

    pytest implicit_solvent_ddm/tests/test_post_mdout_cleanup.py -v
"""
import os

import pandas as pd
import pytest

from implicit_solvent_ddm import postTreatment


RUN_ARGS = {
    "topology": "host_guest",
    "state_label": "lambda_window",
    "traj_state_label": "lambda_window",
    "charge": 1.0,
    "traj_charge": 1.0,
    "conformational_restraint": "0.0",
    "trajectory_restraint_conrest": "0.0",
    "extdiel": 78.5,
    "traj_extdiel": 78.5,
}


class _FakeJob:
    """Only the two fileStore/log hooks create_mdout_dataframe touches."""

    def __init__(self, served=None):
        self.served = served

    def log(self, *_args, **_kwargs):
        pass

    @property
    def fileStore(self):
        return self

    def readGlobalFile(self, _file_id):
        return self.served


@pytest.fixture
def stub(monkeypatch):
    """Bypass the mdout parser and the path->labels Dirstruct; neither is under test."""
    monkeypatch.setattr(
        postTreatment, "min_to_dataframe",
        lambda _path: pd.DataFrame({"ENERGY": [1.0, 2.0, 3.0]}),
    )

    class _Dirstruct:
        def __init__(self, *_args, **_kwargs):
            self.dirStruct = self
            self.parameters = {}

        @staticmethod
        def fromPath2Dict(_path):
            return dict(RUN_ARGS)

    monkeypatch.setattr(postTreatment, "Dirstruct", _Dirstruct)


def _write_mdout(tmp_path):
    mdout = tmp_path / "mdout"
    mdout.write_text("sander banner text standing in for 7.4 MB\n")
    return mdout


def test_mdout_removed_once_parquet_is_written(stub, tmp_path):
    mdout = _write_mdout(tmp_path)
    postTreatment.create_mdout_dataframe(
        _FakeJob(), dict(RUN_ARGS), "dirstruct", str(tmp_path)
    )
    assert (tmp_path / "simulation_mdout.parquet.gzip").exists()
    assert not mdout.exists()


def test_parquet_holds_the_energies_the_mdout_carried(stub, tmp_path):
    """Deleting is only safe because the parquet is a faithful replacement."""
    _write_mdout(tmp_path)
    returned = postTreatment.create_mdout_dataframe(
        _FakeJob(), dict(RUN_ARGS), "dirstruct", str(tmp_path)
    )
    stored = pd.read_parquet(tmp_path / "simulation_mdout.parquet.gzip")
    assert list(stored["ENERGY"]) == [1.0, 2.0, 3.0]
    assert list(stored["ENERGY"]) == list(returned["ENERGY"])


def test_keep_mdout_preserves_the_text(stub, tmp_path):
    """The debugging escape hatch f34b778 should have used instead of commenting out."""
    mdout = _write_mdout(tmp_path)
    postTreatment.create_mdout_dataframe(
        _FakeJob(), dict(RUN_ARGS), "dirstruct", str(tmp_path), keep_mdout=True
    )
    assert (tmp_path / "simulation_mdout.parquet.gzip").exists()
    assert mdout.exists()


def test_no_parquet_means_no_delete(stub, tmp_path):
    """compress=False writes nothing to output_dir, so the mdout is the only copy."""
    mdout = _write_mdout(tmp_path)
    postTreatment.create_mdout_dataframe(
        _FakeJob(), dict(RUN_ARGS), "dirstruct", str(tmp_path), compress=False
    )
    assert not (tmp_path / "simulation_mdout.parquet.gzip").exists()
    assert mdout.exists()


def test_jobstore_mdout_is_left_to_toil(stub, tmp_path):
    """With export off the mdout is Toil's file, not ours, even though a parquet is written."""
    served = tmp_path / "jobstore_copy"
    served.write_text("sander banner text\n")
    network_mdout = _write_mdout(tmp_path)
    postTreatment.create_mdout_dataframe(
        _FakeJob(served=str(served)), dict(RUN_ARGS), "dirstruct", str(tmp_path),
        mdout_id="fake-file-id",
    )
    assert served.exists()
    assert network_mdout.exists()
