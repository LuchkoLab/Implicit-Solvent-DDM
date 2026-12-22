"""Tests for the job monitor (``monitor.py``) and the status events it reads (``status.py``).

The monitor turns each run's status events (``<complex>_job_NNN.status.<host>.jsonl``) and its Toil
leader log (``<complex>_job_NNN.txt``) into the run's state, its window table and its failure
cards. Runs from before the status events have only the log, and get a log-only view.

No AMBER, no Toil workflow: every test writes a small made-up batch into ``tmp_path``. Run with::

    pytest implicit_solvent_ddm/tests/test_monitor.py -v
"""
import json
import os

import pytest

from implicit_solvent_ddm import monitor, status

T0 = 1_700_000_000.0  # the made-up runs' first event; event i is written at T0 + i


def _window(folder, label, needs_md, **values):
    """One window of a ``plan`` event, as workflow_phases writes it."""
    return dict(output_dir=folder, state_label=label, needs_md=needs_md, **values)


def _write_attempt(batch, name, events=None, log="", attempt=1):
    """Write one attempt's leader log and, when ``events`` is given, its status file."""
    prefix = os.path.join(batch, f"{name}_job_{attempt:03d}")
    with open(prefix + ".txt", "w") as fh:
        fh.write(log)
    os.utime(prefix + ".txt", (T0, T0))  # the stall check also looks at the log's last write
    if events is not None:
        with open(prefix + ".status.node1.jsonl", "w") as fh:
            for i, (event, fields) in enumerate(events):
                record = {"time": T0 + i, "host": "node1", "pid": 1, "event": event, **fields}
                fh.write(json.dumps(record) + "\n")


def _batch(path):
    batch = monitor.Batch(str(path), stall_minutes=30)
    batch.refresh()
    return batch


def _start(name, **fields):
    """``run_start`` and the four phase messages that bring a run to its MD stage."""
    return [("run_start", dict(complex=name, attempt=1, endstate_label="remd", **fields))] + [
        ("phase", {"message": f"✓ Phase {n} Complete: test"}) for n in (1, 2, 3, 4)
    ]


# A ligand leg part way through: one MD window running, one queued; the endstate trajectory's
# re-scoring has one cell done, one loaded from an earlier run and one failed.
RUNNING = _start("ligA", restraint_coordinate="force") + [
    ("plan", dict(leg="ligand", md_only=False, windows=[
        _window("/e", "remd", False),
        _window("/l1", "lambda_window", True, conformational_restraint=-1.0),
        _window("/l2", "lambda_window", True, conformational_restraint=-5.0),
        _window("/nfb", "no_flat_bottom", None),
    ])),
    ("post_row", dict(leg="ligand", trajectory="/e", cells=[
        {"cell": "scheduled", "output_dir": "/p/e-e"},
        {"cell": "cached", "output_dir": "/p/e-l1"},
        {"cell": "scheduled", "output_dir": "/p/e-l2"},
        {"cell": "not_needed"},
    ])),
    ("job_start", dict(output_dir="/l1", phase="intermediate_md", runtype="md")),
    ("job_start", dict(output_dir="/p/e-e", phase="post_analysis", runtype="post")),
    ("job_end", dict(output_dir="/p/e-e", phase="post_analysis", runtype="post", wall_s=3)),
    ("job_start", dict(output_dir="/p/e-l2", phase="post_analysis", runtype="post")),
    ("job_fail", dict(output_dir="/p/e-l2", phase="post_analysis", runtype="post", returncode=1,
                      command="sander -O", stderr="", stdout="",
                      mdout_tails="  mdout:\n    Maximum number of minimization cycles reached.")),
]

# A Toil 8 leader log from before the status events: one AMBER failure retried once (v1, v2),
# then the job that waited on it.
OLD_LOG = """\
[2023-11-14T22:13:20-0800] [MainThread] [I] [toil.leader] Got message from job at time x: ✓ Phase 1 Complete: y
[2023-11-14T22:14:20-0800] [MainThread] [I] [toil.leader] Got message from job at time x: [TIMING] phase=intermediate_md wall_s=3.0 cores=1 gpu=1 end=1
[2023-11-14T22:15:20-0800] [MainThread] [W] [toil.leader] Job failed with exit value 1: 'Simulation' kind-Simulation/instance-aaa v1
Exit reason: FAILED
[2023-11-14T22:15:20-0800] [MainThread] [W] [toil.leader] Log from job "'Simulation' kind-Simulation/instance-aaa v1" follows:
=========>
\tTraceback (most recent call last):
\t  File "x.py", line 1, in run
\tRuntimeError: AMBER exited 1 running minimization in /out/lambda_window/-5.0
\t  command: sander -O -i a
\t  stderr: Note: IEEE_UNDERFLOW_FLAG
\t  stdout:
\t  mdout:
\t    Maximum number of minimization cycles reached.
<=========
[2023-11-14T22:16:20-0800] [MainThread] [W] [toil.leader] Log from job "'Simulation' kind-Simulation/instance-aaa v2" follows:
=========>
\tRuntimeError: AMBER exited 1 running minimization in /out/lambda_window/-5.0
\t  command: sander -O -i a
\t  mdout:
\t    Maximum number of minimization cycles reached.
<=========
[2023-11-14T22:17:20-0800] [MainThread] [I] [toil.leader] Failed jobs at end of the run: 'Simulation' kind-Simulation/instance-aaa v2 'run_intermediate_and_post' kind-run_i/instance-bbb v1
[2023-11-14T22:17:21-0800] [MainThread] [I] [toil.common] Finished toil run with 2 failed jobs.
"""


# ---- a run's state ----

def test_running_run_counts_md_and_rescoring(tmp_path):
    _write_attempt(tmp_path, "ligA", RUNNING)
    (row,) = _batch(tmp_path).overview(now=T0 + 60)["runs"]
    assert row["state"] == "running"
    assert row["stages"][:4] == ["done"] * 4
    assert row["stages"][4] == "active"  # MD
    assert row["md"] == {"total": 2, "running": 1, "queued": 1}
    # "cached" counts as done; the total is estimated until every trajectory's row is planned.
    assert row["rescore"]["done"] == 2
    assert row["rescore"]["failed"] == 1
    assert row["rescore"]["estimated"] is True


def test_run_goes_stalled_after_no_activity(tmp_path):
    _write_attempt(tmp_path, "ligA", RUNNING)
    (row,) = _batch(tmp_path).overview(now=T0 + 2 * 3600)["runs"]
    assert row["state"] == "stalled"
    assert row["reason"].startswith("no activity for")


@pytest.mark.parametrize("end", [
    [("signal", {"name": "SIGTERM"})],
    [("signal", {"name": "SIGTERM"}), ("run_end", {"success": False, "error_type": "SystemExit"})],
])
def test_sigterm_shows_as_killed(tmp_path, end):
    _write_attempt(tmp_path, "ligA", RUNNING + end)
    (row,) = _batch(tmp_path).overview(now=T0 + 60)["runs"]
    assert (row["state"], row["reason"]) == ("killed", "SIGTERM")


def test_run_end_success_is_succeeded(tmp_path):
    _write_attempt(tmp_path, "ligA", _start("ligA") + [("run_end", {"success": True})])
    (row,) = _batch(tmp_path).overview(now=T0 + 60)["runs"]
    assert row["state"] == "succeeded"


def test_second_attempt_running_is_retrying(tmp_path):
    _write_attempt(tmp_path, "ligA", log=OLD_LOG, attempt=1)
    _write_attempt(tmp_path, "ligA", RUNNING, attempt=2)
    (row,) = _batch(tmp_path).overview(now=T0 + 60)["runs"]
    assert row["state"] == "retrying"
    assert [a["state"] for a in row["attempts"]] == ["failed", "running"]


def test_events_written_by_status_are_read_back(tmp_path, monkeypatch):
    # status.py writes the events, monitor.py reads them: the two must agree on names and format.
    monkeypatch.setenv(status.ENV_VAR, str(tmp_path / "ligC_job_001.status"))
    (tmp_path / "ligC_job_001.txt").write_text("")
    status.emit("run_start", complex="ligC", attempt=1)
    status.emit("run_end", success=True)
    (row,) = _batch(tmp_path).overview()["runs"]
    assert (row["name"], row["state"], row["from_log"]) == ("ligC", "succeeded", False)


def test_status_emit_is_off_without_a_prefix(tmp_path, monkeypatch):
    monkeypatch.delenv(status.ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    status.emit("run_start", complex="ligC")
    assert status.status_file() is None
    assert list(tmp_path.iterdir()) == []


# ---- failures ----

def test_failure_card_from_a_job_fail_event(tmp_path):
    _write_attempt(tmp_path, "ligA", RUNNING)
    (card,) = _batch(tmp_path).run("ligA", now=T0 + 60)["failures"]
    assert card["kind"] == "post"
    assert card["window"] == "/p/e-l2"
    assert card["where"] == "Ligand · Endstate trajectory, re-scored under Restraint ladder · conf 2^-5"
    assert card["cause"] == "Maximum number of minimization cycles reached."
    assert card["advice"] is not None


def test_old_run_failed_twice_from_its_log(tmp_path):
    _write_attempt(tmp_path, "ligB", log=OLD_LOG, attempt=1)
    _write_attempt(tmp_path, "ligB", log=OLD_LOG, attempt=2)
    run = _batch(tmp_path).run("ligB", now=T0 + 60)
    assert run["from_log"] is True
    assert run["state"] == "failed"
    assert [a["state"] for a in run["attempts"]] == ["failed", "failed"]
    (card,) = run["failures"]  # v1 and v2 are the same job retried: one card
    assert card["kind"] == "minimization"
    assert card["window"] == "/out/lambda_window/-5.0"
    assert card["cause"] == "Maximum number of minimization cycles reached."
    assert card["failures"] == 2
    assert card["line"] == 5  # the "Log from job ... follows:" line, where the log viewer opens
    assert card["command"] == "sander -O -i a"
    assert run["downstream"] == ["run_intermediate_and_post"]
    assert run["reason"].startswith("Maximum number of minimization cycles reached.")


# ---- the window table: rows, order and labels ----

def test_window_rows_from_the_endstate(tmp_path):
    _write_attempt(tmp_path, "ligA", RUNNING)
    (leg,) = _batch(tmp_path).run("ligA", now=T0 + 60)["legs"]
    assert [g["group"] for g in leg["groups"]] == ["Endstate", "Restraint ladder"]
    ladder = leg["groups"][1]
    # Weakest restraint first, so the ladder fills from the endstate's side.
    assert [w["label"] for w in ladder["windows"]] == ["Restraint ladder · conf 2^-5", "Restraint ladder · conf 2^-1"]
    assert [w["md"] for w in ladder["windows"]] == ["queued", "running"]
    assert ladder["axes"] == ["conf. p (k = 2^p)"]
    # The matrix columns follow the same order; the row's cells are moved with them.
    matrix = leg["matrix"]
    assert [c["label"] for c in matrix["columns"]] == [
        "Endstate", "Restraint ladder · conf 2^-5", "Restraint ladder · conf 2^-1", "Flat-bottom off"]
    assert matrix["rows"][0]["cells"] == ["done", "failed", "cached", "not_needed"]
    assert matrix["rows"][0]["failed"] == {1: "/p/e-l2"}


def _complex_window(label, con, orient, charge=1.0, extdiel=78.5):
    return {"state_label": label, "conformational_restraint": con, "orientational_restraints": orient,
            "charge": charge, "extdiel": extdiel}


def test_complex_cycle_order():
    shuffled = [
        _complex_window("no_interactions", 4.0, 8.0, charge=0.0, extdiel=0.0),
        _complex_window("lj_0.5", 4.0, 8.0, charge=0.0, extdiel=0.0),
        _complex_window("interactions", 4.0, 8.0, charge=0.0),
        _complex_window("electrostatics", 4.0, 8.0, charge=0.5),
        _complex_window("electrostatics", 4.0, 8.0, charge=0.0),
        _complex_window("lambda_window", -2.0, 2.0),
        _complex_window("lambda_window", -8.0, -4.0),
        _complex_window("remd", 0.0, 0.0),
    ]
    ordered = sorted(shuffled, key=lambda w: monitor.cycle_key(w, "remd", "force"))
    assert [monitor.window_label(w, "remd", "complex", "force") for w in ordered] == [
        "Endstate",
        "Restraint ladder · conf 2^-8 · orient 2^-4",
        "Restraint ladder · conf 2^-2 · orient 2^2",
        "electrostatics · λ=0.5",
        "electrostatics · λ=0",
        "Interactions back on",
        "LJ scaling · 0.5",
        "No interactions",
    ]


def test_rmsd_ladder_runs_from_the_largest_tolerance():
    windows = [_complex_window("lambda_window", r3, 0.0) for r3 in (0.5, 4.0, 2.0)]
    ordered = sorted(windows, key=lambda w: monitor.cycle_key(w, "remd", "rmsd"))
    assert [monitor.window_label(w, "remd", "ligand", "rmsd") for w in ordered] == [
        "Restraint ladder · r3 4 Å", "Restraint ladder · r3 2 Å", "Restraint ladder · r3 0.5 Å"]
    assert monitor.row_axes("lambda_window", "complex", "rmsd") == ["RMSD r3 (Å)", "orient. p (k = 2^p)"]


def test_ladder_without_a_recorded_mode_shows_raw_values():
    # Runs started before run_start recorded restraint_coordinate: no units can be assumed.
    window = _complex_window("lambda_window", -8.0, -4.0)
    assert monitor.window_label(window, "remd", "complex", None) == "Restraint ladder · -8.0_-4.0"


@pytest.mark.parametrize("label, name", [
    ("remd", "Endstate"),
    ("user_provided_endstate", "Endstate"),
    ("lambda_window", "Restraint ladder"),
    ("electrostatics", "electrostatics"),
    ("lj_0.25", "LJ scaling"),
    ("screening_0.5", "GB screening"),
    ("no_gb", "GB off"),
    ("some_new_state", "some_new_state"),  # unknown labels pass through unchanged
])
def test_row_names(label, name):
    assert monitor.group_name(label, "remd") == name


def test_tooltip_ends_with_the_mbar_key():
    window = _complex_window("electrostatics", 4.0, 8.0, charge=0.5)
    values = monitor.window_values(window, "complex", "force")
    assert values[0] == "charge λ = 0.5"
    assert "conformational k = 2^4" in values
    assert values[-1] == "MBAR key: (electrostatics, 78.5, 0.5, 4.0_8.0)"


# ---- the log viewer ----

def test_log_viewer_serves_only_the_logs_it_found(tmp_path):
    log = tmp_path / "ligA_job_001.txt"
    log.write_text("first\n\nthird\n")
    other = tmp_path / "secret.txt"
    other.write_text("not a run log\n")
    allowed = {os.path.realpath(log)}
    assert monitor.read_log(str(other), 1, 10, allowed) is None
    view = monitor.read_log(str(log), 2, 10, allowed)
    assert view["lines"] == [[1, "first", False], [2, "", True], [3, "third", False]]


# ---- the overlap heat map ----

def test_mbar_key_matches_the_energy_matrix():
    window = _complex_window("lambda_window", -2, 8)
    # Numbers as str(float(v)), as block_mbar.state_key writes them; the apo legs' keys carry the
    # conformational restraint alone.
    assert monitor.mbar_key(window, "complex") == ("lambda_window", "78.5", "1.0", "-2.0_8.0")
    assert monitor.mbar_key(window, "ligand") == ("lambda_window", "78.5", "1.0", "-2.0")
    assert monitor.mbar_key({"state_label": "remd"}, "ligand") is None  # a plan entry missing fields


def _ligand_window(folder, label, con, needs_md=True):
    return _window(folder, label, needs_md, conformational_restraint=con, orientational_restraints=8.0,
                   charge=1.0, extdiel=78.5)


# A ligand leg after its MBAR: four states, keyed as the workflow's overlap event writes them, solved
# banded in two blocks that share state 2; the cells outside the blocks were never evaluated.
OVERLAP_PLAN = ("plan", dict(leg="ligand", md_only=False, windows=[
    _ligand_window("/e", "remd", 0.0, needs_md=False),
    *(_ligand_window(f"/l{p}", "lambda_window", float(p)) for p in (-4, -3, -2)),
]))
STATES = [["remd", "78.5", "1.0", "0.0"], ["lambda_window", "78.5", "1.0", "-4.0"],
          ["lambda_window", "78.5", "1.0", "-3.0"], ["lambda_window", "78.5", "1.0", "-2.0"]]
BANDED = dict(leg="ligand", states=STATES, blocks=[[0, 1, 2], [2, 3]], matrix=[
    [0.6, 0.3, 0.1, None], [0.3, 0.5, 0.2, None], [0.1, 0.2, 0.6, 0.4], [None, None, 0.4, 0.6]], pairs=[
    {"a": STATES[0], "b": STATES[1], "o_pair": 0.25, "status": "ok"},
    {"a": STATES[1], "b": STATES[2], "o_pair": 0.012, "status": "ok"},  # below min_degree_overlap
    {"a": STATES[2], "b": STATES[3], "o_pair": None, "status": "unscored"},
])


def test_no_overlap_until_the_legs_mbar_has_run(tmp_path):
    _write_attempt(tmp_path, "ligA", RUNNING)
    (leg,) = _batch(tmp_path).run("ligA", now=T0 + 60)["legs"]
    assert leg["overlap"] is None


def test_banded_overlap_matched_to_windows_and_flagged(tmp_path):
    events = _start("ligA", restraint_coordinate="force", min_degree_overlap=0.04) + [
        OVERLAP_PLAN, ("overlap", BANDED)]
    _write_attempt(tmp_path, "ligA", events)
    (leg,) = _batch(tmp_path).run("ligA", now=T0 + 60)["legs"]
    view = leg["overlap"]
    assert [s["dir"] for s in view["states"]] == ["/e", "/l-4", "/l-3", "/l-2"]
    assert [s["label"] for s in view["states"]][:2] == ["Endstate", "Restraint ladder · conf 2^-4"]
    assert view["blocks"] == [[0, 1, 2], [2, 3]]
    assert view["matrix"][0][3] is None  # outside both blocks
    assert [p["flag"] for p in view["pairs"]] == [None, "weak", "unscored"]
    assert (view["pairs"][1]["a_index"], view["pairs"][1]["b_index"]) == (1, 2)
    assert (view["threshold"], view["smallest"], view["flagged"]) == (0.04, 0.012, 2)
    json.dumps(view, allow_nan=False)  # the page gets strict JSON


def test_dense_overlap_keeps_the_latest_round(tmp_path):
    dense = [[0.7, 0.3], [0.3, 0.7]]
    other = ["electrostatics", "78.5", "0.5", "-2.0"]  # a key no plan window has
    older = dict(leg="ligand", states=STATES[:2], blocks=None, matrix=dense, pairs=[])
    newer = dict(leg="ligand", states=[STATES[0], other], blocks=None, matrix=dense,
                 pairs=[{"a": STATES[0], "b": other, "o_pair": 0.3, "status": "ok"}])
    events = _start("ligA", restraint_coordinate="force", min_degree_overlap=0.04) + [
        OVERLAP_PLAN, ("overlap", older), ("overlap", newer)]
    _write_attempt(tmp_path, "ligA", events)
    batch = _batch(tmp_path)
    (leg,) = batch.run("ligA", now=T0 + 60)["legs"]
    view = leg["overlap"]
    # A later adaptive-lambda round replaces the earlier one; a dense solve has no blocks.
    assert view["blocks"] is None and view["matrix"] == dense
    assert view["states"][1] == {"dir": None, "label": "(electrostatics, 78.5, 0.5, -2.0)", "group": "electrostatics"}
    assert view["pairs"][0]["flag"] is None and view["flagged"] == 0
    # The batch overview, refreshed for every run, does not carry the matrices.
    assert "o_pair" not in json.dumps(batch.overview(now=T0 + 60))
