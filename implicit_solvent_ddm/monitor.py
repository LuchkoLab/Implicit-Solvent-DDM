"""Web monitor for ISDDM Toil runs.

Start it on the cluster login node and forward its port from a laptop; every run prints the exact
command at the top of its Slurm output as ``[MONITOR]``::

    python -m implicit_solvent_ddm.monitor <batch_dir> [--port N] [--stall-minutes 30]

Each attempt ``<complex>_job_NNN`` is read from two sources: the status events ``status.py`` writes
(``<complex>_job_NNN.status.<host>.jsonl``) and the Toil leader log (``<complex>_job_NNN.txt``).
Runs made before the status events existed get an approximate view from the log alone.
Standard library only.
"""

import glob
import json
import os
import re
import time
from collections import Counter

# Run logs are looked for in the batch directory and one level of subfolders.
_LOG_GLOBS = ("*_job_[0-9][0-9][0-9].txt", "*/*_job_[0-9][0-9][0-9].txt")
_ATTEMPT_RE = re.compile(r"^(?P<complex>.+)_job_(?P<number>\d{3})\.txt$")

STAGES = ("Setup", "Endstate", "Restraints", "Window setup", "MD", "Re-scoring", "Free energy")
LEG_NAMES = {
    "complex": "Complex",
    "receptor": "Apo receptor",
    "ligand": "Ligand",
    "flat_bottom": "Flat-bottom",
}
# Most urgent first: the overview lists runs in this order.
STATE_ORDER = ("failed", "killed", "stalled", "retrying", "running", "succeeded")
# Cell states that count towards a leg's re-scoring total.
_COUNTED = ("done", "cached", "running", "failed", "queued")
# Longest failure text kept per card.
MAX_DETAIL_CHARS = 6000

# Toil leader log patterns.
_LOG_TIME_RE = re.compile(r"^\[(\d{4}-\d\d-\d\d)[T ](\d\d:\d\d:\d\d)")
_PHASE_RE = re.compile(r"✓ Phase (\d) Complete")
_COMPLETE_TEXT = "DDM Workflow Complete"
# The record scripts/timing_report.py parses.
_TIMING_RE = re.compile(r"\[TIMING\]\s+phase=(?P<phase>\w+)\s+wall_s=(?P<wall>[\d.]+)")
# How Toil prints a job: 'Simulation' kind-Simulation/instance-abc123 v3
# (Toil may print a unit name between the quoted name and the id.)
_JOB_RE = re.compile(r"'(?P<name>[^']*)'[^']*?(?P<id>kind-[^\s']+) v(?P<version>\d+)")
# A bare job id, as some Toil versions print in 'Log from job "..."'.
_JOB_ID_RE = re.compile(r"kind-(?P<name>[^/\s'\"]+)/[^\s'\"]+")
# First line of the RuntimeError Calculation.run raises when AMBER exits non-zero. The run type is
# free text ("Running restraint window. Conformational restraint: -5.5", "remd"), so it runs up to
# the last " in " before the output folder, which ends the line.
_AMBER_RE = re.compile(r"AMBER exited (?P<rc>-?\d+) running (?P<runtype>.*) in (?P<dir>\S+)\s*$")
_FINISHED_FAILED_RE = re.compile(r"Finished toil run with (\d+) failed")
_EXIT_VALUE_RE = re.compile(r"Job failed with exit value (-?\d+)")
_EXCEPTION_RE = re.compile(r"^[\w.]*(Error|Exception|Exit|Interrupt)\b")
# AMBER messages that name why a run stopped; searched before anything else, in this order. A
# blow-up comes before "Maximum number of minimization cycles reached", which on its own is a normal
# end of minimization: in the failed runs surveyed (December 2026) a SHAKE failure always followed it.
_AMBER_CAUSES = tuple(
    re.compile(p)
    for p in (
        r"vlimit exceeded",
        r"\(SHAKE\) cannot be accomplished|(?i:shake.{0,30}(failed|cannot|error))",
        r"No input coordinates?\b",
        r"Maximum number of minimization cycles reached",
    )
)
_GENERIC_CAUSES = tuple(
    re.compile(p)
    for p in (r"\bERROR\b", r"(?i)\b(error|unable|cannot|could not|failed)\b", r"\bNaN\b")
)
# Toil's own last line in every failed job's log; it never says why the job failed.
_TOIL_EXIT_LINE = "Exiting the worker because of a failed job"
# The cause when AMBER failed and its stderr, stdout and mdout tails hold no message.
NO_AMBER_MESSAGE = "AMBER exited with an error, but no message was captured (stderr, stdout and mdout tail empty)"


def root_cause(text):
    """The line of a failed job's output that says why it failed.

    Parameters
    ----------
    text : str
        AMBER error text (command, stderr, stdout, mdout tails) or a Python traceback.

    Returns
    -------
    str
        The first known AMBER message, else the last exception line, else the first error-like
        line, else :data:`NO_AMBER_MESSAGE` for AMBER error text with nothing in it, else the last
        non-empty line. Toil's "Exiting the worker" line is never the answer.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip() and _TOIL_EXIT_LINE not in line]
    for pattern in _AMBER_CAUSES:
        for line in lines:
            if pattern.search(line):
                return line[:300]
    for line in reversed(lines):
        if _EXCEPTION_RE.match(line):
            return line[:300]
    for pattern in _GENERIC_CAUSES:
        for line in lines:
            if pattern.search(line):
                return line[:300]
    if _command_line(text) is not None:
        return NO_AMBER_MESSAGE  # the AMBER error layout, with every field empty
    return lines[-1][:300] if lines else ""


# Known failure messages: what each usually means and what to check. The wording is a starting
# point: correct it as you learn more. Counts in the comments are failure cards from a survey of
# fragment-opt-abfe-benchmark/isdmm_runs (1,462 leader logs, December 2026).
def _compile_advice(entries):
    return tuple((re.compile(pattern), likely, check) for pattern, likely, check in entries)


_ADVICE = _compile_advice((
    (  # 2 cards, 2 runs
        r"toilwf-\w+/deferred/|_runOrphanedDeferredFunctions",
        "A race inside Toil, not a problem with your inputs: two Toil workers on the same node "
        "cleaned up the same leftover bookkeeping file (in /tmp/toilwf-.../deferred) at once, and "
        "the slower one found it gone.",
        "Nothing to fix in the inputs: restart the run with --restart. If it keeps happening on one "
        "node, report it to the Toil developers with the Toil version.",
    ),
    (  # 91 cards, all from one run whose output folders were moved aside while it ran
        # (mcl1_final_10ns_rep1/dead_l17F1_85079). Before the generic missing-file entry below.
        r"No such file or directory: '[^']*simulations\.log'",
        "The job could not create simulations.log in its window's output folder because the folder "
        "was not there: the run's output folders were moved or deleted while it was still running, "
        "or the output path in the config is wrong.",
        "Check that the window folder named in the error exists and that nothing moves or deletes "
        "the run's output folders until the run ends; then restart the run.",
    ),
    (  # 62 cards, 26 runs
        r"NoSuchFileException",
        "A file the job needed is gone from the Toil job store. Usually the job store was deleted or "
        "cleaned while the run (or a restart of it) still used it, or two runs shared one job store path.",
        "Give each run its own job store and delete it only after the run ends; if it was cleaned, "
        "start the run fresh (without --restart).",
    ),
    (  # 12 cards
        r"exists\. Cannot Overwrite",
        "The job asked Toil to download a file to a local path that already held one, and Toil will not "
        "overwrite. Here that means one job requested the same input twice (for example the same "
        "trajectory): a workflow code problem, not a simulation one.",
        "In the leader log, look at this job's READING inputraj and incrd lines for a file listed twice.",
    ),
    (  # 5 cards
        r"incrd is an empty list|KeyError: 'incrd'",
        "The job had no starting coordinates because the job before it (usually a minimization) wrote "
        "no restart file, so the real failure is in that earlier job.",
        "Find the earlier failure for the same window on this page and fix that one first.",
    ),
    (  # 58 Slurm .err files, always at start-up
        r"sqlite3\.OperationalError|history\.sqlite",
        "Toil could not write its history database (~/.toil/history.sqlite in your home folder). "
        "SQLite often fails like this on network file systems, especially when many runs start at once.",
        "Add export TOIL_HISTORY=False to the job script: Toil does not need the history to run.",
    ),
    (
        r"vlimit exceeded",
        "Atoms moved faster than vlimit allows: the simulation became unstable (blew up). Usual "
        "causes: bad contacts in the starting structure, a time step too long, or a restraint too stiff.",
        "Find the step where the energies jump in the mdout tail; re-minimize the start, try a "
        "shorter time step (dt), or soften this window's restraint.",
    ),
    (  # 35 cards, each after "Maximum number of minimization cycles reached"
        r"\(SHAKE\) cannot be accomplished|(?i:shake.{0,30}(failed|cannot|error))",
        "SHAKE could not keep the bonds to hydrogen at their lengths, which happens when the "
        "simulation blows up (same causes as a vlimit error). Seen right after a minimization "
        "ended, the MD that followed it blew up.",
        "Find the step where the energies jump in the mdout tail; re-minimize the start, try a "
        "shorter time step (dt), or soften this window's restraint.",
    ),
    (
        r"\bNaN\b",
        "An energy or coordinate became NaN: the simulation blew up.",
        "Find the first step with a bad energy in the mdout tail; re-minimize, shorten dt, or "
        "check this window's restraint.",
    ),
    (
        r"cudaMalloc|cudaErrorMemoryAllocation|(?i:cuda.*out of memory)",
        "The GPU ran out of memory: too many jobs shared one GPU, or the system is large.",
        "Run nvidia-smi on the host named on this card; give each GPU fewer jobs.",
    ),
    (
        r"(?i:illegal memory access|unspecified launch failure|cudaErrorIllegalAddress)",
        "The GPU run crashed. In pmemd.cuda this usually follows coordinates going bad (a blow-up), "
        "less often a faulty GPU.",
        "Check the mdout energies before the crash; if they look normal, rerun on another GPU or node.",
    ),
    (
        r"(?i:no CUDA-capable device|cudaGetDeviceCount)",
        "The job could not see a GPU: it ran on a node without one, or CUDA_VISIBLE_DEVICES named none.",
        "Check the GPU ids given to the workflow, and nvidia-smi on the host named on this card.",
    ),
    (
        r"MemoryError|Cannot allocate memory|(?i:out of memory)",
        "The node ran out of memory.",
        "Run sacct -j <Slurm job id> --format=JobID,State,MaxRSS to see peak memory; ask Slurm "
        "for more memory or run fewer jobs at once.",
    ),
    (
        r"No space left on device|Disk quota exceeded",
        "The disk (or your quota) filled up while writing output or the Toil job store.",
        "Run df -h and quota on the output folder, the job store and the node's scratch.",
    ),
    (
        r"No input coordinates?\b|(?i:unit\s+\d+\s+error on open|no such file|could not open|unable to open|cannot open)",
        "An input file was missing or unreadable. Usually the step that should have written it "
        "failed or was cleaned up, or a path is wrong.",
        "Check that the files in the command line exist and are not empty; look for an earlier "
        "failure that should have produced them.",
    ),
    (  # 4 cards
        r"pymbar|ParameterError|LinAlgError|has unevaluated cells|Index contains duplicates",
        "MBAR could not use the re-scored energies: a re-scoring cell is missing or counted twice, "
        "the sample counts do not match the energy matrix, or neighbouring windows overlap too little.",
        "Open this leg's re-scoring matrix and look for failed, missing or duplicate cells; if all "
        "are there, check the overlap between neighbouring windows.",
    ),
    (
        r"Worker exited with value (-9|137|9)\b",
        "The worker was killed from outside (SIGKILL), so it could not write a log: usually the node "
        "ran out of memory, or Slurm stopped the job at its time limit.",
        "Run sacct -j <Slurm job id> --format=JobID,State,Elapsed,MaxRSS,ExitCode.",
    ),
    (
        r"Worker exited with value",
        "The worker died without leaving a log, so its error message was lost. Out of memory, a "
        "node problem or an outside kill are the usual reasons.",
        "Check sacct for the Slurm job and the node; rerun the ligand to see if it repeats.",
    ),
    (
        r"JobStoreExistsException|already exists\. Use --restart",
        "A Toil job store from an earlier attempt still exists, so Toil would not start fresh.",
        "Resume with --restart, or remove it with toil clean <job store> to start over.",
    ),
    (
        r"NoSuchJobStoreException",
        "Toil was asked to restart, but the job store is gone (Toil deletes it after a successful run).",
        "Start the run again without --restart.",
    ),
    (  # 13 cards: IndexError, KeyError, AttributeError, NameError, TypeError, ModuleNotFoundError
        r"(?m)^\s*(AttributeError|NameError|TypeError|ModuleNotFoundError|ImportError|IndexError"
        r"|KeyError|ValueError|SyntaxError|UnboundLocalError)\b",
        "A Python error in the workflow code, not in the simulation: a bug, or a config or input the "
        "code did not expect (for example a config written for another version of the code).",
        "Read the traceback (its last lines name the file and line), and check the config matches "
        "this version of the code.",
    ),
))

# Messages that are usually not the real error. Used only when nothing in _ADVICE matches the cause
# line or anywhere in the failure's text, so a SHAKE failure further down still wins.
_WEAK_ADVICE = _compile_advice((
    (
        r"Maximum number of minimization cycles reached",
        "The minimizer used all its cycles (maxcyc). On its own that is a normal end, so whatever "
        "stopped the job came after it and was not captured. In the December 2026 survey this line "
        "was always followed by a SHAKE failure: the MD after the minimization blew up.",
        "Look in the mdout for what came after the minimization; check this window's starting "
        "structure and restraint weight.",
    ),
    (
        r"MPI_ABORT|(?i:mpirun noticed)",
        "One MPI process (for REMD, one replica) stopped and took the others down. The message that "
        "matters is usually that process's own, earlier in the output.",
        "Look through stdout and the mdout tails for the first error; for REMD, check the groupfile "
        "has one line per replica and every replica's input exists.",
    ),
    (  # 89 + 18 cards with nothing captured (runs from before the mdout tails were kept)
        r"AMBER exited",
        "AMBER stopped with an error but left no message in stderr or stdout: sander and pmemd write "
        "most errors to the mdout file. Runs started with this branch keep the last lines of each "
        "mdout on this card; older runs kept nothing.",
        "Read the mdout tail on this card. For an older run, rerun the command shown here by hand in "
        "a scratch folder to see the message.",
    ),
))


def advice(cause, detail=""):
    """What a failure usually means and what to check, or None if it is not a known failure.

    Parameters
    ----------
    cause : str
        The failure's cause line (from :func:`root_cause`, or a worker-exit summary).
    detail : str, optional
        The failure's full text.

    Returns
    -------
    dict or None
        ``{"likely": ..., "check": ...}`` from the first :data:`_ADVICE` entry that matches the cause
        line, else the first that matches the text; only then :data:`_WEAK_ADVICE`, the same way.
    """
    for table in (_ADVICE, _WEAK_ADVICE):
        for text in (cause or "", detail or ""):
            for pattern, likely, check in table:
                if pattern.search(text):
                    return {"likely": likely, "check": check}
    return None


def _command_line(text):
    """The ``command:`` line of an AMBER error text, or None."""
    for line in text.splitlines():
        if line.strip().startswith("command:"):
            return line.strip()[len("command:"):].strip()
    return None


def _job_parts(text):
    """``(name, job id)`` from ``'Name' kind-Name/instance-x v3`` or a bare ``kind-Name/instance-x``.

    The id is None when the text names no job.
    """
    match = _JOB_RE.search(text)
    if match:
        return match["name"], match["id"]
    match = _JOB_ID_RE.search(text)
    if match:
        return match["name"], match[0]
    return text, None


def _log_time(text):
    """Epoch time of a Toil log line's ``[2025-11-20T23:17:15-0800]`` prefix, or None."""
    if not text.startswith("["):
        return None
    match = _LOG_TIME_RE.match(text)
    if not match:
        return None
    try:
        return time.mktime(time.strptime(f"{match[1]} {match[2]}", "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return None


# Window kinds in the order a leg takes the ligand out, starting at the endstate: the reverse of
# matrix_order's complex_order, and the order of its ligand_order and receptor_order.
_CYCLE_RANK = {
    "endstate": 0, "lambda_window": 1, "electrostatics": 2, "gb_dielectric": 3, "screening": 4,
    "interactions": 5, "lj": 6, "no_interactions": 7, "no_gb": 8, "no_flat_bottom": 9,
}
_SHORT = {"conformational": "conf", "orientational": "orient"}


def state_kind(state_label, endstate_label=None):
    """Kind of a window's ``state_label``: ``lj_0.5`` -> ``lj``, any endstate's label -> ``endstate``.

    Unknown labels are returned as they are, so new window types show up without a code change.
    """
    if state_label == endstate_label or state_label in ("endstate", "remd", "user_provided_endstate"):
        return "endstate"
    if state_label.startswith(("lj_", "screening_")):
        return state_label.split("_", 1)[0]
    return state_label


# Readable row names, one per window kind: the monitor's original names, except electrostatics,
# which keeps its MBAR name (its circles' λ says how far the charges are on). The raw MBAR shorthand
# (state_label and its key) stays in each circle's tooltip, to match a window to the energy matrix.
_KIND_NAME = {
    "endstate": "Endstate", "lambda_window": "Restraint ladder", "electrostatics": "electrostatics",
    "gb_dielectric": "GB dielectric", "screening": "GB screening", "interactions": "Interactions back on",
    "lj": "LJ scaling", "no_interactions": "No interactions", "no_gb": "GB off",
    "no_flat_bottom": "Flat-bottom off",
}


def group_name(state_label, endstate_label=None):
    """Readable name of the row a window sits in: ``lambda_window`` -> "Restraint ladder", every
    ``lj_*`` -> "LJ scaling", any endstate -> "Endstate". Unknown labels are returned as they are,
    so new window types show up without a code change."""
    return _KIND_NAME.get(state_kind(state_label, endstate_label), state_label)


def _number(window, key):
    """A numeric setting from the window's plan entry, or None when the plan does not carry it."""
    try:
        return float(window[key])
    except (KeyError, TypeError, ValueError):
        return None


def _scale(state_label):
    """The scale in an ``lj_0.5`` or ``screening_0.5`` label."""
    try:
        return float(state_label.split("_", 1)[1])
    except (IndexError, ValueError):
        return None


def _restraints(window, leg):
    """The window's (conformational, orientational) restraint values. Orientational only in the
    complex: the ligand and receptor MBAR keys carry the conformational value alone."""
    orient = _number(window, "orientational_restraints") if leg == "complex" else None
    return _number(window, "conformational_restraint"), orient


def restraint_text(value, which, mode, short=False):
    """One restraint value in its notation.

    ``mode`` is the run's ``restraint_coordinate``: "force" -> a 2^p spring constant; "rmsd" -> the
    conformational value is an RMSD tolerance r3 in Angstrom (orientational stays 2^p). A run from
    before the monitor recorded it (None) gets the raw value, as the MBAR key writes it.
    """
    if mode == "rmsd" and which == "conformational":
        return f"r3 {value:g} Å" if short else f"conformational RMSD tolerance r3 = {value:g} Å"
    if mode in ("force", "rmsd"):
        return f"{_SHORT[which]} 2^{value:g}" if short else f"{which} k = 2^{value:g}"
    return f"{value}" if short else f"{which} {value}"


def window_label(window, endstate_label=None, leg=None, mode=None):
    """Short name of one window: its row's name and its value, e.g. ``electrostatics · λ=0.5``,
    ``LJ scaling · 0.5`` or ``Restraint ladder · conf 2^-8 · orient 2^-4``
    (``Restraint ladder · -8.0_-4.0`` when the mode is unknown)."""
    label = str(window.get("state_label", "?"))
    kind = state_kind(label, endstate_label)
    name = group_name(label, endstate_label)
    value = None
    if kind == "lambda_window":
        pairs = [(v, w) for v, w in zip(_restraints(window, leg), _SHORT) if v is not None]
        if pairs and mode in ("force", "rmsd"):
            return " · ".join([name] + [restraint_text(v, w, mode, short=True) for v, w in pairs])
        value = "_".join(str(v) for v, _ in pairs) or None
    elif kind == "electrostatics" and _number(window, "charge") is not None:
        value = f"λ={_number(window, 'charge'):g}"
    elif kind == "gb_dielectric" and _number(window, "extdiel") is not None:
        value = f"ε={_number(window, 'extdiel'):g}"
    elif kind in ("lj", "screening") and _scale(label) is not None:
        value = f"{_scale(label):g}"
    return name if value is None else f"{name} · {value}"


def window_values(window, leg=None, mode=None):
    """The window's settings, one per line of its tooltip, ending with its MBAR key: the
    (state_label, extdiel, charge, restraints) shorthand the energy matrix indexes it by."""
    charge, extdiel = _number(window, "charge"), _number(window, "extdiel")
    restraints = [(v, w) for v, w in zip(_restraints(window, leg), _SHORT) if v is not None]
    values = []
    if charge is not None:
        values.append(f"charge λ = {charge:g}")
    if extdiel is not None:
        values.append(f"external dielectric ε = {extdiel:g}")
    values += [restraint_text(v, w, mode) for v, w in restraints]
    if window.get("igb_value") is not None:
        values.append(f"igb = {window['igb_value']}")
    key = [window.get("state_label"), window.get("extdiel"), window.get("charge"),
           "_".join(str(v) for v, _ in restraints)]
    values.append("MBAR key: (" + ", ".join(str(k) for k in key if k not in (None, "")) + ")")
    return values


def window_ticks(window, kind, leg=None):
    """The value(s) under a window's circle, one per axis of its row (see :func:`row_axes`)."""
    if kind == "lambda_window":
        return [f"{v:g}" for v in _restraints(window, leg) if v is not None]
    if kind in ("lj", "screening"):
        value = _scale(str(window.get("state_label", "")))
    else:
        value = _number(window, {"electrostatics": "charge", "gb_dielectric": "extdiel"}.get(kind, ""))
    return [] if value is None else [f"{value:g}"]


def row_axes(kind, leg=None, mode=None):
    """Names of a row's tick axes: what the numbers under its circles are."""
    if kind == "lambda_window":
        con = {"force": "conf. p (k = 2^p)", "rmsd": "RMSD r3 (Å)"}.get(mode, "conformational")
        orient = "orient. p (k = 2^p)" if mode in ("force", "rmsd") else "orientational"
        return [con, orient] if leg == "complex" else [con]
    return {"electrostatics": ["charge λ"], "gb_dielectric": ["dielectric ε"], "lj": ["LJ scale"],
            "screening": ["screening scale"]}.get(kind, [])


def cycle_key(window, endstate_label=None, mode=None):
    """Sort key putting a leg's windows in cycle order from the endstate (``_CYCLE_RANK``). Within a
    kind, also from the endstate's side: weakest restraint first (smallest 2^p, or largest r3), then
    charge, dielectric and scales from full to none. Unknown kinds go last, in plan order."""
    label = str(window.get("state_label", "?"))
    kind = state_kind(label, endstate_label)
    if kind == "lambda_window":
        con = _number(window, "conformational_restraint")
        value = con if con is None or mode != "rmsd" else -con
    elif kind in ("lj", "screening"):
        value = _scale(label)
        value = None if value is None else -value
    else:
        value = _number(window, {"electrostatics": "charge", "gb_dielectric": "extdiel"}.get(kind, ""))
        value = None if value is None else -value
    return (_CYCLE_RANK.get(kind, len(_CYCLE_RANK)), value is None, value or 0.0)


def mbar_key(window, leg):
    """The window's state key as the energy matrix spells it (``block_mbar.state_key``), e.g.
    ``("lambda_window", "78.5", "1.0", "-2.0_8.0")``: numbers as ``str(float(v))``, and the
    orientational value only in the complex leg, as the apo legs' keys carry the conformational
    alone. None when the plan entry lacks a field the key needs."""

    def fmt(value):
        try:
            return str(float(value))
        except (TypeError, ValueError):
            return str(value)

    try:
        con = fmt(window["conformational_restraint"])
        orient = window.get("orientational_restraints") if leg == "complex" else None
        restraints = con if orient is None else f"{con}_{fmt(orient)}"
        return (str(window["state_label"]), fmt(window["extdiel"]), fmt(window["charge"]), restraints)
    except KeyError:
        return None


def overlap_view(event, windows, leg, threshold, endstate_label=None, mode=None):
    """One leg's overlap, from its latest ``overlap`` event, matched to the leg's windows: the MBAR
    overlap matrix for the heat map, and the two-state overlap of each neighbouring pair.

    Parameters
    ----------
    event : dict or None
        The leg's latest ``overlap`` event.
    windows : dict
        The leg's plan windows, by folder.
    leg : str
        Leg name, for :func:`mbar_key` and the labels.
    threshold : float or None
        The run's ``min_degree_overlap``; a scored pair below it is ``weak``.
    endstate_label, mode : str, optional
        As for :func:`window_label`.

    Returns
    -------
    dict or None
        None before the event; otherwise

        - ``states``: the matrix axis in MBAR order, each with ``dir`` (window folder, None when no
          window has that key), ``label`` and ``group``;
        - ``blocks``: each block's state indices for a banded solve, None for a dense one;
        - ``matrix``: N rows of N overlaps, None where a banded solve never evaluated the cell;
        - ``pairs``: neighbouring pairs in cycle order, each with ``a``/``b`` (folder or None),
          ``a_label``/``b_label``, ``a_index``/``b_index`` (place on the matrix axis, or None),
          ``o_pair``, ``status`` and ``flag`` (``weak``, ``unscored``, ``solve_failed`` or None);
        - ``threshold``, ``smallest`` (lowest scored two-state overlap) and ``flagged`` (count).

        A part the workflow could not compute comes as an empty list.
    """
    if not event:
        return None
    by_key = {}
    for folder, window in windows.items():
        key = mbar_key(window, leg)
        if key is not None:
            by_key.setdefault(key, folder)

    def describe(key):
        """(folder, label, group) of the window with this key; the raw key when none has it."""
        folder = by_key.get(key)
        if folder:
            window = windows[folder]
            group = group_name(str(window.get("state_label", "?")), endstate_label)
            return folder, window_label(window, endstate_label, leg, mode), group
        group = group_name(key[0], endstate_label) if key else "?"
        return None, "(" + ", ".join(key) + ")", group

    keys = [tuple(str(k) for k in state) for state in event.get("states") or []]
    index = {key: i for i, key in enumerate(keys)}
    states = []
    for key in keys:
        folder, text, group = describe(key)
        states.append({"dir": folder, "label": text, "group": group})

    pairs = []
    for pair in event.get("pairs") or []:
        view = {"o_pair": pair.get("o_pair"), "status": pair.get("status")}
        for side in ("a", "b"):
            key = tuple(str(k) for k in pair.get(side) or ())
            view[side], view[side + "_label"], _ = describe(key)
            view[side + "_index"] = index.get(key)
        if view["status"] != "ok":
            view["flag"] = view["status"] or "unscored"
        elif threshold is not None and view["o_pair"] is not None and view["o_pair"] < threshold:
            view["flag"] = "weak"
        else:
            view["flag"] = None
        pairs.append(view)
    scored = [p["o_pair"] for p in pairs if p["status"] == "ok" and p["o_pair"] is not None]
    return {
        "states": states,
        "blocks": event.get("blocks"),
        "matrix": event.get("matrix") or [],
        "pairs": pairs,
        "threshold": threshold,
        "smallest": min(scored) if scored else None,
        "flagged": sum(p["flag"] is not None for p in pairs),
    }


class _Tail:
    """Reads only what was appended to a file since the last call."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.line_count = 0
        self._partial = b""

    def new_lines(self):
        """Complete lines appended since the last call.

        Returns
        -------
        list of (int, str)
            Line number (from 1) and text without the newline. A last line still being written is
            held back until it is complete.
        """
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.offset)
                data = fh.read()
        except OSError:
            return []
        if not data:
            return []
        self.offset += len(data)
        pieces = (self._partial + data).split(b"\n")
        self._partial = pieces.pop()
        lines = []
        for piece in pieces:
            self.line_count += 1
            lines.append((self.line_count, piece.decode("utf-8", errors="replace").rstrip("\r")))
        return lines


class LogScan:
    """What a Toil leader log says about a run, built up as lines are appended."""

    def __init__(self):
        self.first_time = None
        self.last_time = None
        self.phases = set()  # N of every "✓ Phase N Complete" seen
        self.complete = False  # the final "🎉 DDM Workflow Complete"
        self.timing = Counter()  # [TIMING] records per phase
        self.result = None  # "succeeded" or "failed" once Toil reports the end of the run
        self.failed_count = None
        self.failed_at_end = []  # (name, job id) from "Failed jobs at end of the run:"
        self.own_failures = set()  # job ids that have a "Job failed with exit value" line
        self.failures = []  # one dict per failed job's log block
        self._header = None  # (line number, job) of the last 'Log from job "..."' line
        self._block = None  # the =========> ... <========= block being read
        self.worker_exits = []  # one record per "Job failed with exit value" line
        self.leader_errors = []  # tracebacks in the leader log outside any job's block
        self._open_exits = {}  # job id -> its last exit record, until the job's log block arrives
        self._pending_exit = None  # exit record waiting for its "Exit reason:" line
        self._leader_tb = None  # the leader traceback being read

    def feed(self, number, text):
        """Read one log line.

        Parameters
        ----------
        number : int
            Line number, from 1.
        text : str
            The line without its newline.
        """
        stamp = _log_time(text)
        if stamp is not None:
            if self.first_time is None:
                self.first_time = stamp
            self.last_time = stamp
        stripped = text.strip()
        if self._leader_tb is not None:
            # A leader traceback runs until the next timestamped log record.
            if stamp is None:
                self._leader_tb["lines"].append(text)
                return
            self._leader_tb = None
        if self._pending_exit is not None:
            record, self._pending_exit = self._pending_exit, None
            if stripped.startswith("Exit reason:"):
                record["reason"] = stripped[len("Exit reason:"):].strip()
                return
        if self._block is not None:
            if stripped == "<=========":
                self._close_block()
            else:
                self._block["lines"].append(text[1:] if text.startswith("\t") else text)
            return
        if stripped == "=========>":
            line, job = self._header or (number, "")
            self._block = {"line": line, "job": job, "lines": []}
            self._header = None
            return
        if 'Log from job "' in text:
            self._header = (number, text.split('Log from job "', 1)[1].rsplit('"', 1)[0])
            return
        match = _PHASE_RE.search(text)
        if match:
            self.phases.add(int(match.group(1)))
        if _COMPLETE_TEXT in text:
            self.complete = True
        match = _TIMING_RE.search(text)
        if match:
            self.timing[match["phase"]] += 1
        if "Job failed with exit value" in text:
            name, job_id = _job_parts(text.split("Job failed with exit value", 1)[1])
            if job_id:
                self.own_failures.add(job_id)
                value = _EXIT_VALUE_RE.search(text)
                record = {
                    "line": number,
                    "job": name,
                    "value": int(value[1]) if value else None,
                    "reason": None,
                    "time": self.last_time,
                    "has_block": False,
                }
                self.worker_exits.append(record)
                self._open_exits[job_id] = record
                self._pending_exit = record
        if "Traceback (most recent call last)" in text:
            record = {"line": number, "time": self.last_time, "lines": [text]}
            self.leader_errors.append(record)
            self._leader_tb = record
            return
        if "Failed jobs at end of the run:" in text:
            self.failed_at_end = [(m["name"], m["id"]) for m in _JOB_RE.finditer(text)]
        if "Finished toil run successfully" in text:
            self.result = "succeeded"
        match = _FINISHED_FAILED_RE.search(text)
        if match:
            self.result, self.failed_count = "failed", int(match.group(1))

    def _close_block(self):
        block, self._block = self._block, None
        lines = block["lines"]
        # Toil writes what the job printed (flushed when the worker exits) after its log, so the error
        # ends at the worker's exit line; past it, a job's DataFrame prints would push the traceback out
        # of the text kept below.
        end = next((i for i, line in enumerate(lines) if _TOIL_EXIT_LINE in line), len(lines) - 1)
        lines = lines[: end + 1]
        name, job_id = _job_parts(block["job"])
        failure = {
            "line": block["line"],
            "job": name,
            "time": self.last_time,
        }
        for i, line in enumerate(lines):
            amber = _AMBER_RE.search(line)
            if amber:
                failure.update(
                    kind=amber["runtype"] or "?",
                    window=amber["dir"],
                    returncode=int(amber["rc"]),
                    detail="\n".join(lines[i + 1:]),
                )
                break
        else:
            starts = [i for i, line in enumerate(lines) if "Traceback (most recent call last)" in line]
            if not starts:
                return  # a job's log with no error in it
            failure.update(
                kind=failure["job"], window=None, returncode=None, detail="\n".join(lines[starts[-1]:])
            )
        failure["cause"] = root_cause(failure["detail"])
        failure["command"] = _command_line(failure["detail"])
        failure["detail"] = failure["detail"][-MAX_DETAIL_CHARS:]
        self.failures.append(failure)
        if job_id in self._open_exits:
            # The exit that preceded this block has its error here, so it needs no card of its own.
            self._open_exits.pop(job_id)["has_block"] = True


# Toil's message bus: one "<topic>\t<field>\t..." line per message, written by the leader to
# options.write_messages (main() puts it at <complex>_job_NNN.bus). Fields as in toil/bus.py.
_BUS_FIELDS = {
    "JobIssuedMessage": ("job_type", "job_id", "toil_batch_id"),
    "JobCompletedMessage": ("job_type", "job_id", "exit_code"),
    "JobFailedMessage": ("job_type", "job_id"),
    "JobMissingMessage": ("job_id",),
    "ExternalBatchIdMessage": ("toil_batch_id", "external_batch_id", "batch_system"),
    "QueueSizeMessage": ("queue_size",),
}
_BUS_INTS = ("toil_batch_id", "exit_code", "queue_size")
# Job states on the Toil tab, most urgent first.
BUS_STATES = ("given_up", "missing", "retry_pending", "issued", "done")


class BusScan:
    """Toil's own record of every job, from its message bus, built up as lines are appended.

    The bus says when a job is issued to the batch system (once per try), when each try ends and
    with what exit code, and when Toil gives up on it. It covers every Toil job, not only AMBER
    runs, but carries no times and knows nothing about windows.
    """

    def __init__(self):
        self.jobs = {}  # job id -> record
        self.queue_size = None  # jobs issued and not yet finished, as of the last issue
        self.messages = 0
        self.last_seen = None  # when the monitor last read a new message (the bus has no times)
        self._job_by_batch_id = {}

    def feed(self, text):
        """Read one bus line; unknown topics and malformed lines are skipped."""
        topic, _, rest = text.partition("\t")
        kind = topic.rsplit(".", 1)[-1]
        fields = _BUS_FIELDS.get(kind)
        parts = rest.split("\t")
        if fields is None or len(parts) != len(fields):
            return
        message = {}
        for name, raw in zip(fields, parts):
            # Toil writes strings with unicode_escape, so tabs inside them never split a line.
            value = raw.encode("latin-1", "replace").decode("unicode_escape", "replace")
            if name in _BUS_INTS:
                try:
                    value = int(value)
                except ValueError:
                    return
            message[name] = value
        self.messages += 1
        if kind == "QueueSizeMessage":
            self.queue_size = message["queue_size"]
            return
        if kind == "ExternalBatchIdMessage":
            job = self.jobs.get(self._job_by_batch_id.get(message["toil_batch_id"]))
            if job is not None:
                job["external_id"] = message["external_batch_id"]
            return
        job = self.jobs.setdefault(
            message["job_id"],
            {
                "id": message["job_id"],
                "type": "?",
                "tries": 0,
                "ends": 0,
                "failed_tries": 0,
                "exit_code": None,
                "given_up": False,
                "missing": False,
                "external_id": None,
            },
        )
        if "job_type" in message:
            job["type"] = message["job_type"]
        if kind == "JobIssuedMessage":
            job["tries"] += 1
            job["missing"] = False
            self._job_by_batch_id[message["toil_batch_id"]] = message["job_id"]
        elif kind == "JobCompletedMessage":
            job["ends"] += 1
            job["exit_code"] = message["exit_code"]
            if message["exit_code"] != 0:
                job["failed_tries"] += 1
        elif kind == "JobFailedMessage":
            job["given_up"] = True
        elif kind == "JobMissingMessage":
            job["missing"] = True


def bus_job_state(job):
    """One of ``BUS_STATES`` for a job record of :class:`BusScan`."""
    if job["given_up"]:
        return "given_up"
    if job["missing"]:
        return "missing"
    if job["tries"] > job["ends"]:
        return "issued"
    if job["exit_code"] not in (None, 0):
        return "retry_pending"
    return "done"


def bus_view(bus, detail=False, max_jobs=500):
    """The Toil tab's view of one attempt's message bus, JSON-ready.

    Parameters
    ----------
    bus : BusScan
        The attempt's bus.
    detail : bool
        Add the per-job-type table and the list of jobs that are not done.
    max_jobs : int
        Longest job list returned; done jobs only appear in the counts.

    Returns
    -------
    dict
        ``available`` (False for runs with no bus file), ``queue_size``, ``last_seen``, ``totals``
        (job counts per state, plus ``tries``, ``failed_tries`` and ``retried`` jobs), and with
        ``detail`` also ``types`` and ``jobs``.
    """
    totals, by_type = Counter(), {}
    for job in bus.jobs.values():
        state = bus_job_state(job)
        for counts in (totals, by_type.setdefault(job["type"], Counter())):
            counts["jobs"] += 1
            counts[state] += 1
            counts["tries"] += job["tries"]
            counts["failed_tries"] += job["failed_tries"]
            counts["retried"] += job["tries"] > 1
    view = {
        "available": bus.messages > 0,
        "queue_size": bus.queue_size,
        "last_seen": bus.last_seen,
        "totals": dict(totals),
    }
    if detail:
        view["types"] = [
            dict(counts, type=name)
            for name, counts in sorted(by_type.items(), key=lambda item: (-item[1]["jobs"], item[0]))
        ]
        open_jobs = [job for job in bus.jobs.values() if bus_job_state(job) != "done" or job["failed_tries"]]
        open_jobs.sort(key=lambda job: (BUS_STATES.index(bus_job_state(job)), job["type"], job["id"]))
        view["jobs"] = [dict(job, state=bus_job_state(job)) for job in open_jobs[:max_jobs]]
        view["jobs_not_shown"] = max(0, len(open_jobs) - max_jobs)
    return view


_STATE_RANK = {"running": 3, "failed": 2, "done": 1}


def _merge_state(old, new):
    """Combined state of several jobs on one folder: running beats failed beats done."""
    if old is None or _STATE_RANK.get(new, 0) > _STATE_RANK.get(old, 0):
        return new
    return old


class EventState:
    """An attempt's state, rebuilt from its status events in time order.

    Parameters
    ----------
    events : list of dict
        The attempt's status events, sorted by ``time``.
    """

    def __init__(self, events):
        self.start = self.end = self.signal = None
        self.phases = []
        self.legs = {}  # leg -> columns (window folders in order), windows, rows, md_only
        self.jobs = {}  # (output_dir, runtype) -> job record
        self.last_time = None
        for event in events:
            self._apply(event)
        # MD and re-scoring state per folder.
        self.md_state, self.post_state = {}, {}
        for job in self.jobs.values():
            states = self.post_state if job["phase"] == "post_analysis" else self.md_state
            states[job["dir"]] = _merge_state(states.get(job["dir"]), job["state"])
        self.endstate_label = (self.start or {}).get("endstate_label")

    def _leg(self, name):
        return self.legs.setdefault(
            name, {"columns": [], "plan_columns": [], "windows": {}, "rows": {}, "md_only": False}
        )

    def _apply(self, event):
        kind = event.get("event")
        self.last_time = event.get("time", self.last_time)
        if kind == "run_start":
            self.start = event
        elif kind == "run_end":
            self.end = event
        elif kind == "signal":
            self.signal = event
        elif kind == "phase":
            self.phases.append(event)
        elif kind == "plan":
            leg = self._leg(event.get("leg", "?"))
            leg["md_only"] = bool(event.get("md_only"))
            dirs = []
            for window in event.get("windows") or []:
                folder = window.get("output_dir")
                if not folder:
                    continue
                old = leg["windows"].get(folder)
                if old and old.get("needs_md"):
                    # A later adaptive-lambda round finds this window's MD on disk: it still ran.
                    window = dict(window, needs_md=True)
                leg["windows"][folder] = window
                dirs.append(folder)
            # post_row cells follow this round's column order; older-only windows stay at the end.
            leg["plan_columns"] = dirs
            current = set(dirs)
            leg["columns"] = dirs + [d for d in leg["columns"] if d not in current]
        elif kind == "post_row":
            leg = self._leg(event.get("leg", "?"))
            row = leg["rows"].setdefault(event.get("trajectory"), {})
            for column, cell in zip(leg["plan_columns"], event.get("cells") or []):
                new = {"cell": cell.get("cell"), "dir": cell.get("output_dir")}
                old = row.get(column)
                # A cell that ran stays; a later round may only find it cached, duplicate or unneeded.
                if old and old["cell"] in ("scheduled", "cached") and new["cell"] not in ("scheduled", "cached"):
                    continue
                row[column] = new
        elif kind == "overlap":
            # Events arrive in time order, so a later adaptive-lambda round replaces the earlier one.
            self._leg(event.get("leg", "?"))["overlap"] = event
        elif kind in ("job_start", "job_end", "job_fail"):
            key = (event.get("output_dir"), event.get("runtype") or "")
            job = self.jobs.setdefault(
                key,
                {
                    "dir": event.get("output_dir"),
                    "runtype": event.get("runtype") or "",
                    "phase": event.get("phase"),
                    "gpu": event.get("gpu"),
                    "state": None,
                    "starts": 0,
                    "fails": [],
                },
            )
            job["time"] = event.get("time")
            if kind == "job_start":
                job["state"] = "running"
                job["starts"] += 1
                job["started"] = event.get("time")
            elif kind == "job_end":
                job["state"] = "done"
                job["wall_s"] = event.get("wall_s")
            else:
                job["state"] = "failed"
                job["fails"].append(event)

    def done_phases(self):
        """Phase numbers completed; an adaptive-lambda round starts phases 3-7 over."""
        done = set()
        for event in self.phases:
            if event.get("round") is not None:
                done -= {3, 4, 5, 6, 7}
                continue
            match = _PHASE_RE.search(event.get("message", ""))
            if match:
                done.add(int(match.group(1)))
        return done

    @property
    def complete(self):
        return any(_COMPLETE_TEXT in event.get("message", "") for event in self.phases)

    def row_cells(self, leg, trajectory):
        """State of each column's cell in one trajectory's row, or None before its ``post_row``."""
        row = leg["rows"].get(trajectory)
        if row is None:
            return None
        cells = []
        for column in leg["columns"]:
            cell = row.get(column)
            if cell is None:
                cells.append("none")
            elif cell["cell"] in ("scheduled", "cached"):
                state = self.post_state.get(cell["dir"])
                cells.append(state or ("cached" if cell["cell"] == "cached" else "queued"))
            else:
                cells.append(cell["cell"])  # not_needed or duplicate
        return cells

    def leg_views(self, matrix=False):
        """Per-leg progress, and its windows as rows of states in cycle order from the endstate.

        A row (one ``state_label``, or the ``lj_*`` family) holds its windows' MD states, the values
        its tick axes show, and its own re-scoring count. With ``matrix`` the re-scoring matrix comes
        too, rows and columns in the same order. Failed re-scoring cells keep their folder, which is
        the ``window`` of their failure card, so the page can open that error in the log.
        """
        mode = (self.start or {}).get("restraint_coordinate")
        views = []
        order = list(LEG_NAMES)
        for name in sorted(self.legs, key=lambda n: order.index(n) if n in order else len(order)):
            leg = self.legs[name]
            # sorted is stable: windows the key cannot tell apart keep the plan's order.
            columns = sorted(leg["columns"], key=lambda d: cycle_key(leg["windows"][d], self.endstate_label, mode))
            position = {d: i for i, d in enumerate(leg["columns"])}
            md, rescore = Counter(), Counter()
            estimated = False
            groups, rows = [], []
            for folder in columns:
                window = leg["windows"][folder]
                needs_md = window.get("needs_md")
                if needs_md is None:
                    continue  # a Hamiltonian column only (no_flat_bottom): no trajectory of its own
                md_state = self.md_state.get(folder, "queued") if needs_md else "not_needed"
                if needs_md:
                    md["total"] += 1
                    md[md_state] += 1
                cells = self.row_cells(leg, folder)  # in the plan's column order
                if cells is not None:
                    cells = [cells[position[d]] for d in columns]
                counts = Counter(done=0, total=0)
                if leg["md_only"]:
                    pass
                elif cells is None:
                    counts["total"] = len(columns)
                    estimated = True
                else:
                    counted = [c for c in cells if c in _COUNTED]
                    counts["done"] = sum(c in ("done", "cached") for c in counted)
                    counts["total"] = len(counted)
                    counts.update(c for c in counted if c in ("running", "failed"))
                rescore.update(counts)
                row = leg["rows"].get(folder, {})
                failed = {
                    i: row[d]["dir"]
                    for i, (d, cell) in enumerate(zip(columns, cells or []))
                    if cell == "failed" and row.get(d, {}).get("dir")
                }
                label = str(window.get("state_label", "?"))
                kind = state_kind(label, self.endstate_label)
                group = group_name(label, self.endstate_label)
                view = {
                    "dir": folder,
                    "state_label": label,
                    "label": window_label(window, self.endstate_label, name, mode),
                    "values": window_values(window, name, mode),
                    "ticks": window_ticks(window, kind, name),
                    "md": md_state,
                    "rescore": [counts["done"], counts["total"]],
                }
                if not groups or groups[-1]["group"] != group:
                    groups.append({"group": group, "axes": row_axes(kind, name, mode), "windows": [],
                                   "rescore": Counter(), "estimated": False, "fail_dir": None})
                here = groups[-1]
                here["windows"].append(view)
                here["rescore"].update(counts)
                here["estimated"] = here["estimated"] or (cells is None and not leg["md_only"])
                here["fail_dir"] = here["fail_dir"] or next(iter(failed.values()), None)
                rows.append({"dir": folder, "label": view["label"], "group": group, "cells": cells, "failed": failed})
            for here in groups:
                here["rescore"] = dict(here["rescore"], estimated=here.pop("estimated"))
            leg_view = {
                "leg": name,
                "name": LEG_NAMES.get(name, name),
                "md": dict(md),
                "rescore": dict(rescore, estimated=estimated),
                "groups": groups,
            }
            if matrix:
                leg_view["matrix"] = {
                    "columns": [
                        {
                            "dir": d,
                            "label": window_label(leg["windows"][d], self.endstate_label, name, mode),
                            "group": group_name(
                                str(leg["windows"][d].get("state_label", "?")), self.endstate_label
                            ),
                        }
                        for d in columns
                    ],
                    "rows": rows,
                }
                # The leg's overlap heat map and flagged neighbour pairs; None until its MBAR has run.
                leg_view["overlap"] = overlap_view(
                    leg.get("overlap"),
                    leg["windows"],
                    name,
                    _number(self.start or {}, "min_degree_overlap"),
                    self.endstate_label,
                    mode,
                )
            views.append(leg_view)
        return views

    def locations(self):
        """``{output_dir: description}`` of every MD window and re-scoring cell, for failure cards."""
        mode = (self.start or {}).get("restraint_coordinate")
        where = {}
        for name, leg in self.legs.items():
            leg_name = LEG_NAMES.get(name, name)

            def label(window):
                return window_label(window, self.endstate_label, name, mode)

            for folder in leg["columns"]:
                where[folder] = f"{leg_name} · {label(leg['windows'][folder])} · MD"
            for trajectory, row in leg["rows"].items():
                source = leg["windows"].get(trajectory, {})
                for column, cell in row.items():
                    if cell.get("dir"):
                        where[cell["dir"]] = (
                            f"{leg_name} · {label(source)} trajectory, "
                            f"re-scored under {label(leg['windows'].get(column, {}))}"
                        )
        return where

    def other_jobs(self):
        """State counts of jobs outside the window plan (e.g. the endstate MD of Phase 2)."""
        known = set()
        for leg in self.legs.values():
            known.update(leg["columns"])
            for row in leg["rows"].values():
                known.update(cell["dir"] for cell in row.values() if cell.get("dir"))
        counts = {}
        for job in self.jobs.values():
            if job["dir"] not in known:
                counts.setdefault(job["phase"] or "?", Counter())[job["state"]] += 1
        return {phase: dict(c) for phase, c in counts.items()}


def failure_cards(fail_events, log, where=None):
    """Failures from both sources, one card per (job kind, window, cause).

    Parameters
    ----------
    fail_events : list of dict
        ``job_fail`` status events.
    log : LogScan
        The attempt's leader log.
    where : dict, optional
        ``{output_dir: description}`` from :meth:`EventState.locations`.

    Returns
    -------
    list of dict
        Cards in order of first appearance. ``failures`` counts how often the failure happened (the
        larger of the two sources, since a failure is usually in both).
    """
    where = where or {}
    cards = {}

    def card_for(kind, window, cause, first):
        key = (kind or "?", window or "", cause)
        if key not in cards:
            cards[key] = dict(
                first, kind=kind or "?", window=window, cause=cause, where=where.get(window),
                events=0, log_hits=0, line=None,
            )
        return cards[key]

    for event in fail_events:
        if "returncode" in event:
            # Same layout as the RuntimeError text, so both sources give the same cause.
            detail = (
                f"  command: {event.get('command', '')}\n  stderr: {event.get('stderr', '')}\n"
                f"  stdout: {event.get('stdout', '')}\n{event.get('mdout_tails', '')}"
            )
        else:
            detail = str(event.get("error", ""))
        card = card_for(
            event.get("runtype") or "?",
            event.get("output_dir"),
            root_cause(detail),
            {
                "returncode": event.get("returncode"),
                "command": event.get("command"),
                "detail": detail[-MAX_DETAIL_CHARS:],
                "time": event.get("time"),
                "host": event.get("host"),
            },
        )
        card["events"] += 1
    for failure in log.failures:
        card = card_for(
            failure["kind"],
            failure["window"],
            failure["cause"],
            {
                "returncode": failure["returncode"],
                "command": failure["command"],
                "detail": failure["detail"],
                "time": failure["time"],
                "host": None,
            },
        )
        card["log_hits"] += 1
        if card["line"] is None:
            card["line"] = failure["line"]
        card.setdefault("job", failure["job"])
    for record in log.worker_exits:
        if record["has_block"]:
            continue
        reason = f", Toil exit reason {record['reason']}" if record["reason"] else ""
        card = card_for(
            record["job"],
            None,
            f"Worker exited with value {record['value']}{reason}; the job left no log",
            {
                "returncode": record["value"],
                "command": None,
                "detail": (
                    "Toil saw this job's worker exit but got no log from it, so there is no error "
                    "message. A worker killed from outside (out of memory, a node problem) looks like this."
                ),
                "time": record["time"],
                "host": None,
            },
        )
        card["log_hits"] += 1
        if card["line"] is None:
            card["line"] = record["line"]
        card.setdefault("job", record["job"])
    for record in log.leader_errors:
        detail = "\n".join(record["lines"])
        cause = root_cause(detail)
        if "FailedJobsException" in cause:
            continue  # the end of a failed run: its failed jobs have cards of their own
        card = card_for(
            "Toil leader",
            None,
            cause,
            {
                "returncode": None,
                "command": None,
                "detail": detail[-MAX_DETAIL_CHARS:],
                "time": record["time"],
                "host": None,
            },
        )
        card["log_hits"] += 1
        if card["line"] is None:
            card["line"] = record["line"]
        card.setdefault("job", "Toil leader")
    for card in cards.values():
        card["failures"] = max(card["events"], card["log_hits"])
        card["advice"] = advice(card["cause"], card["detail"] or "")
        card["sections"] = amber_sections(card["detail"] or "")
    return sorted(cards.values(), key=lambda c: (c["time"] or 0, c["line"] or 0))


# The layout of the RuntimeError Calculation.run raises (and of a job_fail event's text): "  command:",
# "  stderr:", "  stdout:", then per mdout file "  <name>:" and its last lines indented four spaces,
# or "  mdout: none written"; "  ... N more mdout files" when there were more than three.
_SECTION_RE = re.compile(r"^  (?P<key>command|stderr|stdout):\s?(?P<rest>.*)$")
_MDOUT_HEAD_RE = re.compile(r"^  (?P<name>[^\s:]*mdout[^\s:]*):$")
_TOIL_LOG_LINE_RE = re.compile(r"^\[\d{4}-\d\d-\d\d[T ]")  # Toil's own log lines after the AMBER text


def amber_sections(detail):
    """A failed AMBER job's output split for the page, or None if ``detail`` is not AMBER error text.

    Parameters
    ----------
    detail : str
        A failure card's ``detail``.

    Returns
    -------
    dict or None
        ``{"stderr": str, "stdout": str, "mdout": [{"name": str, "text": str}], "note": str or None}``.
        ``detail`` keeps only its last characters, so the first section may start part-way or be
        missing; the card's ``command`` is kept whole elsewhere.
    """
    parts = {"stderr": [], "stdout": []}
    mdout, note, current, found = [], None, None, False
    for line in detail.splitlines():
        if _TOIL_LOG_LINE_RE.match(line):
            current = None
            continue
        match = _SECTION_RE.match(line)
        if match:
            found = True
            current = parts.get(match["key"])  # None for "command"
            if current is not None and match["rest"].strip():
                current.append(match["rest"])
            continue
        if line.strip() == "mdout: none written":
            found, current, note = True, None, "No mdout file was written."
            continue
        match = _MDOUT_HEAD_RE.match(line)
        if match:
            found, current = True, []
            mdout.append({"name": match["name"], "lines": current})
            continue
        if line.startswith("  ... ") and "more mdout files" in line:
            current, note = None, line.strip()
            continue
        if current is not None:
            current.append(line[4:] if line.startswith("    ") else line)
    if not found:
        return None
    return {
        "stderr": "\n".join(parts["stderr"]).strip(),
        "stdout": "\n".join(parts["stdout"]).strip(),
        "mdout": [{"name": f["name"], "text": "\n".join(f["lines"]).rstrip()} for f in mdout],
        "note": note,
    }


def stage_strip(done_phases, complete, md, rescore, state):
    """Status of each of the seven ``STAGES``.

    Parameters
    ----------
    done_phases : set of int
        Phases with a "✓ Phase N Complete" marker.
    complete : bool
        The final "DDM Workflow Complete" marker was seen.
    md, rescore : dict or None
        ``done`` / ``total`` counts, or None when only the log is known.
    state : str
        The attempt's state.

    Returns
    -------
    list of str
        ``done``, ``active`` or ``pending`` per stage; where a run stopped, the stage reads
        ``failed``, ``killed`` or ``stalled`` instead of ``active``.
    """
    if complete or 7 in done_phases or state == "succeeded":
        return ["done"] * len(STAGES)
    stages = ["pending"] * len(STAGES)
    for number in (1, 2, 3, 4):
        if number in done_phases:
            stages[number - 1] = "done"
    if md and md.get("total") and md.get("done") == md["total"]:
        stages[4] = "done"
    if (
        rescore
        and rescore.get("total")
        and not rescore.get("estimated")
        and rescore.get("done") == rescore["total"]
    ):
        stages[5] = "done"
    current = next((i for i, s in enumerate(stages) if s != "done"), None)
    if current is not None:
        stages[current] = "active"
        # Re-scoring of a window starts as soon as its MD ends, so it overlaps the MD stage.
        if current == 4 and stages[5] != "done" and rescore and (rescore.get("done") or rescore.get("running")):
            stages[5] = "active"
    if state in ("failed", "killed", "stalled"):
        stages = [state if s == "active" else s for s in stages]
    return stages


class Attempt:
    """One submission of a ligand's workflow: ``<complex>_job_NNN``.

    Parameters
    ----------
    log_path : str
        The Toil leader log, ``<complex>_job_NNN.txt``; status files are found next to it.
    """

    def __init__(self, log_path):
        match = _ATTEMPT_RE.match(os.path.basename(log_path))
        self.complex = match["complex"]
        self.number = int(match["number"])
        self.log_path = log_path
        self._status_glob = glob.escape(log_path[: -len(".txt")]) + ".status.*.jsonl"
        self.log = LogScan()
        self._log_tail = _Tail(log_path)
        self._status_tails = {}
        self.events = []
        self._state = None
        # Toil's message bus, where main() asks Toil to write it (runs before that have none).
        self.bus = BusScan()
        self._bus_tail = _Tail(log_path[: -len(".txt")] + ".bus")

    def refresh(self):
        """Read what was appended to the log, status and bus files since the last call."""
        for number, text in self._log_tail.new_lines():
            self.log.feed(number, text)
        bus_lines = self._bus_tail.new_lines()
        for _, text in bus_lines:
            self.bus.feed(text)
        if bus_lines:
            self.bus.last_seen = time.time()
        new = []
        for path in glob.glob(self._status_glob):
            tail = self._status_tails.setdefault(path, _Tail(path))
            for _, text in tail.new_lines():
                try:
                    event = json.loads(text)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    new.append(event)
        if new:
            # Files from several hosts: merge them by time.
            self.events.extend(new)
            self.events.sort(key=lambda e: e.get("time") or 0)
            self._state = None

    @property
    def state(self):
        """The :class:`EventState` of the events read so far."""
        if self._state is None:
            self._state = EventState(self.events)
        return self._state

    def last_activity(self):
        """Time of the newest event or log write, or None."""
        times = [self.state.last_time] if self.events else []
        try:
            times.append(os.path.getmtime(self.log_path))
        except OSError:
            pass
        times = [t for t in times if t]
        return max(times) if times else None

    def status(self, now, stall_s):
        """``(state, reason)``: succeeded, failed, killed, stalled or running, and why if known."""
        events = self.state if self.events else None
        end = events.end if events else None
        signal = events.signal if events else None
        if end is not None:
            if end.get("success"):
                return "succeeded", None
            if signal or end.get("error_type") in ("SystemExit", "KeyboardInterrupt"):
                return "killed", (signal or {}).get("name") or end.get("error_type")
            return "failed", end.get("error")
        if signal is not None:
            return "killed", signal.get("name")
        if self.log.result == "succeeded":
            return "succeeded", None
        if self.log.result == "failed":
            return "failed", f"{self.log.failed_count} failed jobs"
        last = self.last_activity()
        if last is not None and now - last > stall_s:
            return "stalled", f"no activity for {int((now - last) // 60)} min"
        return "running", None

    # failures() keeps its last cards here, with the amount of input they were built from.
    _cards = None
    _cards_key = None
    # A path of three or more parts, absolute or relative: the reason line keeps only the last one.
    _LONG_PATH_RE = re.compile(r"(?<![\w.~-])[\w.~-]*(?:/[^\s'\"/:,]+){2,}/(?P<last>[^\s'\"/:,]+)")
    # Two or more module names in front of an exception: toil.jobStores.abstractJobStore.NoSuchFileException.
    _MODULE_PATH_RE = re.compile(r"\b(?:[a-z_]\w*\.){2,}(?=\w*(?:Error|Exception)\b)")
    # Leading words that say nothing about the error: ISDDM and Toil raise RuntimeError for their own
    # messages, and "stderr:" is where AMBER printed it.
    _EMPTY_PREFIX_RE = re.compile(r"^(?:RuntimeError|stderr|stdout):\s*")

    def failures(self):
        """This attempt's failure cards (see :func:`failure_cards`), rebuilt only after new input.

        The runs table asks for them on every refresh, and a finished run's cards never change.
        """
        key = (len(self.events), self._log_tail.line_count)
        if key != self._cards_key:
            fails = [e for e in self.events if e.get("event") == "job_fail"]
            self._cards = failure_cards(fails, self.log, self.state.locations() if self.events else None)
            self._cards_key = key
        return self._cards

    def failure_reason(self):
        """The runs table's reason for a failed attempt: the first error that says why, and where.

        Returns
        -------
        str or None
            e.g. ``Coordinate resetting (SHAKE) cannot be accomplished — Running restraint window.
            Conformational restraint: -4.0 (+3 more like it)``; None when no failure has a card.
            An error that gives no reason (AMBER with no message, a worker that left no log) is
            named only when every card is like that.
        """
        cards = self.failures()
        if not cards:
            return None

        def says_why(card):
            return card["cause"] != NO_AMBER_MESSAGE and not card["cause"].startswith("Worker exited with value")

        def short(cause):
            cause = " ".join(cause.split())
            cause = self._LONG_PATH_RE.sub(lambda m: "…/" + m["last"], cause)
            cause = self._MODULE_PATH_RE.sub("", cause)
            cause = self._EMPTY_PREFIX_RE.sub("", cause).rstrip(" ,;:")
            return cause if len(cause) <= 200 else cause[:199] + "…"

        def error_of(card):
            # Same advice means the same error, even when the paths in the messages differ.
            return (card["advice"] or {}).get("likely") or short(card["cause"])

        first = next((c for c in cards if says_why(c)), cards[0])
        mine = error_of(first)
        others = [error_of(c) for c in cards if c is not first]
        more = []
        if others.count(mine):
            more.append(f"+{others.count(mine)} more like it")
        different = len(set(others) - {mine})
        if different:
            more.append(f"{different} other error{'s' if different > 1 else ''}")
        place = first["where"] or (first["kind"] if first["kind"] != "?" else None)
        if place and " " not in place:
            place += " job"  # a Toil job name, e.g. run_compute_mbar
        text = short(first["cause"]) + (f" — {place}" if place else "")
        return text + (f" ({', '.join(more)})" if more else "")

    def view(self, now, stall_s, detail=False):
        """This attempt as a JSON-ready dict: the overview row, or with ``detail`` the full view."""
        state, reason = self.status(now, stall_s)
        if state == "failed":
            reason = self.failure_reason() or reason  # Toil's "N failed jobs" only if no card says more
        last = self.last_activity()
        events = self.state if self.events else None
        start = (events.start or {}).get("time") if events else None
        start = start or self.log.first_time
        if events and events.end:
            end = events.end.get("time")
        elif state == "running":
            end = now
        else:
            end = self.log.last_time if state != "stalled" and self.log.last_time else last
        view = {
            "attempt": self.number,
            "state": state,
            "reason": reason,
            "from_log": events is None,
            "start": start,
            "elapsed": (end - start) if start and end else None,
            "last_activity": last,
        }
        if events:
            legs = events.leg_views(matrix=detail)
            md, rescore = Counter(), Counter()
            for leg in legs:
                md.update({k: v for k, v in leg["md"].items()})
                rescore.update({k: v for k, v in leg["rescore"].items() if k != "estimated"})
            rescore_view = dict(rescore, estimated=any(leg["rescore"]["estimated"] for leg in legs))
            view.update(
                md=dict(md),
                rescore=rescore_view,
                stages=stage_strip(events.done_phases(), events.complete, md, rescore_view, state),
            )
        else:
            md = {"done": self.log.timing.get("intermediate_md", 0), "total": None}
            rescore = {"done": self.log.timing.get("post_analysis", 0), "total": None}
            view.update(
                md=md,
                rescore=rescore,
                stages=stage_strip(self.log.phases, self.log.complete, None, None, state),
            )
        if detail:
            downstream = [name for name, job_id in self.log.failed_at_end if job_id not in self.log.own_failures]
            view.update(
                run=dict(events.start or {}) if events else {},
                legs=legs if events else [],
                other_jobs=events.other_jobs() if events else {},
                phases=[e.get("message") for e in events.phases] if events else sorted(self.log.phases),
                timing=dict(self.log.timing),
                failures=self.failures(),
                downstream=downstream,
                log_file=self.log_path,
            )
        return view


class Batch:
    """Every run under one batch directory, with attempts grouped by ligand.

    Parameters
    ----------
    root : str
        The batch directory: a workflow ``top_directory_path``, or a folder whose subfolders are.
    stall_minutes : float
        A run with no event or log write for this long is shown as stalled.
    """

    def __init__(self, root, stall_minutes=30):
        self.root = os.path.abspath(root)
        self.stall_s = stall_minutes * 60
        self.attempts = {}

    def refresh(self):
        """Find new attempts and read what every attempt appended since the last call."""
        for pattern in _LOG_GLOBS:
            for path in glob.glob(os.path.join(glob.escape(self.root), pattern)):
                if path not in self.attempts and _ATTEMPT_RE.match(os.path.basename(path)):
                    self.attempts[path] = Attempt(path)
        for attempt in self.attempts.values():
            attempt.refresh()

    def runs(self):
        """``{name: [Attempt, ...]}``, oldest attempt first.

        The name is the complex, prefixed by its subfolder when it is not directly in the batch
        directory.
        """
        runs = {}
        for attempt in self.attempts.values():
            folder = os.path.relpath(os.path.dirname(attempt.log_path), self.root)
            name = attempt.complex if folder == "." else f"{folder}/{attempt.complex}"
            runs.setdefault(name, []).append(attempt)
        for attempts in runs.values():
            attempts.sort(key=lambda a: a.number)
        return runs

    def overview(self, now=None):
        """One row per ligand, most urgent first, plus counts by state."""
        now = time.time() if now is None else now
        rows = []
        for name, attempts in self.runs().items():
            views = [a.view(now, self.stall_s) for a in attempts]
            row = dict(views[-1], name=name)
            if row["state"] == "running" and len(views) > 1:
                row["state"] = "retrying"
            row["attempts"] = [{"attempt": v["attempt"], "state": v["state"]} for v in views]
            rows.append(row)
        rows.sort(key=lambda r: (STATE_ORDER.index(r["state"]), r["name"]))
        return {
            "batch": os.path.basename(self.root),
            "root": self.root,
            "time": now,
            "stall_minutes": self.stall_s / 60,
            "stages": list(STAGES),
            "counts": dict(Counter(r["state"] for r in rows)),
            "runs": rows,
        }

    def run(self, name, attempt=None, now=None):
        """Full view of one ligand's attempt (the last one by default), or None if unknown."""
        now = time.time() if now is None else now
        attempts = self.runs().get(name)
        if not attempts:
            return None
        chosen = attempts[-1] if attempt is None else next((a for a in attempts if a.number == attempt), None)
        if chosen is None:
            return None
        view = chosen.view(now, self.stall_s, detail=True)
        view.update(
            name=name,
            stages_names=list(STAGES),
            attempts=[{"attempt": a.number, "state": a.status(now, self.stall_s)[0]} for a in attempts],
        )
        return view

    def toil_overview(self, now=None):
        """The Toil tab: one row per ligand from its last attempt's message bus, problems first.

        Rows with jobs Toil gave up on, lost, or must retry come first; runs with no bus file last.
        """
        now = time.time() if now is None else now
        rows = []
        for name, attempts in self.runs().items():
            last = attempts[-1]
            state = last.status(now, self.stall_s)[0]
            if state == "running" and len(attempts) > 1:
                state = "retrying"
            rows.append(dict(bus_view(last.bus), name=name, attempt=last.number, state=state))

        def urgency(row):
            if not row["available"]:
                return len(BUS_STATES)
            problems = ("given_up", "missing", "retry_pending")
            return next((i for i, s in enumerate(problems) if row["totals"].get(s)), len(problems))

        rows.sort(key=lambda r: (urgency(r), r["name"]))
        totals = Counter()
        for row in rows:
            totals.update(row["totals"])
        return {
            "batch": os.path.basename(self.root),
            "time": now,
            "states": list(BUS_STATES),
            "totals": dict(totals),
            "runs": rows,
        }

    def toil_run(self, name, attempt=None):
        """The Toil tab's detail for one ligand's attempt (the last one by default), or None if unknown."""
        attempts = self.runs().get(name)
        if not attempts:
            return None
        chosen = attempts[-1] if attempt is None else next((a for a in attempts if a.number == attempt), None)
        if chosen is None:
            return None
        view = bus_view(chosen.bus, detail=True)
        view.update(
            name=name,
            attempt=chosen.number,
            attempts=[{"attempt": a.number, "available": a.bus.messages > 0} for a in attempts],
        )
        return view


# Log lines the log viewer hides in its filtered mode: blank lines, compiler floating-point notes,
# Toil's file-transfer chatter and AMBER energy tables echoed into the log.
_NOISE_RE = re.compile(
    r"^\s*$"
    r"|IEEE_[A-Z_]+|floating-point exceptions are signalling"
    r"|Downloaded file"
    r"|^\s*(NSTEP|Etot|EKtot|BOND|1-4 NB|1-4 EEL|EELEC|EGB|VDWAALS|ESURF|RESTRAINT|EAMBER)\b"
    r"|^\s*-{20,}\s*$"
)
MAX_LOG_CONTEXT = 2000
MAX_LINE_CHARS = 2000


def read_log(path, line, context, allowed):
    """Lines around one line of a run log, for the log viewer.

    Parameters
    ----------
    path : str
        The log to read; it must be one of ``allowed``.
    line : int
        Line to centre on, from 1 (failure cards give it).
    context : int
        Lines to return on each side, at most ``MAX_LOG_CONTEXT``.
    allowed : collection of str
        Real paths of the logs the monitor found. Nothing else is served, so the port never
        exposes other files in the batch directory.

    Returns
    -------
    dict or None
        ``file``, ``line``, ``first`` and ``lines`` as ``[number, text, noise]``, where ``noise``
        marks lines the filtered view hides; None if the path isn't allowed or can't be read.
    """
    real = os.path.realpath(path)
    if real not in allowed:
        return None
    line = max(1, int(line))
    context = max(0, min(int(context), MAX_LOG_CONTEXT))
    first, last = max(1, line - context), line + context
    lines = []
    try:
        with open(real, errors="replace") as fh:
            for number, text in enumerate(fh, 1):
                if number < first:
                    continue
                if number > last:
                    break
                text = text.rstrip("\n")
                lines.append([number, text[:MAX_LINE_CHARS], bool(_NOISE_RE.search(text))])
    except OSError:
        return None
    return {"file": real, "line": line, "first": first, "lines": lines}


# The page lives in its own file next to this module; MANIFEST.in ships it with the package.
PAGE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "monitor_page.html")


def _read_page():
    """The page's HTML, or a one-line page saying it is missing (the API still works then)."""
    try:
        with open(PAGE_FILE, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return f"<!DOCTYPE html><p>The monitor page is missing: {PAGE_FILE}</p>"


# Read once when the monitor starts: restart the monitor to pick up an edited page.
PAGE = _read_page()
# Files are re-read at most this often, however many requests arrive.
REFRESH_SECONDS = 5


def make_server(batch, port):
    """The monitor's HTTP server, bound to 127.0.0.1 so it is only reached through an ssh tunnel.

    Every endpoint is a read-only GET: ``/`` (the page), ``/api/status``, ``/api/run``,
    ``/api/toil``, ``/api/toil/run`` and ``/api/log``; see ``PAGE`` for their parameters.

    Parameters
    ----------
    batch : Batch
        The runs to serve.
    port : int
        Port on 127.0.0.1.

    Returns
    -------
    http.server.ThreadingHTTPServer
        Not yet serving: call ``serve_forever()``.
    """
    # Imported here: only the server needs them, not code that imports this module for its data.
    import http.server
    import threading
    from urllib.parse import parse_qs, urlparse

    lock = threading.Lock()  # one request at a time reads files and builds views
    last_refresh = [0.0]

    def api(path, query):
        attempt = int(query["attempt"]) if query.get("attempt") else None
        if path == "/api/status":
            return batch.overview()
        if path == "/api/run":
            return batch.run(query.get("name", ""), attempt)
        if path == "/api/toil":
            return batch.toil_overview()
        if path == "/api/toil/run":
            return batch.toil_run(query.get("name", ""), attempt)
        if path == "/api/log":
            allowed = {os.path.realpath(p) for p in batch.attempts}
            return read_log(
                query.get("file", ""), int(query.get("line", 1)), int(query.get("context", 200)), allowed
            )
        return None

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            query = {key: values[-1] for key, values in parse_qs(url.query).items()}
            if url.path == "/":
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            try:
                with lock:
                    if time.time() - last_refresh[0] >= REFRESH_SECONDS:
                        batch.refresh()
                        last_refresh[0] = time.time()
                    data = api(url.path, query)
            except ValueError:  # e.g. line=abc
                self._json(400, {"error": "bad request"})
                return
            except Exception as exc:  # keep serving; show what broke
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
            if data is None:
                self._json(404, {"error": "not found"})
            else:
                self._json(200, data)

        def _json(self, code, data):
            self._send(code, json.dumps(data).encode("utf-8"), "application/json")

        def _send(self, code, body, content_type):
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser went away mid-reply

        def log_message(self, format, *args):
            pass  # a line per request every 20 s would bury the startup message

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def default_port():
    """``8000 + uid % 1000``: the port the workflow's ``[MONITOR]`` hint prints."""
    return 8000 + os.getuid() % 1000


def main(argv=None):
    """``python -m implicit_solvent_ddm.monitor <batch_dir> [--port N] [--stall-minutes M]``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m implicit_solvent_ddm.monitor",
        description="Web monitor for ISDDM Toil runs. Listens on 127.0.0.1 only: open it "
        "through an ssh tunnel (ssh -L PORT:localhost:PORT ...).",
    )
    parser.add_argument(
        "batch_dir", help="top_directory_path of the runs, or a folder whose subfolders are"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=default_port(),
        help="port on 127.0.0.1 (default: 8000 + uid %% 1000 = %(default)s, as [MONITOR] prints)",
    )
    parser.add_argument(
        "--stall-minutes",
        type=float,
        default=30,
        help="show a run as stalled after this long with no activity (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    if not os.path.isdir(args.batch_dir):
        parser.error(f"not a directory: {args.batch_dir}")
    batch = Batch(args.batch_dir, stall_minutes=args.stall_minutes)
    batch.refresh()
    try:
        server = make_server(batch, args.port)
    except OSError as exc:
        parser.error(
            f"cannot listen on port {args.port} ({exc.strerror}). "
            "Is another monitor still running? Stop it, or pick another port with --port."
        )
    print(f"Monitoring {batch.root}: {len(batch.runs())} run(s) found")
    print(f"Serving on http://localhost:{args.port} (127.0.0.1 only). Ctrl-C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
