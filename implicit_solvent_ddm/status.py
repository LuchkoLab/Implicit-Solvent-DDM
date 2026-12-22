"""Status events for the job monitor (``monitor.py``).

The workflow appends one JSON line per event to
``<top_directory_path>/<complex>_job_NNN.status.<host>.jsonl``. Every process on a host appends to
that host's file, so appends never cross NFS clients. Writing an event must never break a run, so
nothing here raises.
"""

import contextlib
import json
import os
import signal
import socket
import time

ENV_VAR = "ISDDM_STATUS_PREFIX"
# Longest string kept in one field; stderr and mdout tails can be far longer.
MAX_FIELD_CHARS = 8000

_HOST = socket.gethostname().split(".")[0]


def configure(prefix):
    """Turn status events on for this process and the Toil workers it starts.

    Parameters
    ----------
    prefix : str
        Status file path without the host suffix, e.g. ``<top>/<complex>_job_001.status``.
        Workers inherit it through the environment.
    """
    os.environ[ENV_VAR] = prefix


def status_file():
    """This host's status file, or None when status events are off."""
    prefix = os.environ.get(ENV_VAR)
    return f"{prefix}.{_HOST}.jsonl" if prefix else None


def _clip(value):
    # Keep the end: the last lines of stderr or an mdout carry the error.
    if isinstance(value, str) and len(value) > MAX_FIELD_CHARS:
        return f"[{len(value) - MAX_FIELD_CHARS} chars cut] " + value[-MAX_FIELD_CHARS:]
    return value


def emit(event, **fields):
    """Append one event to this host's status file. Never raises; does nothing when off.

    Parameters
    ----------
    event : str
        Event name, e.g. ``job_start``.
    **fields
        Values to record; anything not JSON-serialisable is written as ``str(value)``.
    """
    try:
        target = status_file()
        if target is None:
            return
        record = {"time": round(time.time(), 3), "host": _HOST, "pid": os.getpid(), "event": event}
        record.update({key: _clip(value) for key, value in fields.items()})
        line = (json.dumps(record, default=str) + "\n").encode("utf-8")
        # One write on an O_APPEND descriptor, so lines from concurrent workers never interleave.
        fd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except Exception:
        pass


def failure_fields(exc):
    """Short description of the exception that ended a run, for ``run_end``.

    A ``FailedJobsException`` message is one line naming the failed jobs, followed by every failed
    job's full log; only that first line is kept.

    Parameters
    ----------
    exc : BaseException
        The exception raised out of ``toil.start`` or ``toil.restart``.

    Returns
    -------
    dict
        ``error_type``, ``error`` (first line) and ``failed_jobs`` (count, or None).
    """
    try:
        return {
            "error_type": type(exc).__name__,
            "error": str(exc).split("\n", 1)[0],
            "failed_jobs": getattr(exc, "numberOfFailedJobs", None),
        }
    except Exception:
        return {"error_type": "unknown"}


def watch_sigterm():
    """Record a SIGTERM (Slurm cancel or time limit) as a ``signal`` event, then pass it on.

    Call inside ``with Toil(options)``: Toil installs its own SIGTERM handler on entry, and this
    one calls it afterwards so Toil shuts down exactly as before.
    """
    previous = signal.getsignal(signal.SIGTERM)

    def _handler(signum, frame):
        emit("signal", name=signal.Signals(signum).name)
        if callable(previous):
            previous(signum, frame)
        elif previous != signal.SIG_IGN:
            raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handler)


@contextlib.contextmanager
def recording_run():
    """Write ``run_end`` when the workflow returns or raises, and watch for SIGTERM.

    Enter it right after Toil, ``with Toil(options) as toil, status.recording_run():``, so the
    SIGTERM handler wraps Toil's and ``run_end`` is written before Toil's own cleanup.
    """
    watch_sigterm()
    try:
        yield
    except BaseException as exc:
        emit("run_end", success=False, **failure_fields(exc))
        raise
    emit("run_end", success=True)
