# Job monitor for ISDDM runs

Branch `feature/job-monitor`, off `integration/v2.0.0` at `df444d2`.

A local web page that shows each ligand's run while it runs, and after: the stage it is on, every
window's MD, every re-scoring job, and a readable card for each failure (the AMBER error, the
command, likely causes, and a link into the log). How to open it is in the README, "Monitoring a
run".

## How it works

```
Slurm jobs (compute nodes)            shared disk (top_directory_path)        login node              laptop
workflow + Toil workers  ──write──►   <complex>_job_NNN.txt          (Toil log)
                                      <complex>_job_NNN.status.<host>.jsonl ──read──► monitor.py ──► browser
                                      <complex>_job_NNN.bus          (Toil message bus)   127.0.0.1:PORT  (ssh -L)
```

- The workflow appends one JSON line per event to a status file (`status.py`). Jobs never talk to
  the monitor; they only write files.
- `monitor.py` reads only what was appended since its last look, rebuilds each run's state, and
  serves the page and a small read-only JSON API on 127.0.0.1. It uses the standard library only.
- One monitor shows every run in a folder (and one level of subfolders); new runs appear on their
  own. The port is `8000 + uid % 1000` unless `--port` is given.
- Runs from before this change have no status events; they get a log-only view.

## New files

| File | What it is |
|---|---|
| `implicit_solvent_ddm/status.py` | Writes the status events. Never raises, does nothing when not configured. |
| `implicit_solvent_ddm/monitor.py` | Reads logs, status events and the message bus; builds the views; runs the web server (`python -m implicit_solvent_ddm.monitor`). |
| `implicit_solvent_ddm/monitor_page.html` | The page (HTML, CSS and JavaScript in one file); ships with the package through `MANIFEST.in`'s `graft`. |
| `implicit_solvent_ddm/tests/test_monitor.py` | 28 tests; no AMBER, no Toil workflow. |
| `features/job_monitor.md` | This report. |

### `status.py`

| Function | Does |
|---|---|
| `configure(prefix)` | Turns events on for this process and the Toil workers it starts (environment variable `ISDDM_STATUS_PREFIX`). |
| `status_file()` | This host's file, `<prefix>.<host>.jsonl`, or None when off. |
| `emit(event, **fields)` | Appends one line in a single `O_APPEND` write, so workers on one host never interleave. Long text fields keep their last 8000 characters. |
| `failure_fields(exc)` | `error_type`, the first line of the error, and the number of failed jobs, for `run_end`. |
| `watch_sigterm()` | Records a Slurm cancel or time limit as a `signal` event, then hands the signal to Toil's own handler. |
| `recording_run()` | Context manager around the Toil run: writes `run_end` (success or the error) and installs `watch_sigterm`. |

### `monitor.py`

| Part | Does |
|---|---|
| `root_cause`, `advice` | Picks the line that says why a job failed and matches it against 24 known errors (SHAKE, vlimit, NaN, GPU memory, missing files, Toil races, ...; 3 of them only as a fallback) for a "Likely / Check" hint. |
| `state_kind`, `group_name`, `window_label`, `window_values`, `window_ticks`, `row_axes`, `restraint_text`, `cycle_key` | Names, order and labels of the windows: rows run from the endstate around the cycle; the restraint ladder is labelled in its units (2^p spring constants, or RMSD tolerance r3 in Å); each circle's tooltip ends with its MBAR key. |
| `LogScan` | Reads the Toil leader log: phases, `[TIMING]` records, failed-job blocks and retries, jobs that failed downstream. |
| `BusScan`, `bus_job_state`, `bus_view` | Reads Toil's message bus (data for the Toil jobs tab). |
| `EventState` | Turns a run's events into legs, rows, MD states, the re-scoring matrix, and window locations for failure cards. |
| `failure_cards`, `amber_sections` | One card per distinct failure, with retries counted, the command, AMBER's stderr/stdout/mdout tail, and the log line to open. |
| `stage_strip` | The seven stages: Setup, Endstate, Restraints, Window setup, MD, Re-scoring, Free energy. |
| `Attempt`, `Batch` | One `<complex>_job_NNN`, and every attempt in a folder: state (running, retrying, stalled, killed, failed, succeeded), counts, reason. |
| `read_log` | The log viewer; serves only the run logs the monitor found. |
| `make_server`, `main`, `default_port` | The HTTP server on 127.0.0.1 and the command line (`--port`, `--stall-minutes`). |

### `monitor_page.html`

- **Runs tab:** one row per ligand, most urgent first, with its stage, MD and re-scoring progress,
  attempts and the reason for a failure.
- **Ligand page** (click a row): the stage strip; a key of the MD circles; per leg, a table with one
  row per state (circles for MD, values under them, the row's re-scoring); the re-scoring matrix;
  the failure cards. A red circle, a "✖ N failed" link or a red matrix cell opens the error.
- **Log viewer:** the run's log around the failing line, filtered or raw.
- **Toil jobs tab:** a placeholder for now.

## Changed files

| File | Change |
|---|---|
| `implicit_ddm_workflow.py` | `main()`: writes Toil's message bus next to the log (`<complex>_job_NNN.bus`); turns status events on; writes `run_start`; prints the `[MONITOR]` line (the ssh command and URL) to the Slurm output and the log; runs the workflow inside `status.recording_run()`. |
| `workflow_phases.py` | New `_PLAN_KEYS` and `_plan_entry()`; `run_intermediate_and_post` writes one `plan` event per leg (its windows, in order) and tags each re-scoring runner with its leg; `phase` events for each phase message and each adaptive-lambda round. |
| `runner.py` | Each trajectory's re-scoring row writes a `post_row` event: one cell per column, `scheduled`, `cached` (loaded from an earlier run), `duplicate` or `not_needed`. |
| `simulations.py` | `job_start`, `job_end` and `job_fail` around every AMBER call. The runtype-to-phase step moved before the call so the events can use it; the existing error on a non-zero AMBER exit is unchanged and now reuses the same command and mdout text. |
| `README.md` | New section "Monitoring a run". |

## Status events

Every line has `time`, `host`, `pid` and `event`, plus:

| Event | Written by | Fields |
|---|---|---|
| `run_start` | `main()` | `complex`, `attempt`, `slurm_job_id`, `log_file`, `restart`, `md_only`, `post_analysis_only`, `adaptive_lambda`, `endstate_method`, `endstate_label`, `restraint_coordinate` (`force` or `rmsd`) |
| `phase` | `initilized_jobs`, `als_round` | `message` (and `round`) |
| `plan` | `run_intermediate_and_post` | `leg`, `md_only`, `windows`: `output_dir`, `needs_md`, `state_label`, `conformational_restraint`, `orientational_restraints`, `charge`, `extdiel`, `igb_value` |
| `post_row` | re-scoring runner | `leg`, `trajectory`, `cells` (`cell`, `output_dir`) |
| `job_start`, `job_end` | `Simulation` | `output_dir`, `system_type`, `phase`, `runtype`, `gpu`; `job_end` adds `wall_s` |
| `job_fail` | `Simulation` | as above, plus `returncode`, `command`, `stderr`, `stdout`, `mdout_tails` (or `error` when AMBER could not start) |
| `signal` | `status.watch_sigterm` | `name` |
| `run_end` | `status.recording_run` | `success`; on failure `error_type`, `error`, `failed_jobs` |

## Choices made in review

- A circle shows MD only; re-scoring has its own bar per row and the matrix.
- Rows start at the endstate and follow the cycle; the restraint ladder runs from weakest to strongest.
- Row names are the original ones (Endstate, Restraint ladder, Interactions back on, No interactions,
  LJ scaling, GB off); electrostatics keeps its name and its λ shows on hover.
- The run records its restraint mode, so the ladder carries units.
- The stage label shows the stage name only.
- Matrix cells are uniform squares; the gap between window types is its own column.

## Testing

- `python -m pytest implicit_solvent_ddm/tests/test_monitor.py -v`: 24 passed locally (Python 3.10,
  Toil 8.2.0).
- A local run of the CB7 test system with 12 restraint windows per leg: succeeded in 22 minutes,
  44/44 MD windows and 743/743 re-scoring jobs, all shown correctly by the monitor.
- Still to check on titan: the tests, a live Slurm job, `scancel` showing "killed (SIGTERM)", and
  the log-only view of old runs.

## Limits and open items

- Anyone on the same login node can reach the port and read what the page shows.
- Out-of-memory kills leave no event; the run shows as stalled.
- Errors raised before AMBER starts have no `job_fail` event; they show only through the log.
- A run's page is empty under the key until the window plan is written (end of Window setup).
- The Toil jobs tab is a placeholder.
