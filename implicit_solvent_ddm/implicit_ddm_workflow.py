"""
Double Decoupling Method (DDM) workflow for free energy calculations.
"""

# from implicit_solvent_ddm.remd import run_remd
import logging
import os
import os.path
import re
import socket
import sys
import time

from pathlib import Path

import numpy as np
import yaml
from toil.common import Toil
from toil.job import Job, JobFunctionWrappingJob

from implicit_solvent_ddm import status
from implicit_solvent_ddm.config import Config
from implicit_solvent_ddm.workflow_phases import (
    setup_workflow_components,
    run_endstate_simulations,
    decompose_system_and_generate_restraints,
    chain_phases_4_to_7,
    als_round,
    refine_schedule,
    initilized_jobs,
)

logger = logging.getLogger(__name__)
working_directory = os.getcwd()


def ddm_workflow(
    job: JobFunctionWrappingJob, config: Config
) -> tuple[Config, Config, Config]:
    """
    Double Decoupling Method (DDM) workflow for free energy calculations.

    This workflow performs a complete DDM calculation including:
    1. Setup and preparation of simulation components
    2. Endstate simulations (complex, receptor, ligand)
    3. System decomposition and restraint generation
    4. Intermediate state simulations with alchemical transformations
    5. Post-processing and analysis

    Parameters
    ----------
    job : JobFunctionWrappingJob
        Toil job wrapper for workflow execution
    config : Config
        Configuration object containing all simulation parameters

    Returns
    -------
    tuple[Config, Config, Config]
        Updated configuration objects for complex, ligand, and receptor systems
    """

    # Phase 1: Setup and Preparation
    setup_jobs = job.addChildJobFn(setup_workflow_components, config)
    updated_config = setup_jobs.rv()

    setup_jobs.addFollowOnJobFn(
        initilized_jobs, 
        message="✓ Phase 1 Complete: Workflow components setup finished"
    )
    setup_jobs.addFollowOnJobFn(
        initilized_jobs,
        message="--> Moving to phase 2: Endstate Simulations"
    )
    
    # Phase 2: Endstate Simulations (depends on setup)
    endstate_jobs = setup_jobs.addFollowOnJobFn(
        run_endstate_simulations, 
        updated_config
    )
    endstate_jobs.addFollowOnJobFn(
        initilized_jobs,
        message="✓ Phase 2 Complete: Endstate simulations finished"
    )
    endstate_jobs.addFollowOnJobFn(
        initilized_jobs,
        message="--> Moving to phase 3: System Decomposition and Restraint Generation"
    )
    if config.workflow.adaptive_lambda:
        # Post-production adaptive lambda scheduling: round 0 is ordinary production (Phases 3-7).
        # refine_schedule then adds full-length windows wherever adjacent two-state overlap is below
        # min_degree_overlap and re-runs Phases 3-7 with warm resume, so only the new windows and the
        # new energy cells are computed. The Phase-2 endstate is shared by every round.
        round0 = endstate_jobs.addFollowOnJobFn(als_round, 0, updated_config, endstate_jobs.rv())
        refine = round0.addFollowOnJobFn(refine_schedule, 0, round0.rv(), endstate_jobs.rv(), [])
        refine.addFollowOnJobFn(
            initilized_jobs,
            message="🎉 DDM Workflow Complete: production and ALS refinement finished",
        )
        return refine

    # Phase 3: System Decomposition and Restraint Generation (depends on endstate)
    decomposition_jobs = endstate_jobs.addFollowOnJobFn(
        decompose_system_and_generate_restraints,
        endstate_jobs.rv(),
        updated_config
    )
    decomposition_jobs.addFollowOnJobFn(
        initilized_jobs,
        message="--> Moving to phase 4: Intermediate State Simulations"
    )
    # Phase 4 -> Phases 5/6 -> aggregation -> Phase 7
    _, phases56, phase7 = chain_phases_4_to_7(
        decomposition_jobs, endstate_jobs.rv(), updated_config, config
    )
    if phase7 is None:  # md_only
        return phases56

    phase7.addFollowOnJobFn(
        initilized_jobs,
        message="🎉 DDM Workflow Complete: All phases finished successfully!"
    )
    return phase7


def _allocated_gpu_count() -> int:
    """Number of GPUs allocated to this job, from the most reliable signal available
    in the *batch-script* environment.

    On this cluster SLURM_STEP_GPUS / CUDA_VISIBLE_DEVICES are only set inside srun
    steps, not in the batch script, but SLURM_GPUS_ON_NODE (a count) is -- and the
    cgroup still exposes the allocated GPUs to the process. Fall back to nvidia-smi,
    which inside the cgroup lists exactly the allocated devices.
    """
    on_node = os.environ.get("SLURM_GPUS_ON_NODE", "")
    if on_node.strip().isdigit():
        return int(on_node)
    for var in ("CUDA_VISIBLE_DEVICES", "SLURM_STEP_GPUS", "SLURM_JOB_GPUS"):
        ids = [p for p in os.environ.get(var, "").split(",") if p.strip() != ""]
        if ids:
            return len(ids)
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
        return sum(1 for ln in out.stdout.splitlines() if ln.strip().startswith("GPU "))
    except Exception:
        return 0


def _allocated_resources() -> dict:
    """GPUs and CPUs this job was given, for the job monitor's run header ("2 × RTX 5000 Ada · 16 CPUs").

    Returns ``gpus`` (a count, as above), ``gpu_type`` (nvidia-smi's name, e.g. "NVIDIA RTX 5000 Ada
    Generation"; several names joined with " / " if the GPUs differ; None with no GPU or no
    nvidia-smi) and ``cpus`` (Slurm's CPUs on this node, else the cores this process may run on).
    Never raises: the header is only information.
    """
    gpus = _allocated_gpu_count()
    gpu_type = None
    if gpus:
        try:
            import subprocess

            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=30,
            )
            names = dict.fromkeys(ln.strip() for ln in out.stdout.splitlines() if ln.strip())
            gpu_type = " / ".join(names) or None
        except Exception:
            pass  # the count alone still shows
    cpus = None
    for var in ("SLURM_CPUS_ON_NODE", "SLURM_CPUS_PER_TASK"):
        value = os.environ.get(var, "").strip()
        if value.isdigit():
            cpus = int(value)
            break
    if cpus is None:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {"gpus": gpus, "gpu_type": gpu_type, "cpus": cpus}


def _slots_to_visible_devices(acquired, allocated_gpus, windows_per_gpu=1):
    """Map acquired Toil accelerator slots to a ``CUDA_VISIBLE_DEVICES`` string.

    Parameters
    ----------
    acquired : Iterable[int]
        Accelerator slot indices Toil acquired for one job.
    allocated_gpus : list[str]
        Allocated GPU ids, in order.
    windows_per_gpu : int
        Number of consecutive slots that share one device.

    Returns
    -------
    str
        Comma-separated device ids, duplicates removed in order.
    """
    devices = []
    for i in sorted(acquired):
        gpu = allocated_gpus[i // windows_per_gpu]
        if gpu not in devices:
            devices.append(gpu)
    return ",".join(devices)


def _reserve_cores_for_gpu_slots(max_cores, n_slots):
    """Lower the Toil core pool by one core per GPU slot.

    Parameters
    ----------
    max_cores : Optional[int]
        ``options.maxCores``; None or ``sys.maxsize`` means unset.
    n_slots : int
        Number of advertised GPU slots.

    Returns
    -------
    int
        Cores left for CPU jobs.

    Raises
    ------
    ValueError
        If fewer than one core would remain.
    """
    import sys

    if max_cores is None or max_cores >= sys.maxsize:
        slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK", "")
        if slurm_cpus.strip().isdigit():
            max_cores = int(slurm_cpus)
        elif hasattr(os, "sched_getaffinity"):
            max_cores = len(os.sched_getaffinity(0))
        else:
            max_cores = os.cpu_count() or 1
    remaining = int(max_cores) - n_slots
    if remaining < 1:
        raise ValueError(
            f"[GPU] {n_slots} GPU window slots need one core each, but only {max_cores} "
            "core(s) are available; lower windows_per_gpu or request more CPUs."
        )
    return remaining


def _mps_daemon_running():
    """Return True if the CUDA MPS control daemon is reachable."""
    import subprocess

    try:
        if subprocess.run(["pgrep", "-x", "nvidia-cuda-mps-control"],
                          capture_output=True, timeout=10).returncode == 0:
            return True
    except Exception:
        pass
    try:
        out = subprocess.run(["nvidia-cuda-mps-control"], input="get_server_list\n",
                             capture_output=True, text=True, timeout=10)
        return out.returncode == 0
    except Exception:
        return False


def _confine_single_machine_to_allocated_gpus(options, windows_per_gpu=1):
    """Place ``windows_per_gpu`` GPU MD windows per Slurm-allocated GPU under Toil's single_machine batch system.

    When this workflow runs ``single_machine`` inside one Slurm allocation
    (``--gres=gpu:N``), three behaviours in Toil 8.2.0 (still present in 9.5.0,
    verified against the installed source) break GPU isolation, so every
    ``pmemd.cuda`` window lands on the first GPU while the others idle:

      1. ``toil/worker.py`` restores the leader's pickled ``os.environ`` onto each
         worker and ``CUDA_VISIBLE_DEVICES`` is not in its ``env_reject`` set, so
         the allocation-wide value the leader inherited from Slurm (e.g. ``"0,1"``)
         overwrites the per-job pin the batch system set on the worker -- Amber
         then defaults to device 0 for every window.
      2. ``toil.lib.accelerators.get_individual_local_accelerators`` counts *all*
         physical GPUs via ``nvidia-smi`` (ignores the allocation), so Toil would
         place windows on GPUs we were never granted.
      3. ``get_restrictive_environment_for_local_accelerators`` writes the bare
         acquired slot index rather than the real allocated GPU id.

    We correct all three at the leader, before the batch system is built, so Toil
    keeps global ownership of GPU assignment.  (A per-runner round-robin would
    double-book GPU 0 across concurrently-running runners -- see runner.py.)

    Returns the number of advertised GPU slots, 0 when nothing was confined.
    """
    if getattr(options, "batchSystem", None) not in (None, "single_machine"):
        # Other batch systems (e.g. slurm) submit each job separately and let the
        # scheduler pin GPUs per sub-job; this single-allocation fix-up is moot.
        return 0

    # GPUs this process may use, in ITS OWN namespace. Under cgroup-constrained
    # Slurm (this cluster) the allocated GPUs are exposed to the process as logical
    # ids 0..N-1. If CUDA_VISIBLE_DEVICES is present (batch scripts that get it, or
    # srun steps) use it directly; otherwise fall back to the GPU *count* and use
    # logical ids 0..N-1 -- this is what makes it work when the batch script has no
    # SLURM_*_GPUS/CVD set (those are only set per srun step on this cluster).
    cvd_ids = [p for p in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
               if p.strip().isdigit()]
    if cvd_ids:
        allocated_gpus = cvd_ids
        _src = "CUDA_VISIBLE_DEVICES"
    else:
        allocated_gpus = [str(i) for i in range(_allocated_gpu_count())]
        _src = "count->logical"
    # print() (not logger): this runs before Toil configures logging, so INFO would
    # be swallowed. This always lands in the job's stdout (.out).
    print(
        "[GPU] allocation detect: "
        f"SLURM_STEP_GPUS={os.environ.get('SLURM_STEP_GPUS')!r} "
        f"SLURM_JOB_GPUS={os.environ.get('SLURM_JOB_GPUS')!r} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} "
        f"SLURM_GPUS_ON_NODE={os.environ.get('SLURM_GPUS_ON_NODE')!r} "
        f"-> allocated_gpus={allocated_gpus!r} (via {_src})",
        flush=True,
    )
    if not allocated_gpus:
        print(
            "[GPU] WARNING: no GPUs detected -> single_machine GPU pinning DISABLED; "
            "pmemd.cuda will fail with 'no CUDA-capable device'. Check the job's "
            "'#SBATCH --gres=gpu:N'.",
            flush=True,
        )
        return 0

    import toil.batchSystems.singleMachine as single_machine

    # (1) Keep the allocation-wide pin out of environment.pickle so it cannot
    #     clobber each worker's per-job CUDA_VISIBLE_DEVICES.
    for _var in (
        "CUDA_VISIBLE_DEVICES",
        "SINGULARITYENV_CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    ):
        os.environ.pop(_var, None)

    # (2) Advertise windows_per_gpu slots per allocated GPU.
    n_slots = len(allocated_gpus) * windows_per_gpu

    def _allocated_accelerators():
        return [
            {"kind": "gpu", "brand": "nvidia", "api": "cuda", "count": 1}
            for _ in range(n_slots)
        ]

    # (3) Translate Toil's acquired slots back to the real allocated GPU ids.
    #     Safe because Toil's accelerator slot space is range(n_slots)
    #     -- it acquires from the same list advertised in _allocated_accelerators.
    def _restrictive_environment(acquired):
        try:
            gpu_list = _slots_to_visible_devices(acquired, allocated_gpus, windows_per_gpu)
        except (IndexError, TypeError):
            # Unreachable under the invariant above; warn loudly rather than
            # silently emitting raw indices (which would re-introduce the GPU-0
            # double-booking this patch exists to fix).
            logger.warning(
                "[GPU] unexpected accelerator slots %r for allocation %r; "
                "using raw indices",
                acquired,
                allocated_gpus,
            )
            gpu_list = ",".join(str(i) for i in acquired)
        return {
            "CUDA_VISIBLE_DEVICES": gpu_list,
            "SINGULARITYENV_CUDA_VISIBLE_DEVICES": gpu_list,
        }

    single_machine.get_individual_local_accelerators = _allocated_accelerators
    single_machine.get_restrictive_environment_for_local_accelerators = (
        _restrictive_environment
    )

    print(
        f"[GPU] Toil single_machine confined to {len(allocated_gpus)} allocated GPU(s): "
        f"{','.join(allocated_gpus)} ({windows_per_gpu} window(s) per GPU, {n_slots} slot(s))",
        flush=True,
    )
    return n_slots


def main():
    parser = Job.Runner.getDefaultArgumentParser()
    parser.add_argument(
        "--config_file",
        nargs="*",
        type=str,
        required=True,
        help="configuartion file with input parameters",
    )
    parser.add_argument(
        "--ignore_receptor",
        action="store_true",
        help=" Receptor MD caluculations with not be performed.",
    )
    options = parser.parse_args()
    options.clean = "onSuccess"
    # INFO is what carries the per-job [TIMING] records into the leader log that
    # timing_report.py parses; without it the timing breakdown is empty.
    options.logLevel = "INFO"
    config_file = options.config_file[0]
    ignore_receptor = options.ignore_receptor

    start = time.perf_counter()
    try:
        with open(config_file) as f:
            config_file = yaml.safe_load(f)
    except yaml.YAMLError as e:
        print(e)

    # setup configuration dataclass
    logger.info(f'[CONFIG] Loading in config')
    config = Config.from_config(config_file)
    logger.info(f'[CONFIG] Finished loading in config')

    # create top level directory to write output files
    if not os.path.exists(config.system_settings.top_directory_path):
        os.makedirs(config.system_settings.top_directory_path)

    complex_name = re.sub(
        r"\..*",
        "",
        os.path.basename(
            config_file["endstate_parameter_files"]["complex_parameter_filename"]
        ),
    )
    # create unique workflow log file
    job_number = 1
    while os.path.exists(
        f"{config.system_settings.top_directory_path}/{complex_name}_job_{job_number:03}.txt"
    ):
        job_number += 1
    Path(
        f"{config.system_settings.top_directory_path}/{complex_name}_job_{job_number:03}.txt"
    ).touch()

    options.logFile = f"{config.system_settings.top_directory_path}/{complex_name}_job_{job_number:03}.txt"
    # Toil's message bus (every job issued, finished, or given up on) next to the log, for the job
    # monitor. Toil's default is a temp file on the compute node, which the login node can't read.
    if getattr(options, "write_messages", None) is None:
        options.write_messages = (
            f"{config.system_settings.top_directory_path}/{complex_name}_job_{job_number:03}.bus"
        )
    # Status events for the job monitor; Toil workers inherit the path through the environment.
    status.configure(
        f"{config.system_settings.top_directory_path}/{complex_name}_job_{job_number:03}.status"
    )
    status.emit(
        "run_start",
        complex=complex_name,
        attempt=job_number,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        log_file=options.logFile,
        restart=bool(options.restart),
        md_only=config.workflow.md_only,
        post_analysis_only=config.workflow.post_analysis_only,
        adaptive_lambda=config.workflow.adaptive_lambda,
        endstate_method=config.endstate_method.endstate_method_type,
        endstate_label=config.endstate_method.endstate_state_label,
        # What the restraint-ladder values mean, so the monitor can label them: "force" -> 2^p spring
        # constants, "rmsd" -> RMSD tolerances r3 in Angstrom (the same test matrix_order uses).
        restraint_coordinate="rmsd" if config.intermediate_args.rmsd_mode else "force",
        # Below this the monitor flags two neighbouring windows as weak overlap: the run's own ALS
        # threshold, on the two-state scale min(O_ab, O_ba) (see als_refine.py).
        min_degree_overlap=config.intermediate_args.min_degree_overlap,
        # GPUs and CPUs this job was given, for the monitor's run header: gpus, gpu_type, cpus.
        **_allocated_resources(),
    )
    # How to open the job monitor from a laptop (see implicit_solvent_ddm/monitor.py).
    port = 8000 + os.getuid() % 1000
    host = os.environ.get("SLURM_SUBMIT_HOST") or socket.gethostname()
    repo = Path(__file__).resolve().parents[1]
    hint = (
        "[MONITOR] On your laptop run:\n"
        # -t: closing ssh (or Ctrl-C) then stops the monitor instead of leaving it on the port.
        f"  ssh -t -L {port}:localhost:{port} {os.environ.get('USER', '<user>')}@{host} "
        f"env PYTHONPATH={repo} {sys.executable} -m implicit_solvent_ddm.monitor "
        f"{config.system_settings.top_directory_path} --port {port}\n"
        f"then open http://localhost:{port} (use your own ssh alias if {host} is cluster-internal)"
    )
    print(hint, flush=True)
    logger.info(hint)
    # Pin windows_per_gpu GPU windows per Slurm-allocated GPU and stop the leader environment
    # from clobbering each worker's per-job GPU assignment (Toil single_machine).
    windows_per_gpu = config.system_settings.windows_per_gpu
    if windows_per_gpu > 1 and getattr(options, "batchSystem", None) not in (None, "single_machine"):
        print(
            f"[GPU] WARNING: windows_per_gpu={windows_per_gpu} only applies to single_machine; "
            "using 1.",
            flush=True,
        )
        windows_per_gpu = config.system_settings.windows_per_gpu = 1
    n_slots = _confine_single_machine_to_allocated_gpus(options, windows_per_gpu)
    if windows_per_gpu > 1 and n_slots:
        # GPU windows request 0 cores, so keep one core per slot out of the CPU pool.
        options.maxCores = _reserve_cores_for_gpu_slots(getattr(options, "maxCores", None), n_slots)
        print(f"[GPU] maxCores lowered to {options.maxCores} for {n_slots} GPU slot(s)", flush=True)
        if not _mps_daemon_running():
            print(
                "[GPU] WARNING: CUDA MPS daemon not found. Packed windows will time-slice and run "
                f"~{windows_per_gpu}x slower with no throughput gain. Start it with "
                "'nvidia-cuda-mps-control -d'.",
                flush=True,
            )
    # setup toil workflow; recording_run() writes run_end and must come after Toil (see status.py)
    with Toil(options) as toil, status.recording_run():
        config.workflow.ignore_receptor_endstate = ignore_receptor

        # log the performance time
        file_handler = logging.FileHandler(
            os.path.join(
                config.system_settings.top_directory_path,
                f"{complex_name}_{job_number}_workflow_performance.log",
            ),
            mode="w",
        )
        formatter = logging.Formatter(
            "%(asctime)s~%(levelname)s~%(message)s~module:%(module)s"
        )
        file_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.setLevel(logging.DEBUG)

        if not toil.options.restart:
            config.endstate_files.toil_import_parameters(toil=toil)
            config.intermediate_args.toil_import_user_mdin(toil=toil)
            # if the user doesn't provide there own endstate simulation
            if config.endstate_method.endstate_method_type != 0:
                # import files for remd
                if config.endstate_method.endstate_method_type == "remd":
                    config.endstate_method.remd_args.toil_import_replica_mdin(toil=toil)
                # import files for basic MD
                else:
                    config.endstate_method.basic_md_args.toil_import_basic_mdin(
                        toil=toil
                    )

            if config.intermediate_args.guest_restraint_files is not None:
                config.intermediate_args.toil_import_user_restraints(toil=toil)

            config.inputs["min_mdin"] = str(
                toil.import_file(
                    "file://"
                    + os.path.abspath(
                        os.path.dirname(os.path.realpath(__file__))
                        + "/templates/min.mdin"
                    )
                )
            )
            logger.info(f"config.endstate_files.complex_parameter_filename: {config.endstate_files.complex_parameter_filename}")
            update_config = toil.start(Job.wrapJobFn(ddm_workflow, config))
            logger.info(
                f" Total workflow time: {time.perf_counter() - start} seconds\n"
            )

        else:
            toil.restart()


if __name__ == "__main__":
    main()
