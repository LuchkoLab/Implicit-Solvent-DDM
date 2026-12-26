"""
Dataclass to make life a little easier, which defines config properties, sub-properties, and types in a config.py file.
Using a dataclass rather a dictionary ensures all key values pairs are read in (YAML config) before initiating the workflow.
"""
import logging
import os
import random
import re
import shutil
import string
import tempfile
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type, Union
from pathlib import Path

import numpy as np
import parmed as pmd
import pytraj as pt
import yaml
from toil.common import FileID, Toil
from toil.job import Job

WORKDIR = os.getcwd()

logger = logging.getLogger(__name__)


@dataclass
class Workflow:
    """
    Defines the configuration for a modular computational workflow.

    Each boolean attribute represents whether a particular step or behavior
    in the workflow is enabled. This class can be initialized directly or
    constructed from a configuration dictionary using `from_config()`.
    """
    setup_workflow: bool = True
    consolidate_output: bool = True
    run_endstate_method: bool = True
    gb_extdiel_windows: bool = True
    end_state_postprocess: bool = True
    add_ligand_conformational_restraints: bool = True
    remove_GB_solvent_ligand: bool = True
    remove_ligand_charges: bool = True
    add_receptor_conformational_restraints: bool = True
    remove_GB_solvent_receptor: bool = True
    ignore_receptor_endstate: bool = False
    complex_ligand_exclusions: bool = True
    complex_turn_off_exclusions: bool = True
    complex_turn_on_ligand_charges: bool = True
    complex_turn_on_GB_enviroment: bool = True
    complex_remove_restraint: bool = True
    run_post_analysis: bool = True
    plot_overlap_matrix: bool = False 
    post_analysis_only: bool = False
    md_only: bool = False  # Run intermediate MD only -- no imin=5 scoring, no MBAR. Resume with it off against the same output_directory_name to score without re-running MD. Needs ignore_unique_naming: True.
    adaptive_lambda: bool = False  # ALS: after production, add windows where adjacent two-state overlap < min_degree_overlap, re-score and repeat (als_* knobs). Default off = static schedule
    vina_dock: bool = False
    restart: bool = False
    debug: bool = False

    @classmethod
    def from_config(cls: Type["Workflow"], obj: dict):
        """
        Create a Workflow instance from a configuration dictionary.

        Expects the dictionary to have a 'workflow_jobs' key containing a
        sub-dictionary with workflow configuration flags.

        Args:
            obj (dict): Configuration dictionary, typically parsed from a YAML or JSON file.

        Returns:
            Workflow: An instance configured according to the input.
        """
        if "workflow_jobs" in obj.keys():
            return cls(**obj["workflow_jobs"])
        else:
            return cls()


@dataclass
class NumberOfCoresPerSystem:
    """Number of cores specified for respected
    host, guest and complex simulation.
    User can specify the number of cores required to
    run each system simulation.

    Attributes:
    -----------
    complex_ncores: int
        Number of processors to be used for a single complex intermediate molecular dynamics simulation.
    ligand_ncores: int
        Number of processors to be used for a single ligand intermediate molecular dynamics simulation.
    receptor_ncores: int
        Number of processors to be used for a single receptor intermediate molecular dynamics simulation.
    """

    complex_ncores: int
    ligand_ncores: int
    receptor_ncores: int

    @classmethod
    def from_config(cls: Type["NumberOfCoresPerSystem"], obj: dict):
        return cls(
            complex_ncores=obj["complex_ncores"],
            ligand_ncores=obj["ligand_ncores"],
            receptor_ncores=obj["receptor_ncores"],
        )


@dataclass
class SystemSettings:
    """
    SystemSettings defines system-level parameters for MD simulations.

    This includes runtime settings for hardware (e.g., CPU vs GPU),
    SLURM-based scheduling, executable selection, and resource requirements.

    Attributes
    ----------
    mpi_command : str
        MPI command for parallel execution (e.g., 'srun').
    working_directory : str
        Path to the main working directory.
    cache_directory_output : str
        Path for storing cached output files.
    executable : str
        AMBER executable to use (e.g., 'sander', 'pmemd').
    output_directory_name : str
        Directory name for MD output files.
    CUDA : bool
        If True, run using GPU resources.
    num_accelerators : int
        Number of GPUs to request *per simulation job* (per alchemical window) —
        NOT the size of the GPU pool. This should be 1: AMBER's pmemd.cuda runs a
        single simulation on a single GPU, and Toil schedules at most one such job
        per available GPU, giving one window per GPU. The total number of GPUs is
        auto-detected by Toil's batch system and is not set here. Defaults to 1
        when CUDA is True and this is left at 0; values > 1 are clamped to 1.
    mbar_accelerators : int
        Number of GPUs to request *per MBAR / free-energy analysis job*. Defaults
        to 0 because pymbar runs on CPU; this keeps the post-processing/MBAR phase
        GPU-free so it can run in a CPU-only allocation (allowing the GPUs to be
        released back to the scheduler during the analysis tail). Set to 1 only
        once MBAR is JAX/GPU-accelerated. Values > 1 are clamped to 1.
    remd_executable : Optional[str]
        AMBER executable for the REMD endstate legs only, when it must differ from
        ``executable``. REMD needs an MPI build (``-ng``) and many AMBER installs ship
        ``pmemd.cuda`` without ``pmemd.cuda.MPI``; set this to ``pmemd.MPI`` (with
        ``remd_accelerators: 0``) to run the replica ladder on CPU while the alchemical
        windows stay on GPU. Defaults to None, i.e. derive it from ``executable``.
    remd_accelerators : int
        Number of GPUs to request *per REMD job*. Unlike ``num_accelerators`` this is NOT
        clamped: one REMD job runs all ``ngroups`` replicas at once, so it legitimately needs
        many devices. AMBER binds one GPU per MPI rank, so the natural value is
        ``len(temperatures)``; a smaller value means replicas share devices, which requires
        CUDA MPS (``nvidia-cuda-mps-control -d``) to run concurrently rather than serialize.
        Defaults to 0, which requests no GPU and preserves the behaviour of configs written
        before this option existed.
    windows_per_gpu : int
        Number of GPU MD windows packed onto each allocated device under the
        ``single_machine`` batch system. Values above 1 need the CUDA MPS daemon on the
        node; without it the windows time-slice and gain nothing. Each packed window
        holds about one CPU core, so that many cores are kept out of the CPU job pool.
        Defaults to 1, one window per GPU.
    memory : Optional[Union[int, str]]
        Memory required for job (e.g., '5G').
    disk : Optional[Union[int, str]]
        Disk space required for job (e.g., '5G').
    keep_post_analysis_mdout : bool
        Keep each post-analysis ``imin=5`` mdout after it has been parsed into
        ``simulation_mdout.parquet.gzip``. Defaults to False: the text is ~12x the parquet
        and nothing downstream reads it. Set True when debugging a post-analysis crash.
    """

    mpi_command: str = field(default=None)
    working_directory: str = WORKDIR
    cache_directory_output: str = WORKDIR
    executable: str = "sander"
    remd_executable: Optional[str] = field(default=None)
    output_directory_name: str = "mdgb"
    CUDA: bool = field(default=False)
    num_accelerators: int = field(default=0)
    mbar_accelerators: int = field(default=0)
    remd_accelerators: int = field(default=0)
    windows_per_gpu: int = field(default=1)
    memory: Optional[Union[int, str]] = field(default="5G")
    disk: Optional[Union[int, str]] = field(default="5G")
    export_intermediate_files: bool = field(default=True)
    # When False, intermediate MD / post-analysis outputs are kept ONLY in the Toil
    # jobStore and never exported to the (network) output_dir. Data flows between
    # phases via Toil promises instead of the filesystem: MD jobs return their
    # trajectory FileID, post-analysis consumes it as inptraj, and create_mdout_dataframe
    # reads the mdout from the jobStore. Only final results are written. Used to measure
    # workflow timing with the network read/write cost removed.
    keep_post_analysis_mdout: bool = field(default=False)
    # When False (the default) each post-analysis imin=5 mdout is deleted as soon as
    # create_mdout_dataframe has parsed it into simulation_mdout.parquet.gzip. Nothing
    # downstream reads the mdout -- warm resume (_read_cached_cell), MBAR and the ALS
    # rounds all load the parquet -- and sander prints a 20-line FINAL RESULTS block per
    # frame, so a 10k-frame re-score spends ~7.4 MB of text on 10k numbers the parquet
    # holds in ~0.6 MB. Across an N^2 MBAR cross-evaluation that is ~85% of a run's disk.
    # Set True to keep the text for debugging a post-analysis crash.


    def __post_init__(self):
        self.working_directory = os.path.abspath(self.working_directory)
        self.cache_directory_output = os.path.abspath(self.cache_directory_output)
        if self.CUDA and self.num_accelerators == 0:
            # Request one GPU per simulation job; Toil pins each window to a
            # distinct device and auto-detects how many GPUs are available.
            self.num_accelerators = 1
        elif self.CUDA and self.num_accelerators > 1:
            # num_accelerators is a PER-JOB request, not the GPU pool size.
            # Reserving several GPUs for a single window re-introduces the
            # oversubscription bottleneck (pmemd.cuda uses one GPU per
            # simulation), so clamp it to one device per window.
            logger.warning(
                "system_settings.num_accelerators=%d requests that many GPUs per "
                "alchemical window, but pmemd.cuda uses one GPU per simulation. "
                "Clamping to 1; Toil auto-detects the total number of GPUs.",
                self.num_accelerators,
            )
            self.num_accelerators = 1

        if self.mbar_accelerators > 1:
            # MBAR/free-energy estimation is a single analysis job and never needs
            # more than one GPU; clamp so a stray value can't reserve several.
            logger.warning(
                "system_settings.mbar_accelerators=%d requests that many GPUs for "
                "a single MBAR job; clamping to 1.",
                self.mbar_accelerators,
            )
            self.mbar_accelerators = 1

        if not isinstance(self.windows_per_gpu, int) or self.windows_per_gpu < 1:
            raise ValueError(
                f"system_settings.windows_per_gpu must be an integer >= 1, got {self.windows_per_gpu!r}"
            )

    @property
    def top_directory_path(self):
        return os.path.join(self.working_directory, self.output_directory_name)

    @classmethod
    def from_config(cls: Type["SystemSettings"], obj: dict):
        return cls(**obj)


@dataclass
class ParameterFiles:
    """
    Stores and manages AMBER parameter and coordinate file paths for MD simulations.

    Includes support for optional ligand and receptor input files, and handles temporary
    coordinate file generation and naming enforcement if requested.
    """
    # Required
    complex_parameter_filename: Union[str, FileID]
    complex_coordinate_filename: Union[str, FileID]

    # Optional components
    ligand_parameter_filename: Optional[Union[str, FileID]] = field(default=None)
    ligand_coordinate_filename: Optional[Union[str, FileID]] = field(default=None)
    receptor_parameter_filename: Optional[Union[str, FileID]] = field(default=None)
    receptor_coordinate_filename: Optional[Union[str, FileID]] = field(default=None)

    # Internal: Generated coordinates
    complex_initial_coordinate: Optional[Union[str, FileID]] = field(default=None)
    ligand_initial_coordinate: Optional[Union[str, FileID]] = field(default=None)
    receptor_initial_coordinate: Optional[Union[str, FileID]] = field(default=None)
    # Set by Config when intermediate_states_arguments.restraint_reference is a file
    restraint_reference_coordinate: Optional[Union[str, FileID]] = field(default=None)
    # Endstate trajectories to reuse when workflow_jobs.run_endstate_method is False and the endstate
    # method is not 0 (refining a finished run): the endstate keeps its method's label, so the
    # endstate cells already scored are reused, while *_coordinate_filename stays the run's starting
    # structure (it seeds the flat-bottom and the endstate column's -c).
    complex_endstate_trajectory: Optional[Union[str, FileID]] = field(default=None)
    ligand_endstate_trajectory: Optional[Union[str, FileID]] = field(default=None)

    # Misc
    ignore_unique_naming: bool = False

    def __post_init__(self):
        """
        Initialize a temporary directory for writing coordinate files.
        File loading and structure validation should be done separately,
        not at initialization.
        """
        self.tempdir = tempfile.TemporaryDirectory()
        # check complex is a valid structure
        complex_traj = pt.iterload(
            self.complex_coordinate_filename, self.complex_parameter_filename
        )
        pt.check_structure(traj=complex_traj)


    @classmethod
    def from_config(cls: Type["ParameterFiles"], obj: dict)->"ParameterFiles":
        """
        Instantiate a ParameterFiles object from a configuration dictionary.

        Parameters
        ----------
        obj : dict
            Dictionary with keys matching the attributes of ParameterFiles.

        Returns
        -------
        ParameterFiles
            A fully initialized instance of the class.
        """
        return cls(**obj)

    def set_receptor_initial_coordinate(self) -> Optional[str]:
        """
        Extract frame 0 of the receptor endstate trajectory into a single-frame restart.

        A reused receptor ensemble is multi-frame, which sander cannot parse as a ``-c``
        inpcrd, so give the post-processing leg its own starting coordinate and leave
        ``receptor_coordinate_filename`` free to stay the ``-y`` ensemble.

        Returns
        -------
        str or None
            Path to the restart, the existing value when one was set in the config file, or
            None when there is no receptor pair to extract from.
        """
        if self.receptor_initial_coordinate is not None:
            return self.receptor_initial_coordinate

        if not (self.receptor_coordinate_filename and self.receptor_parameter_filename):
            return None

        traj = pt.iterload(
            str(self.receptor_coordinate_filename),
            str(self.receptor_parameter_filename),
        )
        basename = re.sub(r"\..*", "", Path(str(self.receptor_coordinate_filename)).name)
        output_path = Path(self.tempdir.name) / f"{basename}_.ncrst"
        pt.write_traj(str(output_path), traj, frame_indices=[0])
        self.receptor_initial_coordinate = str(output_path.with_suffix(".ncrst.1"))
        return self.receptor_initial_coordinate

    def get_inital_coordinate(self):
        """
        Extract and write the first frame from complex, receptor, and ligand trajectories
        into coordinate files in a temporary directory.

        Sets the corresponding *_initial_coordinate attributes to the written paths.
        """
        def _get_basename(filename):
            return re.sub(r"\..*", "", Path(str(filename)).name)
        
        def _write_initial_frame(traj, basename, suffix=""):
            output_path = Path(self.tempdir.name) / f"{basename}{suffix}.ncrst"
            pt.write_traj(str(output_path), traj, frame_indices=[0])
            return str(output_path.with_suffix(".ncrst.1"))
        
        # Complex is required
        complex_traj = pt.iterload(str(self.complex_coordinate_filename), str(self.complex_parameter_filename))
        base_complex = _get_basename(self.complex_coordinate_filename)
        self.complex_initial_coordinate = _write_initial_frame(complex_traj, base_complex)


        # Receptor (optional). Guarded so a path set in the config file survives.
        self.set_receptor_initial_coordinate()


        # Ligand (optional)
        if self.ligand_coordinate_filename and self.ligand_parameter_filename:
            ligand_traj = pt.iterload(str(self.ligand_coordinate_filename), str(self.ligand_parameter_filename))
            base_ligand = _get_basename(self.ligand_coordinate_filename)
            self.ligand_initial_coordinate = _write_initial_frame(ligand_traj, base_ligand, "_")
      


    def _create_unique_fileID(self):
        """
        Generates unique 3-letter ASCII suffixes for ligand and receptor parameter filenames.

        Copies original files into the temporary directory with modified names to avoid collisions,
        and updates the internal parameter filenames to point to the new files.
        """
        def get_basename(path):
            return re.sub(r"\..*", "", Path(str(path)).name)

        unique_id = ''.join(random.choices(string.ascii_letters, k=3))

        if self.ligand_parameter_filename:
            ligand_base = get_basename(self.ligand_parameter_filename)
            ligand_path = Path(self.tempdir.name) / f"{ligand_base}_{unique_id}.parm7"
            shutil.copyfile(str(self.ligand_parameter_filename), ligand_path)
            self.ligand_parameter_filename = str(ligand_path)

        if self.receptor_parameter_filename:
            receptor_base = get_basename(self.receptor_parameter_filename)
            ligand_base = get_basename(self.ligand_parameter_filename) if self.ligand_parameter_filename else "LIG"
            receptor_path = Path(self.tempdir.name) / f"{receptor_base}-{ligand_base}_{unique_id}.parm7"
            shutil.copyfile(str(self.receptor_parameter_filename), receptor_path)
            self.receptor_parameter_filename = str(receptor_path)

    def toil_import_parameters(self, toil:Toil)->None:
        """
        Imports all parameter and coordinate files into the Toil job store and updates
        internal attributes with their corresponding FileStore IDs.
        """
        def import_if_not_none(attr: str):
            value = getattr(self, attr)
            if value is not None:
                file_path = Path(value).resolve()
                imported = toil.import_file(f"file://{file_path}")
                setattr(self, attr, str(imported))

        file_attributes = [
            "complex_parameter_filename",
            "complex_coordinate_filename",
            "ligand_parameter_filename",
            "ligand_coordinate_filename",
            "receptor_parameter_filename",
            "receptor_coordinate_filename",
            "complex_initial_coordinate",
            "ligand_initial_coordinate",
            "receptor_initial_coordinate",
            "restraint_reference_coordinate",
            "complex_endstate_trajectory",
            "ligand_endstate_trajectory",
        ]

        for attr in file_attributes:
            import_if_not_none(attr)


@dataclass
class AmberMasks:
    """AMBER masks to denote receptor/host and guest atoms

    Attributes:
    -----------
    receptor_mask: str
        Amber mask syntax to select receptor atoms
    ligand_mask: str
        Amber mask syntax to select ligand atoms
    """

    receptor_mask: str
    ligand_mask: str

    @classmethod
    def from_config(cls: Type["AmberMasks"], obj: dict):
        return cls(receptor_mask=obj["receptor_mask"], ligand_mask=obj["ligand_mask"])


@dataclass
class REMD:
    """
    Parameters for running Replica Exchange Molecular Dynamics (REMD).

    Attributes
    ----------
    remd_template_mdin : str or FileID
        Path to the REMD input template.
    equil_template_mdin : str or FileID
        Path to the equilibration input template used prior to REMD.
    temperatures : list of int
        List of replica temperatures for REMD.
    ngroups : int
        Number of replica groups (set automatically from `temperatures`).
    nthreads_complex : int
        Threads per group for complex simulations.
    nthreads_receptor : int
        Threads per group for receptor/host simulations.
    nthreads_ligand : int
        Threads per group for ligand/guest simulations.
    """
    method_type: str 
    remd_template_mdin: Union[FileID, str] = "remd.template"
    equil_template_mdin: Union[FileID, str] = "equil.template"
    temperatures: List[int] = field(default_factory=list)
    ngroups: int = field(init=False)
    nthreads_complex: int = 0
    nthreads_receptor: int = 0
    nthreads_ligand: int = 0

    def __post_init__(self):
        # Automatically determine number of groups from the temperature list
        self.ngroups = len(self.temperatures)
        if self.method_type == "remd":
            self._mdin_sanity_check()

    @classmethod
    def from_config(cls: Type["REMD"], obj: dict, method_type: str):
        return cls(
            remd_template_mdin=obj["endstate_arguments"]["remd_template_mdin"],
            equil_template_mdin=obj["endstate_arguments"]["equilibrate_mdin_template"],
            temperatures=obj["endstate_arguments"]["temperatures"],
            nthreads_complex=obj["endstate_arguments"]["nthreads_complex"],
            nthreads_receptor=obj["endstate_arguments"]["nthreads_receptor"],
            nthreads_ligand=obj["endstate_arguments"]["nthreads_ligand"],
            method_type=method_type
        )



    def _mdin_sanity_check(self):
        """
        Ensures REMD and equilibration MDIN templates exist
        and contain the required placeholders: $temp and $restraint.

        Raises
        ------
        FileNotFoundError
            If a required MDIN template file is missing or invalid.
        RuntimeError
            If required placeholders are missing in the MDIN templates.
        """
        required_keys = ["$temp", "$restraint"]

        mdin_paths = {
            "REMD template": self.remd_template_mdin,
            "Equilibration template": self.equil_template_mdin,
        }

        for label, mdin_path in mdin_paths.items():
            if not os.path.isfile(mdin_path):
                raise FileNotFoundError(f"{label} file does not exist or is not a valid file: {mdin_path}")

            with open(mdin_path, 'r') as f:
                contents = f.read()

            for key in required_keys:
                if key not in contents:
                    raise RuntimeError(
                        f"\nMissing required key `{key}` in {label}: {mdin_path}\n"
                        f"Please include a line such as `temperature={key}` or `restraint={key}` "
                        f"so the workflow can dynamically insert the correct values."
                    )

    def toil_import_replica_mdin(self, toil: "Toil") -> None:
        """
        Imports the REMD and equilibration template MDIN files into the Toil job store.

        Updates internal attributes with the corresponding FileStore IDs.
        """
        def import_template(path: Union[str, FileID]) -> str:
            return str(toil.import_file(f"file://{Path(path).resolve()}"))

        self.remd_template_mdin = import_template(self.remd_template_mdin)
        self.equil_template_mdin = import_template(self.equil_template_mdin)



@dataclass
class BasicMD:
    """
    Parameters to run a basic Molecular Dynamics (MD) simulation.

    Attributes
    ----------
    md_template_mdin : str or FileID
        Path to the MD input template.
    """

    method_type: str #
    md_template_mdin: Union[FileID, str] = "md.template"
   
    def __post_init__(self):
        if self.method_type == "basic_md":
            self._mdin_sanity_check()

    @classmethod
    def from_config(cls: Type["BasicMD"], obj: dict, method_type: str) -> "BasicMD":
        """
        Instantiate BasicMD from a configuration dictionary.

        Parameters
        ----------
        obj : dict
            Configuration dictionary with nested "endstate_arguments" key.

        Returns
        -------
        BasicMD
            A populated instance of the class.
        """
        return cls(
            md_template_mdin=obj["endstate_arguments"]["md_template_mdin"],
            method_type=method_type
        )

    def _mdin_sanity_check(self):
        """
        Validates that the MDIN template contains the $restraint placeholder.

        Raises
        ------
        RuntimeError
            If `$restraint` is not found in the template file.
        """
        mdin_path = Path(self.md_template_mdin)

        if not mdin_path.is_file():
            raise FileNotFoundError(f"MDIN template not found: {mdin_path}")

        contents = mdin_path.read_text()

        if "$restraint" not in contents:
            raise RuntimeError(
                f"\nMissing '$restraint' placeholder in MDIN template: {mdin_path}\n"
                f"Please include a line such as 'restraint=$restraint' "
                f"so the workflow can dynamically insert the restraint file."
            )

    def toil_import_basic_mdin(self, toil: "Toil") -> None:
        """
        Imports the MD template input file into the Toil job store.

        Updates the internal `md_template_mdin` attribute with the FileStore ID.
        """
        self.md_template_mdin = toil.import_file(
            f"file://{Path(self.md_template_mdin).resolve()}"
        )
@dataclass
class FlatBottomRestraints:
    """
    Parameters for flat-bottom distance restraints between receptor and ligand atoms.

    Attributes
    ----------
    flat_bottom_width : float
        Distance (r0) at which the harmonic restraint begins.
        Default is 5.0 Å.
    harmonic_distance : float
        Upper bound (r4) for the restraint with linear forces beyond this distance.
        Default is 10.0 Å.
    spring_constant : float
        Force constant K in kJ/mol·nm². Default is 1.0.
    pocket_radius : float
        Contact distance defining the binding site the receptor group is anchored on.
        Default is 8.0 Å, matching `IntermediateStateArgs.pose_pocket_radius` so the
        restraint and the pose clustering agree on what "the pocket" is.
    restrained_receptor_atoms : list of int or str, optional
        Receptor side of the restraint, as 0-based atom indices or an AMBER mask.
        Resolved by `Config._check_missing_flatbottom_parameters` when left None.
    restrained_ligand_atoms : list of int or str, optional
        Ligand side, same forms.
    flat_bottom_restraints : dict, optional
        User-defined parameters {r1, r2, r3, r4, rk2, rk3}. If not provided,
        defaults are inferred using `_missing_parameters()`.
    """

    flat_bottom_width: float = 5.0
    harmonic_distance: float = 10.0
    spring_constant: float = 1.0
    pocket_radius: float = 8.0
    restrained_receptor_atoms: Optional[Union[List[int], str]] = None
    restrained_ligand_atoms: Optional[Union[List[int], str]] = None
    flat_bottom_restraints: Optional[
        dict[str, float]
    ] = None  # {r1: 0, r2: 0, r3: 10, r4: 20, rk2: 0.1, rk3: 0.1}

    @classmethod
    def from_config(cls: Type["FlatBottomRestraints"], obj: dict) -> "FlatBottomRestraints":
        """
        Instantiate FlatBottomRestraints from a config dictionary.

        Parameters
        ----------
        obj : dict
            Dictionary containing a "restraints" section.

        Returns
        -------
        FlatBottomRestraints
            Initialized instance with parameters from config or defaults.
        """
        return cls(**obj["restraints"]) if "restraints" in obj else cls()



@dataclass
class EndStateMethod:
    """
    Defines the strategy for simulating endstates: either a long MD simulation or Replica Exchange Molecular Dynamics (REMD).

    Users can choose from the following endstate methods:
    - "basic_md": A single long molecular dynamics simulation.
    - "remd": A replica exchange molecular dynamics (REMD) protocol.
    - 0: A user-defined or fallback mode with minimal setup.

    Attributes
    ----------
    endstate_method_type : str or int
        One of: "remd", "basic_md", or 0 (user-defined).
    remd_args : REMD
        Configuration options specific to REMD (only used if method is "remd").
    basic_md_args : BasicMD
        Configuration options specific to long MD (only used if method is "basic_md").
    flat_bottom : FlatBottomRestraints
        Flat-bottom restraint parameters applied in either method, if used.
    """

    endstate_method_type: Union[str, int]
    remd_args: REMD
    basic_md_args: BasicMD
    flat_bottom: FlatBottomRestraints

    def __post_init__(self):
        valid_options = ["remd", "basic_md", 0]
        if self.endstate_method_type not in valid_options:
            raise NameError(
                f"'{self.endstate_method_type}' is not a valid endstate method. "
                f"Valid options are: {valid_options}"
            )

    # Method -> state label. The endstate row's label is BOTH its post-analysis directory
    # segment and its MBAR index key, so a bare "endstate" let a vanilla-MD parquet satisfy
    # has_post_analysis_data() for a REMD run and the re-score was skipped.
    _STATE_LABELS = {
        "remd": "remd_endstate",
        "basic_md": "vanillaMD_endstate",
        0: "user_provided_endstate",
    }

    @property
    def endstate_state_label(self) -> str:
        """Label for the endstate row, naming the method that produced its trajectory."""
        return self._STATE_LABELS[self.endstate_method_type]

    @classmethod
    def from_config(cls: Type["EndStateMethod"], obj: dict) -> "EndStateMethod":
        """
        Instantiate an EndStateMethod from a configuration dictionary.

        Parameters
        ----------
        obj : dict
            Configuration dictionary containing the endstate method and arguments.

        Returns
        -------
        EndStateMethod
            A populated instance based on the configuration.
        """
        method = obj.get("endstate_method")

        if method == 0:
            return cls(
                endstate_method_type=0,
                remd_args=REMD(method_type=method),
                basic_md_args=BasicMD(method_type=method),
                flat_bottom=FlatBottomRestraints.from_config(obj),
            )

        method = str(method).lower()
        if method == "remd":
            return cls(
                endstate_method_type=method,
                remd_args=REMD.from_config(obj,method_type=method),
                basic_md_args=BasicMD(method_type=method),
                flat_bottom=FlatBottomRestraints.from_config(obj),
            )
        else:
            return cls(
                endstate_method_type=method,
                remd_args=REMD(method_type=method),
                basic_md_args=BasicMD.from_config(obj, method_type=method),
                flat_bottom=FlatBottomRestraints.from_config(obj),
            )


# Knobs of the removed pre-production ALS pilot -> what replaces them (dropped with a warning on load).
_REMOVED_PILOT_KEYS = {
    "pilot_ps": "ALS now adds full-length windows after production",
    "pilot_frames": "ALS now adds full-length windows after production",
    "pilot_nstlim": "ALS now adds full-length windows after production",
    "max_adaptive_iterations": "use als_max_rounds",
    "batch_insertion": "ALS fills every weak gap each round",
    "prune_after_convergence": "ALS only adds windows",
    "prune_margin": "ALS only adds windows",
    "redistribution_mode": "ALS only adds windows",
    "candidate_pool_step": "weak gaps split at their midpoint; set candidate_conformational_pool for explicit values",
    "charge_pool_step": "weak gaps split at their midpoint; set candidate_charge_pool for explicit values",
    "dielectric_pool_step": "weak gaps split at their midpoint; set candidate_dielectric_pool for explicit values",
}


@dataclass
class IntermediateStateArgs:
    """
    Parameter arguments used for intermediate simulation steps within the thermodynamic cycle.

    Attributes
    ----------
    exponent_conformational_forces : list of float
        Exponents for scaling conformational restraints (base 2).
    exponent_orientational_forces : list of float
        Exponents for scaling orientational restraints (base 2).
    restraint_type : int
        Type of restraint protocol to apply.
    igb_solvent : int
        Implicit solvent model (e.g., 5 = GBn).
    mdin_intermediate_file : str
        Input MDIN file for the intermediate MD step.
    temperature : float
        Temperature of the simulation (in Kelvin).
    charges_lambda_window : list of float, optional
        Lambda windows for turning on/off partial charges.
    gb_extdiel_windows : list of float, optional
        Scaling factors for the GB external dielectric (normalized 0–1).
    decouple_in_solvent : bool, optional
        Decouple the ligand in GB water instead of the gas phase (default False).
    screening_windows : list of float, optional
        Ligand GB SCREEN scales for the in-solvent screening windows, strictly in (0, 1).
    min_degree_overlap : float
        Minimum acceptable overlap value for replica exchange (default 0.03).
    unrestrained_receptor_mask : str, optional
        AMBER mask of receptor atoms excluded from the conformational restraint network (default
        ``None``, restrain everything). Applied to the receptor network shared by both the receptor
        and complex restraint files.
    long_restraint_window_ns : float, optional
        MD length (ns) for the lowest conformational-restraint window only (default 10.0; ``None``
        disables). Never shortens, preserves the frame count, and leaves the Hamiltonian and the
        user's timestep untouched. Only helps once ``unrestrained_receptor_mask`` frees the floppy
        regions that carry the endstate seam.
    guest_restraint_template, receptor_restraint_template, complex_conformational_template, complex_orientational_template : str, optional
        Restraint template file paths.
    guest_restraint_files, receptor_restraint_files, complex_restraint_files : list of str/FileID
        Output restraint files to be used during simulation.
    """

    exponent_conformational_forces: List[float]
    exponent_orientational_forces: List[float]
    restraint_type: int
    igb_solvent: int
    mdin_intermediate_file: str
    temperature: float

    charges_lambda_window: List[float] = field(default_factory=list)
    lj_scale_windows: List[float] = field(default_factory=list)  # ligand-receptor LJ scales for complex windows between no_interactions (0) and interactions (1); empty -> no intermediate LJ windows
    gb_extdiel_windows: List[float] = field(default_factory=list)
    gb_dielectric_cpu_cores: Optional[int] = None  # run GB-dielectric MD on CPU pmemd.MPI with this many ranks; pmemd.cuda ignores extdiel. None -> default engine
    decouple_in_solvent: bool = False  # decouple the ligand in GB water: no gas phase, no GB-dielectric band
    screening_windows: List[float] = field(default_factory=list)  # ligand GB SCREEN scales between interactions and uncharged electrostatics; needs decouple_in_solvent
    min_degree_overlap: float = 0.04  # ALS: insert a window where the TWO-STATE overlap min(O_ab, O_ba) of adjacent states is below this (0..0.5; not the full-N MBAR superdiagonal, which dense bands dilute to ~1/N)
    post_analysis_block_size: Optional[int] = None  # None -> full N^2 post-analysis (production default). K -> solve the cycle as a chain of K-state MBAR blocks and only run the sander imin=5 evaluations those blocks need (K=2 is the adjacent-window BAR chain, 3N-2). See block_mbar.py.

    long_restraint_window_ns: Optional[float] = 10.0  # MD length for the LOWEST restraint window only. Frame count is preserved (ntwx/ntpr rescaled) so the per-leg frames x states matrix stays rectangular; never shortens. It does NOT fix the endstate seam on its own -- under the full whole-receptor network a 10 ns floor window still had zero shared support with the endstate. It pays off once unrestrained_receptor_mask frees the floppy regions: on mcl1_remd_2ns_rep2 with ':22-32' freed, endstate overlap was 0.0404 at 2 ns (exactly the 0.04 threshold) vs 0.0819 at 10 ns, and the window was still relaxing toward the endstate at 10 ns. On by default because that is ~7 GPU-min on one window against a CPU-bound post-analysis, on the one MBAR link carrying no redundancy. None -> off.

    # --- Conformational-restraint selection ---
    unrestrained_receptor_mask: Optional[str] = None  # AMBER mask of RECEPTOR atoms to leave OUT of the conformational contact network. Applies to the receptor network, which is written into BOTH the receptor and complex restraint files, so the two legs stay consistent and the cycle still closes. Use it to free floppy regions whose restraint energy dominates the endstate seam without bearing on binding (MCL-1: ':22-32' carries 76% of the endstate->-14 dU gap at 22.6 A from the ligand). None -> restrain everything, the previous behaviour.

    receptor_ramp_mask: Optional[str] = None  # AMBER mask of RECEPTOR atoms whose network restraints are ramped rather than dropped: free near the endstate (keeps the seam), frozen at the top of the ladder (keeps the complex and receptor legs identical in the GB/charge/LJ windows). Can be combined with unrestrained_receptor_mask on different atoms (e.g. ramp ':22-32', drop '@H*'); pairs are dropped first, then the rest of the selection is ramped. Do not ramp and drop the same region: freeing loop 22-32 in every window let it sample differently per leg.
    receptor_ramp_slope: float = 2.0  # ramp exponent = E_max - slope*(E_max - E_con): equals the network at the top, 2^-32 at E_con=-14 for slope 2.

    # --- Boresch anchor selection ---
    boresch_anchors: str = "pocket_backbone"  # "pocket_backbone": R1-R3 from backbone CA/C/N of residues within boresch_pocket_radius of the ligand, minus any freed/ramped mask. "legacy": any receptor heavy atom, farthest lever arm wins -- on a protein that picks surface side-chain tips (MCL-1/ligand-17 anchored to ARG31 in the freed loop, which dragged the ligand into the protein). A receptor with no backbone (host-guest) always uses legacy.
    boresch_pocket_radius: float = 10.0  # A around the ligand defining the residues whose backbone may anchor Boresch

    # --- Restraint reference frame ---
    restraint_reference: str = "lastframe"  # "lastframe" | "pose_medoid" | path to a single-frame complex restart (crystal pose, or scripts/relax_binding_pose.py output). A path is identical in every replicate; the two keywords are drawn from each run's own sampling and differ per replicate. Variance fix, not a bias one: dG is correct either way.
    pose_cluster_cutoff: float = 2.0  # A, average-linkage cutoff on no-fit ligand RMSD
    pose_pocket_radius: float = 8.0  # A around the ligand defining the pocket atoms to superpose on
    pose_cluster_stride: int = 0  # 0 -> auto, caps the O(n^2) matrix at ~2000 frames
    pose_cluster_skip: int = 0  # frames dropped from the start of the endstate before clustering (burn-in)

    @property
    def freed_receptor_mask(self) -> Optional[str]:
        """Receptor atoms not held by the network in every window; never usable as Boresch anchors."""
        masks = [m for m in (self.receptor_ramp_mask, self.unrestrained_receptor_mask) if m]
        return "|".join(f"({m})" for m in masks) if len(masks) > 1 else (masks[0] if masks else None)

    @property
    def ramp_kwargs(self) -> dict:
        """``write_restraint_forces`` arguments for the receptor ramp; empty when there is no ramp."""
        if not self.receptor_ramp_mask:
            return {}
        return dict(
            ramp_slope=float(self.receptor_ramp_slope),
            ramp_max_force=float(self.max_conformational_restraint),
        )

    @property
    def restraint_reference_file(self) -> Optional[str]:
        """Path of the fixed restraint reference, or None when it is drawn from the run's sampling."""
        if self.restraint_reference in ("lastframe", "pose_medoid"):
            return None
        return self.restraint_reference

    # --- Post-production adaptive lambda scheduling (only used when workflow.adaptive_lambda) ---
    # Production runs on the windows above; then every adjacent pair whose two-state overlap is below
    # min_degree_overlap gets a full-length window in its gap, and the run re-scores with warm resume.
    als_max_rounds: int = 3                     # insertion rounds after production; 0 = report the overlaps, insert nothing
    als_bands: List[str] = field(default_factory=lambda: ["restraint", "charge", "lj", "screening"])  # bands ALS may fill; add "dielectric" for the gas cycle's GB band
    als_max_new_windows_per_round: Optional[int] = None  # cap on MD windows added per round (a restraint insertion adds 3, charge 2, lj/screening 1); weakest gaps first
    als_min_step: Dict[str, float] = field(default_factory=dict)  # smallest half-gap a split may create, per band; defaults in als_refine.DEFAULT_MIN_STEP (restraint 0.05 log2, charge/screening 0.02, lj 0.005)
    refine_expected_deltaG: Optional[float] = None  # refine mode: round 0 must reproduce this binding dG (kcal/mol) within 1e-6 before anything is inserted
    # Explicit candidate values per band; empty -> split each weak gap at its midpoint (3 dp).
    candidate_conformational_pool: List[float] = field(default_factory=list)  # restraint, log2 exponents
    candidate_charge_pool: List[float] = field(default_factory=list)          # charge fraction, (0, 1)
    candidate_lj_pool: List[float] = field(default_factory=list)              # ligand-receptor LJ scale, (0, 1)
    candidate_screening_pool: List[float] = field(default_factory=list)       # ligand GB SCREEN scale, (0, 1)
    candidate_dielectric_pool: List[float] = field(default_factory=list)      # GB band, lambda = 1 - 1/eps
    # Block-chained post-analysis (post_analysis_block_size): the shared endpoint states of each leg's
    # blocks, fixed at the first insertion so an inserted window joins its own block instead of
    # shifting every later one. Set by als_refine.extend_schedule; None -> blocks cut by position.
    block_anchor_states: Optional[Dict[str, List[Any]]] = None
    # --- GB-dielectric band knobs (lambda = 1 - 1/eps axis) ---
    gb_extdiel_floor: float = 1.0               # lowest allowed external dielectric (eps=1 -> vacuum, lambda=0); seeds are clamped to [floor, 78.5]
    # --- RMSD conformational restraint (AMBER NFE &pmd / MULTI_RMSD). EMPTY LIST -> OFF (default). ---
    # Replaces the pairwise distance network with one best-fit RMSD collective variable under a
    # flat-bottom umbrella. The ladder walks the flat-bottom UPPER EDGE r3 in Angstrom at fixed k, so
    # it terminates exactly: once r3 exceeds the free ensemble's own fluctuation the restraint energy
    # is identically zero and the loosest window IS the unrestrained endstate.
    rmsd_tolerance_windows: List[float] = field(default_factory=list)  # r3 seed ladder, Angstrom; stored WEAKEST-FIRST (descending) to stay index-paired with the orientational ladder
    rmsd_force_constant: float = 10.0           # k for anchor_strength = k,k (kcal/mol/A^2); held FIXED across the ladder
    rmsd_reference_source: str = "restraint_reference"  # restraint_reference (the binding-mode frame the network and windows use) | ensemble_average | endstate_lastframe | minimized | <path to a coordinate file>
    rmsd_mask: Optional[str] = None             # restrained atoms; None -> @CA, falling back to !@H* (host-guest)
    rmsd_restrain_ligand: bool = True           # emit a second colvar over the ligand's own conformation
    rmsd_ligand_tolerance_scale: float = 1.0    # ligand r3 = scale * receptor r3
    rmsd_site_cutoff: Optional[float] = None    # Angstrom around the ligand for the binding-site colvar; None -> no site CV
    rmsd_site_tolerance_scale: float = 1.0      # site r3 = scale * global r3
    rmsd_site_atoms: str = "heavy"               # heavy: every heavy atom of the site residues; global: the global group's atom class (CA)
    rmsd_r1: float = -10.0                      # unreachable lower anchors: with r2=0 and RMSD>=0 only the upper wall is live
    rmsd_r2: float = 0.0
    rmsd_r4: float = 1000.0                     # mirrors the r4=1000 convention of the &rst templates
    rmsd_output_freq: int = 250                 # &pmd output_freq (pmd.txt), MD only
    # --- RMSD restraint on the FORCE-CONSTANT ladder (conformational_restraint: rmsd). ---
    # Drop-in replacement for the pairwise network: the ladder is still exponent_conformational_forces
    # (k = rmsd_force_scale * 2^exponent), so ordering, labels, the anchor and the Boresch distance
    # ladder are exactly those of pairwise mode. Each colvar group is a flat bottom with a FIXED upper
    # edge r3 at the edge of its thermal RMSD, so the restraint only trims excursions and saturates
    # into a hard wall as k grows: its free energy is bounded, unlike a harmonic r3 = 0 anchor, whose
    # cost grows as (3N - 6)/2 kT ln k and fights thermal vibration.
    conformational_restraint: str = "pairwise"  # pairwise | rmsd; rmsd_tolerance_windows implies rmsd
    rmsd_force_scale: float = 1.0               # k_RMSD (kcal/mol/A^2) = scale * 2^exponent
    rmsd_receptor_tolerance: float = 0.4        # r3 (A) of the receptor group; cb7 heavy atoms sit at 0.3-0.4 A
    rmsd_ligand_tolerance: float = 0.2          # r3 (A) of the ligand group (its bound conformer)
    rmsd_site_tolerance: Optional[float] = None  # r3 (A) of the site group; None -> rmsd_receptor_tolerance
    boresch_distance_force_constant: Optional[float] = None  # decoupled Kr; None -> max of the Boresch distance ladder
    # Explicit name for the ladder that releases the Boresch DISTANCE term ($drest in
    # orientational.template). Historically this shared exponent_conformational_forces, because the
    # distance spring is kcal/mol/A^2 and cannot share the angular ladder's kcal/mol/rad^2
    # magnitudes. In RMSD mode that sharing is misleading -- there is no conformational force ladder
    # left -- so set this instead and exponent_conformational_forces becomes inert.
    exponent_boresch_distance_forces: Optional[List[float]] = None
    # Used only when neither exponent_boresch_distance_forces nor exponent_conformational_forces
    # is supplied (rmsd mode): the distance ladder is then orientational + this offset. -4.0 is
    # the value every production config uses, giving 2^4 = 16 kcal/mol/A^2 against 2^8 = 256
    # kcal/mol/rad^2 at the anchor.
    boresch_distance_offset: float = -4.0
    candidate_rmsd_pool: List[float] = field(default_factory=list)  # fixed ALS candidate pool in Angstrom
    rmsd_pool_step: Optional[float] = None      # ALS pool granularity in Angstrom; None -> 0.25 (about one measured sigma)

    guest_restraint_template: Optional[str] = None
    receptor_restraint_template: Optional[str] = None
    complex_conformational_template: Optional[str] = None
    complex_orientational_template: Optional[str] = None

    guest_restraint_files: List[Union[str, FileID]] = field(default_factory=list)
    receptor_restraint_files: List[Union[str, FileID]] = field(default_factory=list)
    complex_restraint_files: List[Union[str, FileID]] = field(default_factory=list)

    conformational_restraints_forces: np.ndarray = field(init=False)
    orientational_restraint_forces: np.ndarray = field(init=False)
    max_conformational_restraint: float = field(init=False)
    max_orientational_restraint: float = field(init=False)
    # The pinned anchor. Identical to max_conformational_restraint in force mode; in rmsd mode it is
    # the MINIMUM, since the tightest flat bottom is the smallest tolerance. Every anchor-key call
    # site reads this, never max_*, so the two modes share one code path.
    strongest_conformational_restraint: float = field(init=False)
    # Same anchor expressed in EXPONENT space. In force mode these differ (2^4 = 16 vs the
    # exponent 4.0) and are used for different things: forces key the restraint dict, exponents
    # label the state. In rmsd mode both collapse onto the same r3.
    strongest_conformational_exponent: float = field(init=False)
    # Boresch DISTANCE ladder. In force mode this IS conformational_restraints_forces, so behaviour is
    # byte-identical; in rmsd mode the conformational slot carries tolerances instead, so the Boresch
    # distance keeps its own 2^p ladder here rather than being handed an Angstrom value as a spring.
    boresch_distance_forces: np.ndarray = field(init=False)
    boresch_Kr: float = field(init=False)  # constant written into the Boresch distance &rst at the anchor
    # Canonical exponent schedule — single source of truth for CycleSteps + ALS insertion (R1 fix).
    exponent_conformational_forces_list: List[float] = field(init=False, default_factory=list)
    exponent_orientational_forces_list: List[float] = field(init=False, default_factory=list)
    # The one exponent whose MD runs long, rounded like the workflow_phases window loop so the
    # float compare in SimulationSetup is exact. None -> feature off.
    long_restraint_window_exponent: Optional[float] = field(init=False, default=None)

    def gb_dielectric_engine(self) -> dict:
        """Simulation keyword overrides for GB-dielectric windows.

        Returns
        -------
        dict
            CPU ``pmemd.MPI`` settings when ``gb_dielectric_cpu_cores`` is set, else empty.
        """
        if not self.gb_dielectric_cpu_cores:
            return {}
        return dict(executable="pmemd.MPI", num_cores=int(self.gb_dielectric_cpu_cores), CUDA=False,
                    accelerators=None)

    @property
    def rmsd_mode(self) -> bool:
        """Whether the RMSD collective variable replaces the pairwise conformational network.

        Returns
        -------
        bool
            True when ``rmsd_tolerance_windows`` is non-empty, mirroring the list-implies-flag
            pattern already used for ``gb_extdiel_windows``.
        """
        return bool(self.rmsd_tolerance_windows)

    @property
    def rmsd_restraints(self) -> bool:
        """Whether NFE RMSD collective variables replace the pairwise conformational network.

        True for both ladders: the tolerance ladder (``rmsd_tolerance_windows``, where the
        conformational slot carries Angstrom tolerances) and the force-constant ladder
        (``conformational_restraint: rmsd``, where it keeps carrying 2^exponent spring constants).
        ``rmsd_mode`` answers the narrower question of which coordinate the slot holds.

        Returns
        -------
        bool
            True when the windows restrain through ``cv.in`` instead of a pairwise ``&rst`` network.
        """
        return self.rmsd_mode or self.conformational_restraint == "rmsd"

    def rmsd_group_anchors(self, ladder_value):
        """Flat-bottom upper edge and spring constant of every colvar group in one window.

        This is the single definition both the MD ``cv.in`` and the post-analysis energy read, so the
        Hamiltonian AMBER sampled and the one MBAR scores cannot drift apart.

        Parameters
        ----------
        ladder_value : float
            The window's entry in ``conformational_restraints_forces``: an Angstrom tolerance on the
            tolerance ladder, a spring constant 2^exponent on the force-constant ladder.

        Returns
        -------
        dict of str to tuple of float
            ``(r3, k)`` per group name (``receptor``, ``site``, ``ligand``), in Angstrom and
            kcal/mol/A^2. Groups a leg does not carry are simply not looked up.
        """
        value = float(ladder_value)
        if self.rmsd_mode:
            k = float(self.rmsd_force_constant)
            return {
                "receptor": (value, k),
                "site": (value * float(self.rmsd_site_tolerance_scale), k),
                "ligand": (value * float(self.rmsd_ligand_tolerance_scale), k),
            }
        k = float(self.rmsd_force_scale) * value
        site = self.rmsd_receptor_tolerance if self.rmsd_site_tolerance is None else self.rmsd_site_tolerance
        return {
            "receptor": (float(self.rmsd_receptor_tolerance), k),
            "site": (float(site), k),
            "ligand": (float(self.rmsd_ligand_tolerance), k),
        }

    def ladder_value_for_label(self, label):
        """Map a conformational state label back onto the exact ladder value it was written from.

        Labels are rounded to 3 decimals (``exponent_conformational_forces_list``), so recomputing
        2^label would score the force-constant ladder at a spring constant up to ~0.03% off the one
        the MD ran with. Looking the value up instead keeps the post-analysis Hamiltonian exact.

        Parameters
        ----------
        label : str or float
            The conformational part of a state label: an exponent on the force-constant ladder, an
            Angstrom tolerance on the tolerance ladder.

        Returns
        -------
        float
            The matching entry of ``conformational_restraints_forces``.

        Raises
        ------
        ValueError
            If no ladder entry rounds to the label, which would mean the schedule and the scored
            trajectories disagree.
        """
        target = round(float(label), 3)
        for value in self.conformational_restraints_forces:
            value = float(value)
            key = round(value, 3) if self.rmsd_mode else round(float(np.log2(value)), 3)
            if key == target:
                return value
        raise ValueError(
            f"conformational state label {label!r} matches no entry of the restraint ladder "
            f"{list(self.exponent_conformational_forces_list)}"
        )

    def _init_rmsd_schedule(self):
        """Collapse the RMSD tolerance ladder into the conformational schedule slots.

        The ``r3`` value plays both roles that the force constant and the log2 exponent play in force
        mode: it keys ``RestraintMaker.restraints`` / ``cv_files``, and it labels the state in
        ``CycleSteps``, in the directory structure and in the MBAR index. Reusing the existing slots
        is what lets the dirstruct, the ``block_mbar`` keys and ``fromPath2Dict`` stay structurally
        unchanged -- only the ordering and the anchor selector differ, which
        ``CycleSteps.restraint_coordinate`` handles.

        The ladder is stored **weakest-first**, i.e. descending in ``r3``, because the conformational
        and orientational ladders are paired by index and index 0 is the weakest everywhere else. The
        last element is therefore the pinned anchor in both modes.

        Raises
        ------
        ValueError
            If fewer than two distinct tolerances are given, if the two ladders differ in length, if
            any tolerance is negative, or if the orientational exponents are not weakest-first --
            which would silently pair the tightest tolerance with the weakest Boresch restraint.
        """
        tolerances = sorted({round(float(t), 3) for t in self.rmsd_tolerance_windows}, reverse=True)
        if len(tolerances) < 2:
            raise ValueError(
                f"rmsd_tolerance_windows needs at least two distinct tolerances, got {tolerances}"
            )
        if min(tolerances) < 0.0:
            raise ValueError(f"rmsd tolerances are distances and cannot be negative: {tolerances}")
        if len(tolerances) != len(self.exponent_orientational_forces):
            raise ValueError(
                f"rmsd_tolerance_windows has {len(tolerances)} distinct values but "
                f"exponent_orientational_forces has {len(self.exponent_orientational_forces)}; the "
                "two ladders are paired by index and must be the same length"
            )
        orientational = self.exponent_orientational_forces
        if any(b < a for a, b in zip(orientational, orientational[1:])):
            raise ValueError(
                "exponent_orientational_forces must be weakest-first (non-decreasing) so it pairs "
                f"with the descending RMSD ladder; got {orientational}"
            )

        self.rmsd_tolerance_windows = tolerances
        self.conformational_restraints_forces = np.asarray(tolerances, dtype=float)
        self.exponent_conformational_forces = list(tolerances)
        self.exponent_conformational_forces_list = list(tolerances)
        self.strongest_conformational_restraint = min(tolerances)
        self.strongest_conformational_exponent = min(tolerances)
        if self.rmsd_pool_step is None:
            self.rmsd_pool_step = 0.25

    def __post_init__(self):
        # Ensure lambda windows include 0 and 1
        self.charges_lambda_window = list({0.0, 1.0, *self.charges_lambda_window})
        self.charges_lambda_window = [float(charge) for charge in self.charges_lambda_window]
        self.exponent_conformational_forces = [float(force) for force in self.exponent_conformational_forces]
        self.exponent_orientational_forces = [float(force) for force in self.exponent_orientational_forces]
        conformational_supplied = bool(self.exponent_conformational_forces)
        if not conformational_supplied:
            if not self.rmsd_mode:
                raise ValueError(
                    "exponent_conformational_forces is required unless rmsd_tolerance_windows is set"
                )
            # RMSD mode with only two ladders given. Every value below is overwritten by
            # _init_rmsd_schedule; this just keeps the force-mode arithmetic well-defined.
            self.exponent_conformational_forces = list(self.rmsd_tolerance_windows)
        # gb_extdiel_windows are EXPLICIT external-dielectric (epsilon) seed values for the GB-dielectric
        # band (NOT fractions of 78.5). Clamp each to [gb_extdiel_floor, 78.5] (eps=1 is vacuum/lambda=0,
        # the lowest physically meaningful value; 78.5 is full water, the upper anchor) and warn on any
        # value that had to be clamped, then de-duplicate and sort ascending.
        if self.gb_extdiel_windows:
            clamped = []
            for val in self.gb_extdiel_windows:
                eps = float(val)
                lo, hi = float(self.gb_extdiel_floor), 78.5
                fixed = min(max(eps, lo), hi)
                if fixed != eps:
                    warnings.warn(
                        f"gb_extdiel_windows: epsilon {eps} outside [{lo}, {hi}] — clamped to {fixed}"
                    )
                clamped.append(fixed)
            self.gb_extdiel_windows = sorted(set(clamped))

        # Apply 2^x to get force magnitudes
        self.conformational_restraints_forces = np.exp2(self.exponent_conformational_forces)
        self.orientational_restraint_forces = np.exp2(self.exponent_orientational_forces)

        self.max_conformational_restraint = max(self.conformational_restraints_forces)
        self.max_orientational_restraint = max(self.orientational_restraint_forces)

        # Canonical exponent schedule (single source of truth for CycleSteps + ALS insertion; R1).
        # Computed identically to workflow_phases.py:380-384 so the static path stays byte-identical.
        self.exponent_conformational_forces_list = [
            round(float(np.log2(force)), 3) for force in self.conformational_restraints_forces
        ]
        self.exponent_orientational_forces_list = [
            round(float(np.log2(force)), 3) for force in self.orientational_restraint_forces
        ]

        # Captured before rmsd mode repurposes the conformational slot, so the Boresch distance term
        # keeps a real spring ladder in both modes. The explicit field wins when given; otherwise this
        # falls back to the conformational exponents, which is what the two shared historically.
        # Explicit list wins; otherwise inherit the conformational ladder, which is what the two
        # shared historically; otherwise (rmsd mode, two ladders given) derive it from the
        # orientational one so nobody has to hand-write a third list.
        if self.exponent_boresch_distance_forces is not None:
            distance_exponents = list(self.exponent_boresch_distance_forces)
        elif conformational_supplied:
            distance_exponents = list(self.exponent_conformational_forces)
        else:
            distance_exponents = [
                round(o + self.boresch_distance_offset, 6)
                for o in self.exponent_orientational_forces
            ]
        if len(distance_exponents) != len(self.exponent_orientational_forces):
            raise ValueError(
                f"the Boresch distance ladder has {len(distance_exponents)} entries but the "
                f"orientational ladder has {len(self.exponent_orientational_forces)}; the six Boresch "
                "terms are released together and are paired by index"
            )
        self.boresch_distance_forces = np.exp2([float(e) for e in distance_exponents])

        # RMSD mode overwrites the conformational half of the schedule in place (see the method's
        # docstring). Runs AFTER the exp2 block so the flag-off path above is untouched.
        self.strongest_conformational_restraint = self.max_conformational_restraint
        self.strongest_conformational_exponent = max(self.exponent_conformational_forces)
        if self.rmsd_mode:
            self._init_rmsd_schedule()
        self.boresch_Kr = (
            self.boresch_distance_force_constant
            if self.boresch_distance_force_constant is not None
            else float(max(self.boresch_distance_forces))
        )

        # Resolved here, not at dispatch: workflow_phases clears and rebuilds
        # exponent_conformational_forces_list inside the window loop, so min() there would be
        # order-dependent. min() rather than a sort, which would break the positional zip against
        # the orientational ladder.
        self.long_restraint_window_exponent = None
        if self.long_restraint_window_ns is not None:
            if float(self.long_restraint_window_ns) <= 0:
                raise ValueError("long_restraint_window_ns must be > 0 ns (or None to disable)")
            # weakest window: lowest exponent in force mode, widest tolerance in rmsd mode
            pick = max if self.rmsd_mode else min
            self.long_restraint_window_exponent = pick(self.exponent_conformational_forces_list)

        self.lj_scale_windows = sorted({float(lam) for lam in self.lj_scale_windows})
        if any(not 0.0 < lam < 1.0 for lam in self.lj_scale_windows):
            raise ValueError(f"lj_scale_windows must lie strictly between 0 and 1, got {self.lj_scale_windows}")

        if self.conformational_restraint not in ("pairwise", "rmsd"):
            raise ValueError(
                "conformational_restraint must be 'pairwise' or 'rmsd', got "
                f"{self.conformational_restraint!r}"
            )
        if self.rmsd_mode:
            # the tolerance ladder is an RMSD restraint by construction
            self.conformational_restraint = "rmsd"
        if float(self.rmsd_force_scale) <= 0.0:
            raise ValueError(f"rmsd_force_scale must be > 0, got {self.rmsd_force_scale}")
        for name in ("rmsd_receptor_tolerance", "rmsd_ligand_tolerance", "rmsd_site_tolerance"):
            value = getattr(self, name)
            if value is not None and float(value) < 0.0:
                raise ValueError(f"{name} is a distance and cannot be negative, got {value}")
        if self.rmsd_restraints and (self.receptor_ramp_mask or self.unrestrained_receptor_mask):
            raise ValueError(
                "receptor_ramp_mask and unrestrained_receptor_mask act on the pairwise network, "
                "which the RMSD restraint replaces"
            )
        self.screening_windows = sorted({float(s) for s in self.screening_windows})
        if any(not 0.0 < s < 1.0 for s in self.screening_windows):
            raise ValueError(f"screening_windows must lie strictly between 0 and 1, got {self.screening_windows}")
        if self.screening_windows and not self.decouple_in_solvent:
            raise ValueError("screening_windows requires decouple_in_solvent: True")
        if self.decouple_in_solvent and self.gb_extdiel_windows:
            raise ValueError("decouple_in_solvent has no GB-dielectric band; remove gb_extdiel_windows")
        if self.gb_dielectric_cpu_cores is not None and int(self.gb_dielectric_cpu_cores) < 1:
            raise ValueError(f"gb_dielectric_cpu_cores must be >= 1, got {self.gb_dielectric_cpu_cores}")
        if self.rmsd_site_atoms not in ("heavy", "global"):
            raise ValueError(f"rmsd_site_atoms must be 'heavy' or 'global', got {self.rmsd_site_atoms!r}")
        if float(self.receptor_ramp_slope) < 1.0:
            raise ValueError("receptor_ramp_slope must be >= 1 so the ramp is at or below the network")
        if self.boresch_anchors not in ("pocket_backbone", "legacy"):
            raise ValueError(
                f"boresch_anchors must be 'pocket_backbone' or 'legacy', got {self.boresch_anchors!r}"
            )

        if int(self.pose_cluster_skip) < 0:
            raise ValueError(f"pose_cluster_skip must be >= 0, got {self.pose_cluster_skip!r}")

        if self.restraint_reference not in ("lastframe", "pose_medoid"):
            if not os.path.isfile(str(self.restraint_reference)):
                raise ValueError(
                    f"restraint_reference must be 'lastframe', 'pose_medoid' or a path to a "
                    f"complex restart, got {self.restraint_reference!r}"
                )
            self.restraint_reference = str(Path(self.restraint_reference).resolve())

        # Ensure mdin path is absolute
        self.mdin_intermediate_file = str(Path(self.mdin_intermediate_file).resolve())

        # Write restraint files if templates provided
        if any([
            self.guest_restraint_template,
            self.receptor_restraint_template,
            self.complex_orientational_template
        ]):
            self.tempdir = tempfile.TemporaryDirectory()

            for conf_force, orient_force in zip(
                self.conformational_restraints_forces,
                self.orientational_restraint_forces
            ):
                self.write_ligand_restraint(conformational_force=conf_force)
                self.write_receptor_restraints(conformational_force=conf_force)
                self.write_complex_restraints(
                    conformational_force=conf_force,
                    orientational_force=orient_force
                )

    @classmethod
    def from_config(cls: Type["IntermediateStateArgs"], obj: dict) -> "IntermediateStateArgs":
        """
        Create an IntermediateStateArgs instance from a configuration dictionary.

        Parameters
        ----------
        obj : dict
            Configuration dictionary with fields matching IntermediateStateArgs.

        Returns
        -------
        IntermediateStateArgs
            An initialized instance based on the configuration.

        Notes
        -----
        Knobs of the removed pre-production ALS pilot are dropped with a warning, so old configs
        still load.
        """
        obj = dict(obj)
        for key, replacement in _REMOVED_PILOT_KEYS.items():
            if key in obj:
                obj.pop(key)
                warnings.warn(
                    f"intermediate_states_arguments.{key} belonged to the removed ALS pilot and is "
                    f"ignored; {replacement}",
                    UserWarning,
                )
        return cls(**obj)

    def _sanity_check_mdin(self):
        """
        Ensures that the required keywords are present in the user-provided MDIN template file.

        Required keys:
        - igb
        - $restraint
        - $extdiel
        - nmropt

        Raises
        ------
        ValueError
            If any required MDIN keys are missing from the template file, or ``gbsa`` is non-zero
            with ``decouple_in_solvent``.
        """
        required_keys = {"igb", "$restraint", "$extdiel", "nmropt"}

        mdin_path = Path(self.mdin_intermediate_file)

        if not mdin_path.is_file():
            raise FileNotFoundError(f"MDIN file not found: {mdin_path}")

        contents = mdin_path.read_text()

        found_keys = set(re.findall(r"igb|\$restraint|\$extdiel|nmropt", contents))
        missing_keys = required_keys - found_keys

        if missing_keys:
            raise ValueError(
                f"Missing required MDIN arguments: {sorted(missing_keys)}.\n"
                f"Please add them to your file: {mdin_path}"
            )

        # decoupled ligand atoms would still change the receptor's surface area
        gbsa = re.search(r"\bgbsa\s*=\s*(\d+)", contents)
        if self.decouple_in_solvent and gbsa and int(gbsa.group(1)) != 0:
            raise ValueError("decouple_in_solvent requires gbsa=0 in the MDIN template")

    def _write_restraint_template(
        self,
        template_paths: Union[str, tuple[str, str]],
        force_values: dict[str, float],
        output_list: list
    ):
        """
        Writes a processed restraint file with substituted force placeholders.

        Parameters
        ----------
        template_paths : str or tuple of str
            Path(s) to the input restraint template file(s). For complex restraints, provide a tuple.
        force_values : dict
            Mapping from placeholder (e.g. "frest", "drest") to numeric value.
        output_list : list
            List to which the output file path will be appended.
        """
        if isinstance(template_paths, str):
            template_paths = (template_paths,)  # promote to tuple

        all_lines = []

        for path in template_paths:
            with Path(path).open("r") as f:
                lines = f.readlines()

            for line in lines:
                for key, value in force_values.items():
                    if key in line:
                        line = line.replace(key, str(value))
                if "&end" in line:
                    line = line.replace("&end", "")
                all_lines.append(line)

        filename_stem = Path(template_paths[-1]).stem
        suffix = "_".join(str(v) for v in force_values.values())
        output_path = Path(self.tempdir.name) / f"{filename_stem}_{suffix}.RST"
        output_path.write_text("".join(all_lines))

        output_list.append(str(output_path))


    def write_ligand_restraint(self, conformational_force: float):
        """Generate a ligand restraint file using the conformational force value."""
        if self.guest_restraint_template:
            self._write_restraint_template(
                template_paths=self.guest_restraint_template,
                force_values={"frest": conformational_force},
                output_list=self.guest_restraint_files
            )


    def write_receptor_restraints(self, conformational_force: float):
        """Generate a receptor restraint file using the conformational force value."""
        if self.receptor_restraint_template:
            self._write_restraint_template(
                template_paths=self.receptor_restraint_template,
                force_values={"frest": conformational_force},
                output_list=self.receptor_restraint_files
            )


    def write_complex_restraints(self, conformational_force: float, orientational_force: float):
        """Generate a complex restraint file using both conformational and orientational force values."""
        if self.complex_conformational_template and self.complex_orientational_template:
            self._write_restraint_template(
                template_paths=(self.complex_conformational_template, self.complex_orientational_template),
                force_values={
                    "frest": conformational_force,
                    "drest": conformational_force,
                    "arest": orientational_force,
                    "trest": orientational_force
                },
                output_list=self.complex_restraint_files
            )

    def toil_import_user_restraints(self, toil: "Toil") -> None:
        """
        Imports user-defined ligand, receptor, and complex restraint files into the Toil job store.

        Updates each entry in the corresponding file list with the returned Toil FileStore ID.
        """
        for i, (guest_rest, receptor_rest, complex_rest) in enumerate(
            zip(self.guest_restraint_files, self.receptor_restraint_files, self.complex_restraint_files)
        ):
            self.guest_restraint_files[i] = toil.import_file(f"file://{Path(guest_rest).resolve()}")
            self.receptor_restraint_files[i] = toil.import_file(f"file://{Path(receptor_rest).resolve()}")
            self.complex_restraint_files[i] = toil.import_file(f"file://{Path(complex_rest).resolve()}")


    def toil_import_user_mdin(self, toil: "Toil") -> None:
        """
        Imports the user-provided MDIN file for intermediate states into the Toil job store.

        Updates the internal `mdin_intermediate_file` path with the corresponding FileStore ID.
        """
        self.mdin_intermediate_file = toil.import_file(
            f"file://{Path(self.mdin_intermediate_file).resolve()}"
        )

@dataclass
class Config:
    """
    Encapsulates user-specified configuration parameters for the simulation workflow.

    Attributes
    ----------
    workflow : Workflow
        Workflow toggles for all MD jobs and analysis steps.
    system_settings : SystemSettings
        Specifies compute environment (e.g., GPU, SLURM, memory).
    endstate_files : ParameterFiles
        File paths for complex, receptor, ligand inputs and outputs.
    num_cores_per_system : NumberOfCoresPerSystem
        Core allocation for each system type.
    amber_masks : AmberMasks
        Atom masks used to define key regions (e.g., ligand, receptor).
    endstate_method : EndStateMethod
        Specifies whether to use REMD, basic MD, or a custom endstate.
    intermediate_args : IntermediateStateArgs
        Parameters for the intermediate phase of the thermodynamic cycle.
    inputs : dict
        General inputs parsed from the configuration file.
    restraints : dict
        Restraint configuration (e.g., flat-bottom, Boresch).
    ignore_receptor : bool
        Whether to skip receptor preparation (auto-set if receptor coordinates are provided).
    """

    workflow: Workflow
    system_settings: SystemSettings
    endstate_files: ParameterFiles
    num_cores_per_system: NumberOfCoresPerSystem
    amber_masks: AmberMasks
    endstate_method: EndStateMethod
    intermediate_args: IntermediateStateArgs
    inputs: Dict
    restraints: Dict
    ignore_receptor: bool = False

    def __post_init__(self):
        self._resolve_restraint_reference()
        self._config_sanity_check()

        # A supplied receptor is reused as-is and may be a multi-frame ensemble; a generated
        # one is already a single frame. Read before get_receptor_ligand_topologies() fills in
        # the missing receptor and makes the two indistinguishable.
        user_supplied_receptor = self.endstate_files.receptor_parameter_filename is not None

        # Decide on endstate procedure based on method type
        if self.endstate_method.endstate_method_type != 0:
            self.get_receptor_ligand_topologies()
        else:
            self.endstate_files.get_inital_coordinate()
            self.workflow.run_endstate_method = False

        if user_supplied_receptor:
            self.endstate_files.set_receptor_initial_coordinate()

        # Disable GB dielectric scaling if no windows were specified
        if not self.intermediate_args.gb_extdiel_windows:
            self.workflow.gb_extdiel_windows = False

        # The in-solvent cycle has no gas-phase receptor state
        if self.intermediate_args.decouple_in_solvent:
            self.workflow.remove_GB_solvent_receptor = False

        # If receptor coordinates are provided, mark receptor as already prepared
        if self.endstate_files.receptor_coordinate_filename is not None:
            self.ignore_receptor = True

        if self.workflow.adaptive_lambda:
            self._check_adaptive_lambda()

    def _check_adaptive_lambda(self):
        """
        Validate the post-production ALS settings, dropping bands this cycle cannot fill.

        Raises
        ------
        ValueError
            If intermediate files are not exported (each round warm-resumes from the window
            directories and the scored parquets), if the run stops before scoring or consolidation,
            if a band or pool value is invalid, or if restraints come from user files or templates
            (indexed by position, so an inserted exponent has no file).
        """
        args = self.intermediate_args
        if not self.system_settings.export_intermediate_files:
            raise ValueError(
                "adaptive_lambda needs export_intermediate_files: True -- every ALS round resumes "
                "from the window mdouts and scored parquets on disk"
            )
        if self.workflow.md_only or not self.workflow.run_post_analysis or not self.workflow.consolidate_output:
            raise ValueError("adaptive_lambda needs run_post_analysis and consolidate_output on, and md_only off")
        if int(args.als_max_rounds) < 0:
            raise ValueError(f"als_max_rounds must be >= 0, got {args.als_max_rounds}")
        known = ("restraint", "charge", "lj", "screening", "dielectric")
        unknown = [band for band in args.als_bands if band not in known]
        if unknown:
            raise ValueError(f"als_bands has unknown band(s) {unknown}; choose from {list(known)}")
        for name in ("candidate_charge_pool", "candidate_lj_pool", "candidate_screening_pool"):
            bad = [v for v in getattr(args, name) if not 0.0 < float(v) < 1.0]
            if bad:
                raise ValueError(f"{name} values must lie strictly between 0 and 1, got {bad}")
        if any([args.guest_restraint_template, args.receptor_restraint_template,
                args.complex_conformational_template, args.complex_orientational_template,
                args.guest_restraint_files, args.receptor_restraint_files, args.complex_restraint_files]):
            raise ValueError(
                "adaptive_lambda needs workflow-generated restraints; user restraint files and "
                "templates are indexed by position, so an inserted window would have none"
            )

        def drop(band, why):
            if band in args.als_bands:
                args.als_bands = [b for b in args.als_bands if b != band]
                warnings.warn(f"ALS band '{band}' dropped: {why}", UserWarning)

        if not (self.workflow.complex_ligand_exclusions and self.workflow.complex_turn_off_exclusions):
            drop("lj", "LJ windows need complex_ligand_exclusions and complex_turn_off_exclusions")
        if not args.decouple_in_solvent:
            drop("screening", "screening windows need decouple_in_solvent")
        else:
            drop("dielectric", "the in-solvent cycle has no GB-dielectric band")
        if args.rmsd_restraints:
            drop("restraint", "restraint insertion is not supported with RMSD restraints")

    def _config_sanity_check(self):
        """
        Perform validation checks on the overall configuration.

        This includes:
        - Validating AMBER masks
        - Verifying the endstate method
        - Checking for required flat-bottom parameters
        - Validating REMD temperature setup
        - Ensuring MDIN template contains required keywords
        """
        self._valid_amber_masks()
        self._check_endstate_method()
        self._check_missing_flatbottom_parameters()
        self._remd_target_temperature()
        self.intermediate_args._sanity_check_mdin()

    def _resolve_restraint_reference(self):
        """
        Make a fixed restraint reference the structure every leg is restrained to and starts from.

        Resolved here, before Toil serialization, because config changes made inside a Toil job
        never reach later phases. The complex REMD / basic-MD endstate starts from it too; a
        user-provided endstate (method 0) keeps its ensemble, since there the complex coordinate
        IS the sampled ensemble. Phase 2 swaps it in as the binding mode
        (``workflow_phases.use_reference_frame``).

        Raises
        ------
        ValueError
            If the reference is not one frame matching the complex topology.
        """
        path = self.intermediate_args.restraint_reference_file
        if path is None:
            return
        parm = str(self.endstate_files.complex_parameter_filename)
        try:
            n_frames = pt.iterload(path, parm).n_frames
        except Exception as err:
            raise ValueError(f"restraint_reference {path} does not match {parm}: {err}") from err
        # pytraj reports an atom-count mismatch on stderr and yields zero frames, not an error
        if n_frames == 0:
            raise ValueError(f"restraint_reference {path} does not match {parm} (atom count?)")
        if n_frames != 1:
            raise ValueError(
                f"restraint_reference {path} has {n_frames} frames; it must be one complex restart"
            )
        self.endstate_files.restraint_reference_coordinate = path
        if self.endstate_method.endstate_method_type != 0:
            self.endstate_files.complex_coordinate_filename = path

    def _check_endstate_method(self):
        """
        Verifies that necessary ligand files are present when the user disables endstate simulations.
        """
        if self.endstate_method.endstate_method_type == 0:
            if self.endstate_files.ligand_parameter_filename is None:
                raise ValueError(
                    "User specified to skip endstate simulations (method_type=0), "
                    "but did not provide ligand parameter and coordinate files. "
                    "Please ensure `ligand_parameter_filename` is set in the config."
                )
        elif not self.workflow.run_endstate_method:
            # Reusing a finished run's endstates: the endstate trajectories must be given explicitly,
            # because the coordinate files are single starting frames.
            files = self.endstate_files
            for leg in ("complex", "ligand"):
                traj = getattr(files, f"{leg}_endstate_trajectory")
                parm = getattr(files, f"{leg}_parameter_filename")
                if traj is None or parm is None:
                    raise ValueError(
                        f"run_endstate_method: False with endstate_method "
                        f"'{self.endstate_method.endstate_method_type}' needs "
                        f"{leg}_endstate_trajectory and {leg}_parameter_filename"
                    )
                n_frames = pt.iterload(str(traj), str(parm)).n_frames
                if n_frames < 2:
                    raise ValueError(
                        f"{leg}_endstate_trajectory {traj} has {n_frames} frame(s) for {parm} "
                        "(atom-count mismatch, or not a trajectory)"
                    )

    def _valid_amber_masks(self):
        """
        Validates that the provided AMBER masks correctly partition the complex into ligand and receptor atoms.
        """
        # Count atoms after stripping masks
        ligand_natoms = pt.strip(self.complex_pytraj_trajectory, self.amber_masks.receptor_mask).n_atoms
        receptor_natoms = pt.strip(self.complex_pytraj_trajectory, self.amber_masks.ligand_mask).n_atoms
        total_atoms = self.complex_pytraj_trajectory.n_atoms

        # Load parameter data to help with user-friendly reporting
        parm = pmd.amber.AmberFormat(self.endstate_files.complex_parameter_filename)
        residue_labels = parm.parm_data["RESIDUE_LABEL"]

        if total_atoms != ligand_natoms + receptor_natoms:
            raise RuntimeError(
                f"The sum of ligand and receptor atoms does not equal the total number of atoms in the complex.\n"
                f"  Ligand atoms     : {ligand_natoms}\n"
                f"  Receptor atoms   : {receptor_natoms}\n"
                f"  Total (expected) : {total_atoms}\n\n"
                f"Check your AMBER masks:\n"
                f"  Ligand mask  : '{self.amber_masks.ligand_mask}'\n"
                f"  Receptor mask: '{self.amber_masks.receptor_mask}'\n\n"
                f"Residue labels from parameter file:\n"
                f"  {residue_labels}"
            )

    def _remd_target_temperature(self):
        """
        Validates that the target temperature specified for analysis exists in the REMD temperature ladder.
        """
        if self.endstate_method.endstate_method_type == "remd":
            target_temp = self.intermediate_args.temperature
            available_temps = self.endstate_method.remd_args.temperatures

            if target_temp not in available_temps:
                raise RuntimeError(
                    f"The specified target temperature {target_temp} K is not present in the REMD temperature list.\n"
                    f"Available REMD temperatures: {available_temps}\n"
                    f"Please ensure the analysis temperature is included in the REMD schedule, as it will be used "
                    f"to extract the replica trajectory closest to this value."
                )

    @classmethod
    def from_config(
        cls: Type["Config"],
        user_config: dict,
        ignore_unique_naming: bool = False
    ) -> "Config":
        """
        Constructs a Config object from a user-provided configuration dictionary.

        Parameters
        ----------
        user_config : dict
            Dictionary containing all simulation configuration blocks.
        ignore_unique_naming : bool, optional
            Whether to skip enforcing unique restraint filenames. Defaults to False.

        Returns
        -------
        Config
            Fully initialized Config instance.
        """
        return cls(
            workflow=Workflow.from_config(user_config),
            system_settings=SystemSettings.from_config(user_config["hardware_parameters"]),
            endstate_files=ParameterFiles.from_config(user_config["endstate_parameter_files"]),
            num_cores_per_system=NumberOfCoresPerSystem.from_config(user_config["number_of_cores_per_system"]),
            amber_masks=AmberMasks.from_config(user_config["AMBER_masks"]),
            endstate_method=EndStateMethod.from_config(user_config["workflow"]),
            intermediate_args=IntermediateStateArgs.from_config(
                user_config["workflow"]["intermediate_states_arguments"]
            ),
            inputs={},       # Placeholder; can be populated post-init
            restraints={},   # Placeholder; can be populated post-init
        )

    @staticmethod
    def _resolve_restraint_atoms(topology, given, fallback):
        """Resolve a restraint group to 0-based atom indices.

        Parameters
        ----------
        topology : pytraj.Topology
            Topology the mask is evaluated against.
        given : list of int, str, or None
            Explicit indices, an AMBER mask, or None to use `fallback`.
        fallback : array_like of int
            Selection used when `given` is None.

        Returns
        -------
        list of int
            0-based atom indices.

        Raises
        ------
        ValueError
            If a supplied mask selects no atoms.
        """
        if given is None:
            selection = fallback
        elif isinstance(given, str):
            selection = topology.select(given)
            if selection is None or len(selection) == 0:
                raise ValueError(f"restraint mask {given!r} selected no atoms")
        else:
            selection = given
        return [int(index) for index in selection]

    def _check_missing_flatbottom_parameters(self):
        """Fill in the flat-bottom restraint groups the config did not supply.

        The receptor side becomes the C-alphas of residues within ``pocket_radius`` of the
        ligand, so the restrained distance is measured from the binding site and not from
        the whole receptor's centre of mass, which leaves the ligand free to sit anywhere
        on the surface at the same radius.
        """
        from implicit_solvent_ddm.pose_clusters import build_pocket_atoms

        flat_bottom = self.endstate_method.flat_bottom
        # a fixed restraint reference defines the site; with endstate_method 0 the complex
        # coordinate is the sampled ensemble, whose frame 0 is not that structure
        reference = self.endstate_files.restraint_reference_coordinate
        if reference is not None:
            trajectory = pt.iterload(str(reference), str(self.endstate_files.complex_parameter_filename))
        else:
            trajectory = self.complex_pytraj_trajectory
        topology = trajectory.top

        # the initial pose defines the site, not wherever the ensemble wandered
        pocket_atoms, ligand_atoms, _ = build_pocket_atoms(
            topology,
            trajectory[0].xyz,
            self.amber_masks.ligand_mask,
            self.amber_masks.receptor_mask,
            radius=flat_bottom.pocket_radius,
        )

        flat_bottom.restrained_receptor_atoms = self._resolve_restraint_atoms(
            topology, flat_bottom.restrained_receptor_atoms, pocket_atoms
        )
        flat_bottom.restrained_ligand_atoms = self._resolve_restraint_atoms(
            topology, flat_bottom.restrained_ligand_atoms, ligand_atoms
        )

    @property
    def complex_pytraj_trajectory(self) -> pt.Trajectory:
        traj = pt.iterload(
            self.endstate_files.complex_coordinate_filename,
            self.endstate_files.complex_parameter_filename,
        )
        return traj

    @property
    def ligand_pytraj_trajectory(self) -> pt.Trajectory:
        return self.complex_pytraj_trajectory[self.amber_masks.ligand_mask]

    @property
    def receptor_pytraj_trajectory(self) -> pt.Trajectory:
        return self.complex_pytraj_trajectory[self.amber_masks.receptor_mask]

    def get_receptor_ligand_topologies(self):
        """
        Extracts receptor and ligand topologies from the complex structure using AMBER masks.

        Writes parameter (.parm7) and coordinate (.ncrst) files if not already provided,
        and updates `endstate_files` with their absolute paths.
        """
        self.tempdir = tempfile.TemporaryDirectory()
        tempdir_path = Path(self.tempdir.name)

        # Handle receptor
        if self.endstate_files.receptor_parameter_filename is None:
            receptor_traj = self.complex_pytraj_trajectory[self.amber_masks.receptor_mask]
            receptor_basename = "receptor_system" #self.amber_masks.receptor_mask.strip(":")
            receptor_prefix = tempdir_path / receptor_basename

            pt.write_parm(str(receptor_prefix.with_suffix(".parm7")), receptor_traj.top)
            pt.write_traj(str(receptor_prefix.with_suffix(".ncrst")), receptor_traj)

            self.endstate_files.receptor_parameter_filename = str(receptor_prefix.with_suffix(".parm7").resolve())
            self.endstate_files.receptor_coordinate_filename = str(receptor_prefix.with_suffix(".ncrst.1").resolve())

        # Handle ligand
        if self.endstate_files.ligand_parameter_filename is None:
            ligand_traj = self.complex_pytraj_trajectory[self.amber_masks.ligand_mask]
            ligand_basename = "ligand_system" #self.amber_masks.ligand_mask.strip(":")
            ligand_prefix = tempdir_path / ligand_basename

            pt.write_parm(str(ligand_prefix.with_suffix(".parm7")), ligand_traj.top)
            pt.write_traj(str(ligand_prefix.with_suffix(".ncrst")), ligand_traj)

            self.endstate_files.ligand_parameter_filename = str(ligand_prefix.with_suffix(".parm7").resolve())
            self.endstate_files.ligand_coordinate_filename = str(ligand_prefix.with_suffix(".ncrst.1").resolve())

        # Ensure filenames are unique if needed
        if not self.endstate_files.ignore_unique_naming:
            self.endstate_files._create_unique_fileID()


def workflow(job, config: Config):
    tempdir = job.fileStore.getLocalTempDir()

    job.fileStore.readGlobalFile(
        config.endstate_files.complex_coordinate_filename,
        userPath=os.path.join(
            tempdir, os.path.basename(config.endstate_files.complex_coordinate_filename)
        ),
    )
    return 1


if __name__ == "__main__":
    import yaml

    options = Job.Runner.getDefaultOptions("./toilWorkflowRun")
    options.logLevel = "OFF"
    options.clean = "always"
    with open(
        "script_examples/config_files/basic_md_config.yaml"
    ) as fH:
        yaml_config = yaml.safe_load(fH)

    with Toil(options) as toil:
        config = Config.from_config(yaml_config)
        # # print(config)
        # # config.endstate_files.get_inital_coordinate()
        # if config.endstate_method.endstate_method_type != 0:
        #     config.get_receptor_ligand_topologies()
        # else:
        #     config.endstate_files.get_inital_coordinate()
        #     config.intermediate_args.toil_import_user_restriants(toil=toil)

        # config.endstate_files.toil_import_parmeters(toil=toil)
        # config.endstate_method.remd_args.toil_import_replica_mdin(toil=toil)
        config.intermediate_args.toil_import_user_mdin(toil=toil)
        print(config.intermediate_args.mdin_intermediate_file)
        print(config.intermediate_args)
        print(config.endstate_method.remd_args)

        # config.endstate_method.remd_args.toil_import_replica_mdins(toil=toil)
        # boresch_p = list(config.boresch_parameters.__dict__.values())

        # toil.start(Job.wrapJobFn(workflow, config))
        # print(config.intermediate_args)
