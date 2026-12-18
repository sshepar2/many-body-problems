from typing import Tuple, Sequence
from dataclasses import dataclass

@dataclass
class WaveFunctionConfig:
    """Configuration for a wave function.

    Attributes:
        n_electrons: Number of each electron spin type (n_up, n_down).
        n_atoms: Number of atoms.
        charges: Charges on each nuclei.
        n_dim: Number of real-space dimensions of physical system.
        n_determinants: Number of determinants used in wave function.
        full_det: Maintain full Slater matrix (as opposed to spin-separated)
            when calculating determinants.
        en_poly_order: Order of the polynomial expansion to include in
            electron-nuclear Jastrow.
        ee_poly_order: Order of the polynomial expansion to include in
            electron-electron Jastrow.
        features_en: [ 'raw' | 'squared' | 'smooth' ]
            Functional form of electron-nucleus features. 'squared' / 'smooth'
            avoid conflicts with Jastrow electron-nucleus cusp conditions.
        features_train_b: Train feature smoothing parameter b.
        hidden_dims: Shape and depth of linear layers of the neural network.
        bias_orbital: Add a bias param to the output of the orbital layers.
        init_orbitals_as_constant: Initially sets the outputs of orbital
            layer equal, 1/noutputs.
        envelope_type: [ None | 'exp' | 'smooth_exp' | 'gaussian' ]
            Apply an envelope function to the orbitals. Usually necessary
            to learn orbital localization. 'smooth_exp' and 'gaussian' avoid
            conflicts with Jastrow cusp conditions.
        envelope_nodeless: Envelope function will not introduce nodes.
        envelope_train_b: Train envelope smoothing parameter, b.
        tie_spin_orbitals: Use only one orbital head per pair of up/down
            electrons (closed-shell). Input features are still distinct for
            each spin type.
        checkpoint_load_path: Path to '.pt' checkpoint file to be loaded.
    """

    # System
    n_electrons: Tuple[int, int]
    # TODO: remove n_atoms, add atom positions and determine from len
    n_atoms: int
    charges: Sequence[int]
    n_dim: int = 3

    # Determinants
    n_determinants: int = 1
    full_det: bool = False

    # Jastrow
    en_poly_order: int = None   # combine into (en, ee) remove one
    en_scaled: bool = True      # combine into (en, ee) remove one
    ee_poly_order: int = None
    ee_scaled: bool = True

    # Feature
    # this is used in the SymmetricLayers class, requires:
    # full_det=False, tie_spin_orbitals=True, and config.electrons=(1,1)
    # ensures spatial exchange symmetry e.g. He, H2 molecule
    # or any two electron singlet ground-states
    two_electron_singlet: bool = False
    # TODO: implement CSFs with backflow

    # Orbital
    features_en: str = 'raw'    # combine into (en, ee) remove one
    features_en_train_b: bool = False  # combine into (en, ee) remove one
    features_ee: str = 'raw'
    features_ee_train_b: bool = False
    hidden_dims: Tuple[Tuple[int, int], ...] = ((256, 32),(256, 32),(256, 32))
    bias_orbitals: bool = False  # REMOVE
    init_orbitals_as_constant: bool = False  # REMOVE
    envelope_type: str = None
    envelope_nodeless: bool = True
    envelope_train_b: bool = False
    # shares parameters between up/down spin, not input features
    tie_spin_orbitals: bool = False

    checkpoint_load_path: str = None  # TODO: move to CheckpointConfig

    def __post_init__(self):
        if any(n < 0 for n in self.n_electrons):
            raise ValueError(
                f"Electron counts cannot be negative:\n"
                "    WaveFunctionConfig.n_electrons {self.n_electrons}"
            )
        if self.n_determinants < 1:
            raise ValueError(
                f"Number of determinants must be positive:\n"
                "    WaveFunctionConfig.n_determinants {self.n_determinants}"
            )
        # TODO: etc...

@dataclass
class VmcConfig:
    """Configuration for variational Monte Carlo optimization

    Attributes:
        seed: Seed to fix random number generator for sample initialization.
        n_walkers: Number of walkers to use in the VMC calculation.
        n_steps: Number of samples in a block.
        n_blocks: Number of blocks to sample per epoch.
        epochs: Number of epochs (optimization steps) for the optimization.
        block_ramp: Number controlling how n_blocks increases from epoch
            to epoch, calculated as int(n_blocks*block_ramp**epoch).
        met_step: Step size to take during Metropolis sampling.
        n_therm: Number of samples burned for equilibration. Applies initially
            then half of this value before each following epoch.
        freeze: [ () | 'symmetric_layers', 'ci', 'orbital', 'jastrow' ]
            Specifies wave function parameters to freeze during optimization.
        optimizer: [ 'adam' | 'sgd' | 'sr' | 'minsr' ]
            Optimizer to use in calculation.
        lr: Learning rate. A None default is intentionally supported so if an
            optimizer is loaded from a checkpoint file the stored lr is used.
        scheduler: Enables torch.optim.lr_scheduler.ExponentialLR scheduler.
        gamma: Gamma value for the scheduler.
        print_autocorr: Performs and prints autocorrelation analysis.
        checkpoint_save_path: Path to save the checkpoint '.pt' file 
            containing the wave function object and calculation results.
    """

    # Sampling
    seed: int = None
    n_walkers: int = 1
    n_steps: int = 50
    n_blocks: int = 20
    epochs: int = 10
    block_ramp: float = 1.0
    met_step: float = 0.5
    n_therm: int = 200

    # Optimizer
    freeze: Sequence[str] = ()  # TODO: move to OptimizerConfig
    optimizer: str = 'adam'
    lr: float | None = None
    scheduler: bool = False     # TODO: store in checkpoint
    gamma: float = 1.0

    # Printing
    print_autocorr: bool = False  # TODO: move to PrintConfig

    checkpoint_save_path: str = None  # TODO: move to CheckpointConfig

