"""srcm-lite: the Spatial Regime Conversion Method (SRCM) in 1D, with the method's
current settings (the conversion balance, the clean-up sweep over continuous sub-particle
mass with first-moment splits, and the Jacobian rule)."""
__version__ = "0.1.0"

from .analysis import (  # noqa: E402
    compute_hde_curves,
    fit_wavespeed,
    front_position,
    hde,
    load_results,
    normalise,
)
from .domain import Domain  # noqa: E402
from .model import SRCMModel  # noqa: E402
from .pde import PDEModel  # noqa: E402
from .results import (  # noqa: E402
    FinalResult,
    PDEResults,
    ResultsIO,
    SimulationResults,
    TrajectoryResults,
)

__all__ = ["SRCMModel", "PDEModel", "Domain", "ResultsIO",
           "SimulationResults", "TrajectoryResults", "FinalResult", "PDEResults",
           "load_results", "compute_hde_curves",
           "front_position", "fit_wavespeed", "hde", "normalise", "__version__"]
