"""srcm-lite: a small, readable reference implementation of the Spatial Regime
Conversion Method (SRCM) in 1D, for the paper. The full library is srcm."""
__version__ = "0.1.0"

from .analysis import fit_wavespeed, front_position, hde, normalise  # noqa: E402
from .domain import Domain  # noqa: E402
from .model import SRCMModel  # noqa: E402
from .results import Results, ResultsIO, load  # noqa: E402

__all__ = ["SRCMModel", "Domain", "Results", "ResultsIO", "load",
           "front_position", "fit_wavespeed", "hde", "normalise", "__version__"]
