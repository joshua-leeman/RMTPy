from .base_ensemble import RandomMatrixEnsemble
from .bdgc import BogoliubovDeGennesCEnsemble, build_bdgc_matrix
from .bdgd import BogoliubovDeGennesDEnsemble, build_bdgd_matrix
from .goe import GaussianOrthogonalEnsemble, build_goe_matrix
from .gse import GaussianSymplecticEnsemble, build_gse_matrix
from .gue import GaussianUnitaryEnsemble, build_gue_matrix
from .many_body_ensemble import ManyBodyEnsemble
from .poisson_ensemble import PoissonEnsemble
from .syk_model import SachdevYeKitaevEnsemble
from .wigner_dyson_ensemble import WignerDysonEnsemble

MATRIX_BUILDERS = {
    "GOE": build_goe_matrix,
    "GUE": build_gue_matrix,
    "GSE": build_gse_matrix,
    "BdGC": build_bdgc_matrix,
    "BdGD": build_bdgd_matrix,
}

RME = RandomMatrixEnsemble
BdGC = BogoliubovDeGennesCEnsemble
BdGD = BogoliubovDeGennesDEnsemble
GOE = GaussianOrthogonalEnsemble
GSE = GaussianSymplecticEnsemble
GUE = GaussianUnitaryEnsemble
MBE = ManyBodyEnsemble
Poisson = PoissonEnsemble
SYK = SachdevYeKitaevEnsemble
WDE = WignerDysonEnsemble

__all__ = [
    "RandomMatrixEnsemble",
    "BogoliubovDeGennesCEnsemble",
    "BogoliubovDeGennesDEnsemble",
    "GaussianOrthogonalEnsemble",
    "GaussianSymplecticEnsemble",
    "GaussianUnitaryEnsemble",
    "ManyBodyEnsemble",
    "PoissonEnsemble",
    "SachdevYeKitaevEnsemble",
    "WignerDysonEnsemble",
    "RME",
    "BdGC",
    "BdGD",
    "GOE",
    "GSE",
    "GUE",
    "MBE",
    "Poisson",
    "SYK",
    "WDE",
]
