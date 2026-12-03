import warnings
from typing import Literal, cast, final

import numpy as np
from scipy.integrate import IntegrationWarning, quad

from ...compounds import CompoundEnsemble
from ...density import DensityModel
from ...ensembles.wigner_dyson_ensemble import WignerDysonEnsemble
from ...grids import to_increasing_energy_grid
from ...validators import validate_array
from .transmission_prediction import DIAGNOSTIC_COLUMNS, TransmissionPrediction

type RealSeries = np.ndarray[tuple[int], np.dtype[np.floating]]
type RealCurves = np.ndarray[tuple[int, int], np.dtype[np.floating]]


def _arguments(
    energies: np.ndarray,
    compound: CompoundEnsemble,
    channel_indices: tuple[int, ...] | None,
) -> tuple[np.ndarray, tuple[int, ...]]:
    values = np.asarray(energies, dtype=float)
    energies = (
        values.copy()
        if values.shape == (1,) and np.isfinite(values).all()
        else to_increasing_energy_grid(values)
    )
    indices = (
        tuple(range(compound.num_open_channels))
        if channel_indices is None
        else tuple(channel_indices)
    )
    if (
        not indices
        or any(
            isinstance(i, (bool, np.bool_))
            or not isinstance(i, (int, np.integer))
            or not 0 <= i < compound.num_open_channels
            for i in indices
        )
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Selected channel indices must be distinct valid integers.")
    return energies, indices


def _semicircle_components(
    energies: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore"):
        scaled_energies = np.asarray(energies, dtype=float) / radius
    bulk = np.abs(scaled_energies) < 1
    bulk_density_factor = np.zeros_like(scaled_energies)
    bulk_density_factor[bulk] = np.sqrt(
        (1 - np.abs(scaled_energies[bulk])) * (1 + np.abs(scaled_energies[bulk]))
    )
    boundary_values = scaled_energies.astype(complex) - 1j * bulk_density_factor
    outside = ~bulk
    inverse = 1 / scaled_energies[outside]
    boundary_values[outside] = inverse / (
        1 + np.sqrt(np.maximum(0, (1 - np.abs(inverse)) * (1 + np.abs(inverse))))
    )
    return boundary_values, bulk_density_factor


def _coupling_ratios(
    couplings: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore"):
        scaled = couplings / np.sqrt(radius)
    weak = scaled <= 1
    ratio = np.empty_like(scaled)
    ratio[weak] = scaled[weak] ** 2
    ratio[~weak] = (1 / scaled[~weak]) ** 2
    return ratio, weak


def semicircle_weisskopf(
    *, energies: np.ndarray, compound: CompoundEnsemble
) -> np.ndarray:
    if not isinstance(compound.ensemble, WignerDysonEnsemble):
        raise TypeError("Analytic Weisskopf normalization requires a Gaussian ensemble.")
    values = np.asarray(energies, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Weisskopf energies must be finite.")
    _, root = _semicircle_components(values, compound.ensemble.spectral_radius)
    strengths, counts = np.unique(compound.couplings, return_counts=True)
    ratios, _ = _coupling_ratios(strengths, compound.ensemble.spectral_radius)
    result = np.zeros_like(values)
    for ratio, count in zip(ratios, counts, strict=True):
        result += count * (4 * ratio * root / (1 + ratio * ratio + 2 * ratio * root))
    return result / (2 * np.pi)


def _semicircle_prediction(
    energies: np.ndarray, compound: CompoundEnsemble, indices: tuple[int, ...]
) -> TransmissionPrediction:
    ensemble = compound.ensemble
    h, root = _semicircle_components(energies, ensemble.spectral_radius)
    ratio, weak = _coupling_ratios(
        compound.couplings[list(indices)], ensemble.spectral_radius
    )
    ratio = ratio[:, None]
    base = np.where(weak[:, None], 1.0, ratio)
    coefficient = np.where(weak[:, None], ratio, 1.0)
    optical = 1j * coefficient * h[None, :]
    mean = (base - optical) / (base + optical)
    transmission = 4 * ratio * root / (1 + ratio * ratio + 2 * ratio * root)
    diagnostics = np.zeros((len(energies), len(DIAGNOSTIC_COLUMNS)))
    adjustment = {"GOE": 1, "BdGC": 1, "GSE": -1, "BdGD": -1}.get(ensemble.initialism, 0)
    diagnostics[:, 6] = (1 + adjustment / ensemble.dimension) / 4
    diagnostics[:, 7] = 1 / 4
    return TransmissionPrediction(mean, transmission, diagnostics, "semicircle-optical")


@final
class PreparedTransmission:
    def __init__(
        self,
        compound: CompoundEnsemble,
        *,
        reduce_sectors: bool = True,
        reference_model: Literal["ensemble", "semicircle-optical"] = "ensemble",
    ):
        from .transmission_covariance import prepare_aperture

        if reference_model not in ("ensemble", "semicircle-optical"):
            raise ValueError(f"Unknown transmission reference model: {reference_model}.")
        if reference_model == "semicircle-optical" and not isinstance(
            compound.ensemble, WignerDysonEnsemble
        ):
            raise ValueError(
                "The semicircle optical comparison requires a Gaussian ensemble."
            )
        self.compound = compound
        self.algebra = (
            None
            if reference_model == "semicircle-optical"
            else prepare_aperture(compound, reduce_sectors=reduce_sectors)
        )

    def predict(
        self, *, energies: np.ndarray, channel_indices: tuple[int, ...] | None = None
    ) -> TransmissionPrediction:
        energies, indices = _arguments(energies, self.compound, channel_indices)
        if self.algebra is None:
            return _semicircle_prediction(energies, self.compound, indices)
        from .transmission_closure import solve_transmission_closure

        return solve_transmission_closure(
            energies=energies,
            compound=self.compound,
            channel_indices=indices,
            _algebra=self.algebra,
        )


def predict_transmission(
    *,
    energies: RealSeries,
    compound: CompoundEnsemble,
    channel_indices: tuple[int, ...] | None = None,
    reduce_sectors: bool = True,
    reference_model: Literal["ensemble", "semicircle-optical"] = "ensemble",
) -> TransmissionPrediction:
    energies, indices = _arguments(energies, compound, channel_indices)
    return PreparedTransmission(
        compound, reduce_sectors=reduce_sectors, reference_model=reference_model
    ).predict(energies=energies, channel_indices=indices)


def weight_resolvent(*, energies: RealSeries, density: DensityModel) -> RealSeries:
    lower, upper = density.support
    values = np.empty(len(energies), dtype=np.float64)

    def weight(energy: float) -> float:
        value = float(cast(np.floating, density.weight_pdf(np.array([energy]))[0]))
        if not np.isfinite(value) or value < 0:
            raise ValueError("Spectral weight density must be finite and nonnegative.")
        return value

    def integrand(x: float, energy: float) -> float:
        return weight(x) / (energy - x)

    for index, energy_value in enumerate(energies):
        energy = float(energy_value)
        if energy in (lower, upper) and weight(energy) > 0:
            values[index] = -np.inf if energy == lower else np.inf
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            try:
                if lower < energy < upper:
                    integral, _ = quad(
                        weight,
                        lower,
                        upper,
                        weight="cauchy",
                        wvar=energy,
                        epsabs=1e-9 / density.support_radius,
                        epsrel=1e-8,
                        limit=200,
                    )

                    values[index] = -integral
                else:
                    values[index], _ = quad(
                        integrand,
                        lower,
                        upper,
                        args=(energy,),
                        epsabs=1e-9 / density.support_radius,
                        epsrel=1e-8,
                        limit=200,
                    )
            except IntegrationWarning as exc:
                raise RuntimeError(
                    f"Spectral principal-value integration failed at E={energy}.",
                ) from exc

        if not np.isfinite(cast(np.floating, values[index])):
            raise RuntimeError(
                f"Spectral principal-value integration is nonfinite at E={energy}.",
            )

    return values


def theoretical_transmission_coefficients(
    *, energies: RealSeries, density: DensityModel, couplings: RealSeries
) -> RealCurves:
    energies = to_increasing_energy_grid(energies)
    couplings = np.asarray(couplings, dtype=np.float64)
    if couplings.ndim != 1 or not np.all(np.isfinite(couplings) & (couplings >= 0)):
        raise ValueError("Couplings must be a finite, nonnegative one-dimensional array.")

    spectral_weight = np.asarray(density.weight_pdf(energies), dtype=np.float64)
    validate_array(spectral_weight, shape=energies.shape, dtype=np.floating)
    if np.any(spectral_weight < 0):
        raise ValueError("Spectral weight density must be nonnegative.")

    curves = np.zeros((len(couplings), len(energies)), dtype=np.float64)
    open_channels = np.flatnonzero(couplings > 0)
    positive_density = np.flatnonzero(spectral_weight > 0)
    if not len(open_channels) or not len(positive_density):
        return curves

    resolvent = weight_resolvent(energies=energies[positive_density], density=density)
    gamma = couplings[open_channels, None] ** 2 / (2 * np.pi)
    kappa = np.pi**2 * gamma * spectral_weight[None, positive_density]
    curves[np.ix_(open_channels, positive_density)] = (
        4 * kappa / ((1 + kappa) ** 2 + (np.pi * gamma * resolvent[None, :]) ** 2)
    )
    return curves
