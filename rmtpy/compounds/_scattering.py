import numpy as np
import scipy.linalg


class ReactionMatrixWorkspace:
    def __init__(
        self,
        shape: tuple[int, int, int],
        dimension: int,
        dtype: np.dtype[np.complexfloating],
        *,
        complex_energies: bool,
    ):
        resolvent_dtype = (
            dtype if complex_energies else np.empty(1, dtype=dtype).real.dtype
        )
        self.resolvent = np.empty((shape[0], dimension), dtype=resolvent_dtype, order="C")
        self.reaction = np.empty(shape, dtype=dtype, order="C")

    def evaluate(
        self,
        energies: np.ndarray,
        levels: np.ndarray,
        rotated_coupling: np.ndarray,
        rotated_conjugated_coupling: np.ndarray,
        *,
        squared: bool = False,
    ) -> np.ndarray:
        _ = np.subtract(energies[:, None], levels[None, :], out=self.resolvent)
        _ = np.reciprocal(self.resolvent, out=self.resolvent)
        if squared:
            _ = np.square(self.resolvent, out=self.resolvent)
        _ = np.einsum(
            "da, nd, db -> nab",
            rotated_conjugated_coupling,
            self.resolvent,
            rotated_coupling,
            out=self.reaction,
            optimize=True,
        )
        self.reaction /= 2
        return self.reaction


class ScatteringWorkspace:
    def __init__(
        self,
        shape: tuple[int, int, int],
        dtype: np.dtype,
        *,
        delay: bool = False,
    ):
        self.denominator = np.empty(shape, dtype=dtype)
        self.adjoint = np.empty(shape, dtype=dtype)
        self.rhs = np.empty(shape, dtype=dtype) if delay else None
        self.diagonal = np.arange(shape[-1])

    def scattering(
        self,
        reaction: np.ndarray,
        scale_squared: float = 1.0,
    ) -> np.ndarray:
        self._prepare(reaction, scale_squared, 1j)
        _ = np.multiply(reaction, -1j * scale_squared, out=self.adjoint)
        self.adjoint[:, self.diagonal, self.diagonal] += 1
        amplitudes = scipy.linalg.solve(
            self.denominator,
            self.adjoint,
            overwrite_a=True,
            overwrite_b=True,
            check_finite=False,
        )

        if not np.isfinite(amplitudes).all():
            raise np.linalg.LinAlgError("Nonfinite scattering amplitudes")
        return amplitudes

    def wigner_smith(
        self,
        reaction: np.ndarray,
        reaction_2: np.ndarray,
        scale_squared: float = 1.0,
    ) -> np.ndarray:
        self._prepare(reaction, scale_squared, -1j)
        _ = np.conjugate(self.denominator.swapaxes(-1, -2), out=self.adjoint)
        if self.rhs is None or reaction_2.shape != self.denominator.shape:
            raise ValueError(
                "A matching delay workspace and second reaction matrix are required."
            )
        _ = np.multiply(reaction_2, scale_squared, out=self.rhs)
        left = scipy.linalg.solve(
            self.denominator,
            self.rhs,
            overwrite_a=True,
            overwrite_b=True,
            check_finite=False,
        )
        q = scipy.linalg.solve(
            self.adjoint.swapaxes(-1, -2),
            left.swapaxes(-1, -2),
            overwrite_a=True,
            overwrite_b=True,
            check_finite=False,
        )
        if not np.isfinite(q).all():
            raise np.linalg.LinAlgError("Nonfinite delay matrix")
        return q.swapaxes(-1, -2) + q.conj()

    def delays(
        self,
        reaction: np.ndarray,
        reaction_2: np.ndarray,
        scale_squared: float = 1.0,
    ) -> np.ndarray:
        return np.linalg.eigvalsh(self.wigner_smith(reaction, reaction_2, scale_squared))

    def _prepare(
        self,
        reaction: np.ndarray,
        scale_squared: float,
        sign: complex,
    ) -> None:
        if not np.isfinite(reaction).all():
            raise np.linalg.LinAlgError("Nonfinite reaction matrix")
        if reaction.shape != self.denominator.shape:
            raise ValueError(
                f"Reaction matrices must have shape {self.denominator.shape}."
            )
        _ = np.multiply(reaction, sign * scale_squared, out=self.denominator)
        self.denominator[:, self.diagonal, self.diagonal] += 1
