import json
import math
import tempfile
import unittest
from collections.abc import Callable
from functools import partial
from itertools import product
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.conversion import RMT_CONVERTER, SourceDict
from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, Poisson
from rmtpy.ensembles.many_body_ensemble import ManyBodyEnsemble
from rmtpy.fermions import MajoranaFermionBasis
from rmtpy.serialization import json_value, unwrap_json_value
from rmtpy.simulations import (
    TimeDelayStatisticsSimulation,
    TransmissionCoefficientsSimulation,
)
from rmtpy.simulations.transmission_coefficients.transmission_coefficients import (
    TransmissionCoefficientsPlot,
)
from slurm.configuration import ScientificSpec


def compound_cases() -> tuple[tuple[type[CompoundEnsemble], ManyBodyEnsemble], ...]:
    return (
        *(
            (CompoundEnsemble, source(num_majoranas=8, seed=81))
            for source in (GOE, GUE, GSE, BdGC, BdGD)
        ),
        (PoissonCompoundEnsemble, Poisson(num_majoranas=8, seed=81)),
        (SYKCompoundEnsemble, SYK(num_majoranas=8, q=4, seed=81)),
    )


class ChannelSelectionTests(unittest.TestCase):
    def test_exactly_one_selector_is_required_before_allocating_couplings(self) -> None:
        for cls, ensemble in compound_cases():
            create = cast(Callable[..., CompoundEnsemble], cls)
            for parameters in (
                {},
                {"num_free_complex_fermions": None, "num_open_channels": None},
                {"num_free_complex_fermions": 2, "num_open_channels": 6},
            ):
                with (
                    self.subTest(cls=cls.__name__, parameters=parameters),
                    patch("rmtpy.compounds.base_compound.np.full") as allocate,
                ):
                    with self.assertRaisesRegex(ValueError, "exactly one"):
                        create(ensemble=ensemble, **parameters)
                    allocate.assert_not_called()

    def test_selector_modes_counts_and_coupling_strengths(self) -> None:
        for cls, ensemble in compound_cases():
            create = cast(
                Callable[..., CompoundEnsemble],
                partial(cls, symmetry_preserving_contacts=False),
            )
            with self.subTest(cls=cls.__name__, source=type(ensemble).__name__):
                exact = create(ensemble=ensemble, num_free_complex_fermions="2")
                self.assertEqual(exact.num_free_complex_fermions, 2)
                self.assertEqual(exact.num_open_channels, 6)
                for count in (1, np.int64(3), ensemble.dimension):
                    direct = create(
                        ensemble=ensemble,
                        num_open_channels=count,
                        num_free_complex_fermions=None,
                    )
                    self.assertIsNone(direct.num_free_complex_fermions)
                    self.assertIs(type(direct.num_open_channels), int)
                    self.assertEqual(direct.num_open_channels, count)
                    np.testing.assert_array_equal(
                        direct.couplings,
                        np.full(count, math.sqrt(ensemble.spectral_radius)),
                    )
                    scaled = attrs.evolve(direct, couplings=0.7)
                    np.testing.assert_array_equal(scaled.couplings, np.full(count, 0.7))
                explicit = create(
                    ensemble=ensemble, num_open_channels=3, couplings=[0, 0.4, 0.8]
                )
                np.testing.assert_array_equal(explicit.couplings, [0, 0.4, 0.8])
                with self.assertRaisesRegex(ValueError, "shape"):
                    create(ensemble=ensemble, num_open_channels=3, couplings=[0.4, 0.8])

    def test_channel_counts_reject_invalid_types_and_ranges(self) -> None:
        for cls, ensemble in compound_cases():
            create = cast(Callable[..., CompoundEnsemble], cls)
            for count in (True, np.bool_(False), 1.0, 2.5, np.float64(3), "3", [3]):
                with (
                    self.subTest(cls=cls.__name__, count=count),
                    self.assertRaises(TypeError),
                ):
                    create(ensemble=ensemble, num_open_channels=count)
            for count in (-1, 0, ensemble.dimension + 1):
                with (
                    self.subTest(cls=cls.__name__, count=count),
                    patch("rmtpy.compounds.base_compound.np.full") as allocate,
                ):
                    with self.assertRaisesRegex(ValueError, "dimension"):
                        create(ensemble=ensemble, num_open_channels=count)
                    allocate.assert_not_called()
            for count in (-1, 5):
                with self.subTest(fermions=count), self.assertRaises(ValueError):
                    create(ensemble=ensemble, num_free_complex_fermions=count)

    def test_direct_channels_use_existing_basis_for_nonfermionic_compounds(self) -> None:
        for cls, ensemble in compound_cases()[:-1]:
            create = cast(
                Callable[..., CompoundEnsemble],
                partial(cls, symmetry_preserving_contacts=False),
            )
            with self.subTest(source=type(ensemble).__name__):
                # Three channels are not a binomial count for four complex modes.
                direct = create(
                    ensemble=ensemble, num_open_channels=3, couplings=[0.4, 0.7, 1.0]
                )
                control = attrs.evolve(ensemble)
                values, vectors = next(
                    control.eigsys_stream((1,), use_complex_dtype=True)
                )
                projected = vectors[:3].conj().T * direct.couplings
                expected = np.abs(projected) ** 2
                np.testing.assert_allclose(
                    next(direct.partial_widths_stream((1,))), expected, atol=1e-11
                )
                self.assertEqual(values.size, direct.ensemble.dimension)

    def test_syk_ordering_symmetries_and_dense_scattering_references(self) -> None:
        cases = (
            (6, 2, True, [(), (0, 1), (0, 2)]),
            (10, 4, True, [(), (0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3)]),
            (10, 4, False, [(0,), (1,), (2,), (3,), (4,), (0, 1, 2), (0, 1, 3)]),
            (8, 4, True, [(), (0, 1), (0, 2), (0, 3)]),
            (8, 4, False, [(0,), (1,), (2,), (3,), (0, 1, 2), (0, 1, 3)]),
            (12, 4, True, [(), (0, 1), (0, 2), (0, 3)]),
            (12, 4, False, [(0,), (1,), (2,), (3,), (4,), (5,), (0, 1, 2), (0, 1, 3)]),
        )
        for (majoranas, q, even, occupations), dtype in product(
            cases, ("complex64", "complex128")
        ):
            with self.subTest(majoranas=majoranas, even=even, dtype=dtype):
                ensemble = SYK(
                    num_majoranas=majoranas,
                    q=q,
                    is_even_parity=even,
                    dtype=dtype,
                    seed=17,
                )
                count = len(occupations)
                strengths = np.linspace(0.4, 0.9, count)
                compound = SYKCompoundEnsemble(
                    symmetry_preserving_contacts=False,
                    ensemble=ensemble,
                    num_open_channels=count,
                    couplings=strengths,
                )
                basis = ensemble.majorana_fermion_basis
                columns = []
                for indices in occupations:
                    # Dense products independently specify the expected Fock states.
                    operator = np.eye(basis.dimension, dtype=np.complex128)
                    for index in indices:
                        operator = operator @ basis.complex_fermions[1][index].toarray()
                    state = operator @ basis.vacuum_state.toarray()
                    columns.append(state[basis.parity_block_slice[0], 0])
                expected_columns = np.column_stack(columns)
                expected_columns *= strengths
                conjugated = compound.conjugated_coupling_matrix.toarray()
                tolerance = 3e-6 if dtype == "complex64" else 1e-11
                self.assertEqual(conjugated.shape, (count, ensemble.dimension))
                self.assertIn(
                    conjugated.dtype, (ensemble.real_dtype, ensemble.complex_dtype)
                )
                np.testing.assert_allclose(
                    conjugated, expected_columns.conj().T, atol=tolerance
                )
                hamiltonian = attrs.evolve(ensemble).generate_matrix(
                    index=1, use_complex_dtype=True
                )
                expected_effective = (
                    hamiltonian - 0.5j * expected_columns @ expected_columns.conj().T
                )
                np.testing.assert_allclose(
                    compound.generate_effective_hamiltonian(index=1),
                    expected_effective,
                    atol=tolerance,
                )
                energy = 0.13
                reaction = (
                    0.5
                    * expected_columns.conj().T
                    @ np.linalg.solve(
                        energy * np.eye(ensemble.dimension) - hamiltonian,
                        expected_columns,
                    )
                )
                identity = np.eye(count)
                expected_scattering = np.linalg.solve(
                    identity + 1j * reaction, identity - 1j * reaction
                )
                fresh = attrs.evolve(compound, ensemble=attrs.evolve(ensemble))
                scattering, _ = next(
                    fresh.scattering_matrix_stream((1,), energies=np.array([energy]))
                )
                scattering_tolerance = 3e-5 if dtype == "complex64" else tolerance
                np.testing.assert_allclose(
                    scattering[0],
                    expected_scattering,
                    atol=scattering_tolerance,
                    rtol=scattering_tolerance,
                )

    def test_direct_count_symplectic_channels_are_independent_fock_states(self) -> None:
        ensemble = SYK(seed=123, num_majoranas=12, q=4)
        for count, strengths in ((3, [1, 1, 1]), (4, [1, 2, 1, 1])):
            with self.subTest(count=count):
                compound = SYKCompoundEnsemble(
                    symmetry_preserving_contacts=False,
                    ensemble=ensemble,
                    num_open_channels=count,
                    couplings=strengths,
                )
                coupling = compound.conjugated_coupling_matrix
                np.testing.assert_allclose(
                    (coupling @ coupling.conj().T).toarray(),
                    np.diag(np.asarray(strengths) ** 2),
                )
                compound.validate_canonical_channels()

    def test_basis_direct_count_validates_bounds_and_strength_shape(self) -> None:
        basis = MajoranaFermionBasis(num_majoranas=6)
        for count in (0, 5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                basis.build_conjugated_compound_coupling_matrix_for_channels(
                    num_open_channels=count, coupling_strengths=np.ones(count)
                )
        with self.assertRaisesRegex(ValueError, "shape"):
            basis.build_conjugated_compound_coupling_matrix_for_channels(
                num_open_channels=3, coupling_strengths=np.ones(2)
            )
        for even in (False, True):
            basis = MajoranaFermionBasis(num_majoranas=6, is_even_parity=even)
            coupling = basis.build_conjugated_compound_coupling_matrix_for_channels(
                num_open_channels=4, coupling_strengths=np.ones(4)
            )
            np.testing.assert_allclose(
                (coupling @ coupling.conj().T).toarray(), np.eye(4)
            )

    def test_serialization_and_evolve_retain_only_the_active_selector(self) -> None:
        for (cls, ensemble), selector in product(
            compound_cases(), ({"num_free_complex_fermions": 2}, {"num_open_channels": 3})
        ):
            with self.subTest(cls=cls.__name__, selector=selector):
                compound = cast(Callable[..., CompoundEnsemble], cls)(
                    ensemble=ensemble, symmetry_preserving_contacts=False, **selector
                )
                serialized = cast(SourceDict, RMT_CONVERTER.unstructure(compound))
                json_source = cast(
                    SourceDict,
                    unwrap_json_value(json.loads(json.dumps(json_value(compound)))),
                )
                for source in (serialized, json_source):
                    parameters = cast(dict[str, object], source["parameters"])
                    self.assertEqual(
                        set(parameters)
                        & {"num_free_complex_fermions", "num_open_channels"},
                        set(selector),
                    )
                    self.assertNotIn("_num_open_channels", parameters)
                    restored = CompoundEnsemble.create(source)
                    self.assertEqual(
                        restored.num_free_complex_fermions,
                        compound.num_free_complex_fermions,
                    )
                    self.assertEqual(
                        restored.num_open_channels, compound.num_open_channels
                    )
                    np.testing.assert_array_equal(restored.couplings, compound.couplings)
                evolved = attrs.evolve(compound, couplings=0.7)
                self.assertEqual(
                    evolved.num_free_complex_fermions, compound.num_free_complex_fermions
                )
                self.assertEqual(evolved.num_open_channels, compound.num_open_channels)

    def test_syk_modes_with_equal_counts_have_distinct_states_and_labels(self) -> None:
        ensemble = SYK(seed=123, num_majoranas=6, q=4)
        exact = SYKCompoundEnsemble(
            symmetry_preserving_contacts=False,
            ensemble=ensemble,
            num_free_complex_fermions=2,
        )
        direct = SYKCompoundEnsemble(
            symmetry_preserving_contacts=False, ensemble=ensemble, num_open_channels=3
        )
        self.assertEqual(exact.num_open_channels, direct.num_open_channels)
        self.assertFalse(
            np.array_equal(
                exact.conjugated_coupling_matrix.toarray(),
                direct.conjugated_coupling_matrix.toarray(),
            )
        )
        self.assertIn("Nf_2", exact.source_path.parts)
        self.assertIn("Lambda_3", direct.source_path.parts)
        self.assertNotEqual(exact.to_path, direct.to_path)
        self.assertIn("; 3,", direct.to_latex)
        self.assertNotIn("None", direct.to_latex)
        self.assertNotIn(r"N_\text{f}", direct.to_latex)

    def test_direct_count_sweeps_and_saved_simulations_round_trip(self) -> None:
        for cls, ensemble in compound_cases():
            with self.subTest(source=type(ensemble).__name__):
                compound = cast(Callable[..., CompoundEnsemble], cls)(
                    ensemble=ensemble,
                    num_open_channels=3,
                    couplings=0.7,
                    symmetry_preserving_contacts=False,
                )
                simulation = TimeDelayStatisticsSimulation(
                    compound=compound,
                    realizs=2,
                    energies=[0.13],
                    coupling_multipliers=(0.5, 1.0),
                )
                scaled = simulation.effective_compound(0.5)
                self.assertIsNone(scaled.num_free_complex_fermions)
                self.assertEqual(scaled.num_open_channels, 3)
                np.testing.assert_allclose(scaled.couplings, 0.35)
                simulation.execute()
                with tempfile.TemporaryDirectory() as root:
                    directory = simulation.save(root)
                    restored = TimeDelayStatisticsSimulation.load(directory)
                self.assertEqual(restored.manifest, simulation.manifest)
                self.assertIsNone(restored.compound.num_free_complex_fermions)
                self.assertEqual(restored.compound.num_open_channels, 3)

    def test_plot_labels_use_the_active_selector(self) -> None:
        for selector, label in (
            ({"num_free_complex_fermions": 1}, r"N_\mathrm{f}=1"),
            ({"num_open_channels": 3}, r"\Lambda=3"),
        ):
            compound = CompoundEnsemble(
                ensemble=GUE(seed=123, num_majoranas=8, max_spectral_polynomial_degree=0),
                **selector,
            )
            simulation = TransmissionCoefficientsSimulation(
                compound=compound,
                channel_indices=(0,),
                correlation_indices=((0, 0, 0, 0),),
                realizs=2,
            )
            plot = TransmissionCoefficientsPlot(
                data=simulation.results[1.0].transmission_data[0],
                context=simulation.manifest,
            )
            plot.set_derived_attributes()
            self.assertIn(f"; {compound.num_open_channels},", plot.axes.title)
            self.assertEqual(f"${label}$", compound.channel_label)
            self.assertNotIn("None", plot.monte_carlo_label())

    def test_slurm_direct_counts_and_required_selectors(self) -> None:
        for name in ("GOE", "Poisson", "SYK"):
            ensemble: dict[str, object] = {
                "name": name,
                "N": 8,
                "max_degree": 0,
                "seed": 41,
            }
            if name == "SYK":
                ensemble.update(q=4, parity=True)
            create_spec = partial(
                ScientificSpec.create,
                simulation="time-delay-statistics",
                ensemble=ensemble,
                simulation_arguments={"energies": [0.13]},
                realizs=1,
                tasks=1,
            )
            with self.subTest(name=name):
                spec = create_spec(compound={"num_open_channels": 3})
                simulation = spec.manifest.create_simulation()
                self.assertIsInstance(simulation, TimeDelayStatisticsSimulation)
                assert isinstance(simulation, TimeDelayStatisticsSimulation)
                self.assertEqual(simulation.compound.num_open_channels, 3)
                self.assertIsNone(simulation.compound.num_free_complex_fermions)
                for selectors in (None, {}, {"Nf": 2, "num_open_channels": 6}):
                    with (
                        self.subTest(selectors=selectors),
                        self.assertRaisesRegex(ValueError, "exactly one"),
                    ):
                        create_spec(compound=selectors)
