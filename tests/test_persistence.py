import pickle
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from rmtpy import api
from rmtpy.ensembles import GOE
from rmtpy.serialization import json_value, unwrap_json_value
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.histograms import Histogram
from tests import delay_views as delay
from tests.resonance_support import compare_payload, estimate
from tests.resonance_support import saved as save_poles
from tests.scattering_support import mock_references
from tests.support import (
    no_references,
    no_sampling,
)


class PersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(mock_references())

    def test_nondefault_form_factor_state_round_trips(self) -> None:
        from rmtpy import api

        with tempfile.TemporaryDirectory() as root:
            run = save_poles(root)
            data = estimate(
                run,
                "open_powers",
                times=[0, 0.1, 0.2, 0.5, 1.0],
                window=dict(kind="gaussian", center=0, width=0.8),
            )
            key = api.attach(run, data)
            with no_sampling():
                compare_payload(self, data, api.load(key, store=root))

    def test_syk_round_trips_with_and_without_the_former_q_directory(self) -> None:
        from rmtpy import api
        from rmtpy.compounds import SYKCompoundEnsemble
        from rmtpy.ensembles import SYK

        e = SYK(
            num_majoranas=8,
            q=4,
            seed=12,
            is_even_parity=False,
            max_spectral_polynomial_degree=0,
        )
        c = SYKCompoundEnsemble(ensemble=e, num_free_complex_fermions=1)
        plan = api.plan(
            e,
            "correlations",
            sequence=e.sequence,
            measurements=dict(
                fields=["amplitudes"],
                contacts=c,
                coordinate="raw",
                multipliers=[1.0],
                pairs=[(0, 0, 0, 0)],
                units="energy",
            ),
        )
        with tempfile.TemporaryDirectory() as root:
            run = api.save(api.sample(plan, indices=[1, 2, 3], workers=1), store=root)
            for folder in (Path(root), Path(root) / "q_4"):
                with no_sampling(), no_references():
                    api.save(run, store=folder)
                    saved = api.load(run.id, store=folder)
                    self.assertEqual(saved.plan.generation.q, 4)
                    np.testing.assert_array_equal(saved.amplitudes, run.amplitudes)

    def test_public_run_and_load_helpers_round_trip_every_family(self) -> None:
        fingerprints = []
        arguments = dict(indices=(1, 7, 2**32 + 9))
        from rmtpy import api

        source = GOE(num_majoranas=8, seed=123)
        for family, fields in (
            (
                "delays",
                dict(
                    fields=("packed",),
                    contacts=np.eye(8, 2),
                    energies=[-0.25, 0.25],
                    multipliers=[0.5, 1.0],
                ),
            ),
            (
                "enhancement",
                dict(
                    fields=("amplitudes",),
                    contacts=np.eye(8, 2),
                    multipliers=(1.0,),
                    directions=((0, 1),),
                ),
            ),
            (
                "correlations",
                dict(
                    fields=("amplitudes",),
                    contacts=np.eye(8, 2),
                    multipliers=(1.0,),
                    pairs=((0, 1, 0, 1),),
                ),
            ),
            (
                "resonances",
                dict(fields=("poles",), contacts=np.eye(8, 2), multipliers=(1.0,)),
            ),
            (
                "transmission",
                dict(
                    fields=("amplitudes",),
                    contacts=np.eye(8, 2),
                    multipliers=(1.0,),
                    energies=(-0.1, 0.2),
                ),
            ),
            ("spectra", dict(fields=("energies",))),
            (
                "widths",
                dict(
                    fields=("energies", "intensity"),
                    contacts=np.eye(8, 2),
                    states=(0, 1),
                    channels=(0, 1),
                    multipliers=(1.0,),
                    totals=True,
                ),
            ),
            ("states", dict(fields=("energies", "populations"), initial=0, times=[1, 0])),
        ):
            with tempfile.TemporaryDirectory() as root:
                spec = api.plan(
                    source,
                    family,
                    sequence=source.sequence,
                    measurements=dict(coordinate="raw", **fields),
                )
                saved = api.save(
                    api.sample(spec, indices=arguments["indices"], workers=1), store=root
                )
                with no_sampling(), no_references():
                    loaded = api.load(saved.id, store=root)
                self.assertEqual(
                    tuple(r.index for r in loaded.rows), arguments["indices"]
                )
                self.assertTrue(loaded.valid.all())
                fingerprints.append(tuple(r.fingerprint for r in loaded.rows))
                if family == "delays":
                    for clone in (deepcopy(loaded), pickle.loads(pickle.dumps(loaded))):
                        self.assertEqual(clone.plan, saved.plan)
                        np.testing.assert_array_equal(clone.packed, saved.packed)
                    self.assertEqual(len(list(Path(root).rglob("manifest.json"))), 1)
                    self.assertFalse(list(Path(root).rglob("*.png")))
                    self.assertEqual(api.save(loaded, store=root).id, saved.id)
        self.assertEqual(len(fingerprints), 8)
        self.assertEqual(len(set(fingerprints)), 1)

    def test_unequal_jobs_aggregate_and_round_trip_every_family(self) -> None:
        from rmtpy import api
        from tests.support import build_compound

        with tempfile.TemporaryDirectory() as root:
            a = save_poles(root, compound=build_compound(seed=101), indices=(1,))
            b = save_poles(root, compound=build_compound(seed=202), indices=(1, 2, 3))
            with no_sampling():
                joined = api.save(api.pool([b, a]), store=root)
                full = estimate(joined, "open_powers", times=[0.0, 1.0], window=None)
                amplitudes = np.array(
                    [np.exp(-1j * r.poles[0]).mean() for r in a.rows + b.rows]
                )
                self.assertAlmostEqual(
                    full.values["ordinary"][0, 1, 1], np.mean(abs(amplitudes) ** 2)
                )
                self.assertEqual(joined.membership, a.membership + b.membership)
                np.testing.assert_array_equal(joined.rows[0].poles, a.rows[0].poles)
        with tempfile.TemporaryDirectory() as root:
            left = delay.saved(root, source=GOE(num_majoranas=8, seed=101), indices=[1])
            right = delay.saved(
                root, source=GOE(num_majoranas=8, seed=202), indices=[1, 2, 3]
            )
            with no_sampling(), no_references():
                pool = api.save(api.pool([right, left]), store=root)
                restored = api.load(pool.id, store=root)
                self.assertEqual(restored.membership, left.membership + right.membership)
                np.testing.assert_array_equal(
                    restored.packed, np.concatenate([left.packed, right.packed])
                )
                a, b, total = (
                    delay.estimate(run).values for run in (left, right, restored)
                )
                np.testing.assert_array_equal(total["counts"], a["counts"] + b["counts"])
                np.testing.assert_allclose(total["mean"], (a["mean"] + 3 * b["mean"]) / 4)

    def test_invalid_saved_data_and_manifest_fields_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            directory = Path(root) / "objects" / run.id
            for file in directory.iterdir():
                original = file.read_bytes()
                for damage in (None, b"", original + b"unexpected"):
                    if damage is None:
                        file.unlink()
                    else:
                        file.write_bytes(damage)
                    with self.assertRaises((ValueError, OSError)):
                        api.load(run.id, store=root)
                file.write_bytes(original)
            np.testing.assert_array_equal(api.load(run.id, store=root).packed, run.packed)

    def test_changed_energy_grid_is_rejected_when_loading_transmission(self) -> None:
        from rmtpy import api
        from tests.transmission_support import predict, saved

        with tempfile.TemporaryDirectory() as root:
            run = saved(root)
            theory = api.attach(run, predict(run))
            for key, field in ((theory, "times.npy"), (run.id, "manifest.json")):
                path = Path(root) / "objects" / key / field
                original = path.read_bytes()
                path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    api.load(key, store=root)
                path.write_bytes(original)
                self.assertEqual(api.load(key, store=root).id, key)

    def test_aggregation_rejects_incompatible_and_incomplete_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            for options in (
                dict(energies=[0.1]),
                dict(multipliers=[2.0]),
                dict(contacts=np.eye(8, 3)),
            ):
                other = delay.saved(root, indices=[5], **options)
                with self.assertRaises(ValueError):
                    api.pool([run, other])
            with self.assertRaises(ValueError):
                api.pool([run, run])
            with self.assertRaises(ValueError):
                api.pool([])

    def test_all_manifests_are_validated_before_loading_data(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            a = delay.saved(root, indices=[1])
            b = delay.saved(root, indices=[2])
            (a.store / "objects" / a.id / "manifest.json").write_text("{}")
            with no_sampling(), self.assertRaises(ValueError):
                api.pool([b, a])

    def test_restore_invalidates_caches_and_checks_data_compatibility(self) -> None:
        source = Histogram(support=(0.0, 1.0), num_bins=2)
        source.add_histogram_contribution(np.array([0.1]))
        target = Histogram(support=(0.0, 1.0), num_bins=2)
        previous = target.histogram
        target.restore(source)
        self.assertIsNot(target.histogram, previous)
        np.testing.assert_array_equal(target.histogram, source.histogram)
        with self.assertRaises(ValueError):
            target.restore(Histogram(support=(0.0, 2.0), num_bins=2))
        with self.assertRaises(TypeError):
            target.restore(Data(file_name="different"))

    def test_manifest_conversion_preserves_rng_dtypes_and_detaches_values(self) -> None:
        for seed in (
            np.random.SeedSequence(17),
            np.random.default_rng(17),
            np.random.PCG64(17),
            b"seed",
            (17, 23),
        ):
            with self.subTest(seed=type(seed).__name__):
                restored = unwrap_json_value(json_value(seed))
                if isinstance(
                    seed,
                    (np.random.Generator, np.random.BitGenerator, np.random.SeedSequence),
                ):
                    self.assertIs(type(restored), type(seed))
                    assert isinstance(
                        restored,
                        (
                            np.random.Generator,
                            np.random.BitGenerator,
                            np.random.SeedSequence,
                        ),
                    )
                    original_rng = np.random.default_rng(seed)
                    restored_rng = np.random.default_rng(restored)
                    np.testing.assert_array_equal(
                        original_rng.integers(0, 100, 10),
                        restored_rng.integers(0, 100, 10),
                    )
                else:
                    self.assertEqual(restored, seed)
        ensemble = GOE(num_majoranas=4, seed=19, stream=17, dtype="complex64")
        with tempfile.TemporaryDirectory() as root:
            contacts = np.eye(2, 1)
            run = delay.saved(root, source=ensemble, contacts=contacts, indices=[1, 2])
            contacts[0, 0] = 9
            with no_sampling():
                restored = api.load(run.id, store=root)
            self.assertEqual(restored.plan.generation.precision, "float32")
            self.assertEqual(restored.plan.sequence, ensemble.sequence)
            self.assertEqual(restored.plan.contacts.matrix[0, 0], 1)
            self.assertEqual(len(restored.rows), 2)
