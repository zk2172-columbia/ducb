import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import DUCBSampler, UniformSampler, SourceRows, TrainingSampler, OptimizerFeedback


def policy(kind=DUCBSampler, **kwargs):
    if kind is UniformSampler:
        return kind(('a', 'b', 'c'))
    return kind(('a', 'b', 'c'), horizon=1000, pairs_per_step=16, **kwargs)


def training(kind=DUCBSampler, seed=42):
    return TrainingSampler(SourceRows(policy(kind), {
        'a': [0, 1], 'b': [2, 3, 4], 'c': [5, 6, 7, 8],
    }, seed=seed))


class CoreTests(unittest.TestCase):
    def test_legacy_fixture_exact_equivalence(self):
        # Synthetic update trace captured from the original, pre-ablation code.
        sampler = policy()
        for row in json.loads((ROOT / 'tests/legacy_updates.json').read_text()):
            sampler.update(row['step'], {s: (v['loss'], v['n_samples'])
                                        for s, v in row['input'].items()})
            np.testing.assert_array_equal(sampler.probabilities(), row['weights'])
            np.testing.assert_array_equal([sampler.losses[s].val for s in sampler.sources], row['losses'])
            counts = np.array([sampler.frequencies[s].val for s in sampler.sources])
            np.testing.assert_array_equal(counts / counts.sum(), row['counts_normalized'])

    def test_live_legacy_equivalence_sparse_and_accumulated_updates(self):
        path = ROOT.parent / 'DPO/utils/sampler.py'
        if not path.exists():
            self.skipTest('legacy checkout not present')
        if importlib.util.find_spec('torch') is None:
            self.skipTest('optional legacy torch dependency unavailable')
        spec = importlib.util.spec_from_file_location('legacy_sampler', path)
        legacy = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(legacy)
        except ImportError as error:
            self.skipTest(f'optional legacy dependency unavailable: {error}')
        import pandas as pd

        class Data:
            def to_pandas(self):
                return pd.DataFrame({'data_source': list('abc') * 3})

            def __getitem__(self, key):
                return self.to_pandas()[key].tolist()

        for clamp in (None, .7):
            old = legacy.DUCBSampler(Data(), {'clamp': clamp or np.inf})
            old.set_args(SimpleNamespace(max_steps=1000, per_device_train_batch_size=1,
                                         gradient_accumulation_steps=16))
            new = policy(clamp=clamp)
            rng = np.random.default_rng(73)
            for step in range(1, 501):
                counts = rng.multinomial(16, [.95, .04, .01] if step < 200 else [.01, .09, .9])
                obs = {s: {'loss': float(rng.uniform(-.3, 2)), 'n_samples': int(n)}
                       for s, n in zip(new.sources, counts) if n}
                old.update(step, copy.deepcopy(obs))
                new.update(step, {s: (v['loss'], v['n_samples']) for s, v in obs.items()})
                np.testing.assert_array_equal(new.probabilities(), old.weights)
                for s in new.sources:
                    self.assertEqual(vars(new.losses[s]), vars(old.losses[s]))
                    self.assertEqual(vars(new.frequencies[s]), vars(old.n_samples[s]))

    def test_normalization_with_negative_count_estimates(self):
        sampler = policy()
        negative_seen = False
        for step in range(1, 1001):
            sampler.update(step, {'a' if step < 100 else 'b': (.4, 16)})
            p = sampler.probabilities()
            self.assertTrue(np.isfinite(p).all())
            self.assertTrue((p >= 0).all())
            self.assertAlmostEqual(p.sum(), 1)
            negative_seen |= any(t.val < 0 for t in sampler.frequencies.values())
        self.assertTrue(negative_seen)
        p[:] = 0
        self.assertAlmostEqual(sampler.probabilities().sum(), 1)

    def test_accumulated_feedback_pair_weighting_and_reset(self):
        sampler = policy()
        feedback = OptimizerFeedback()
        feedback.observe('a', .75, 2)
        feedback.observe('b', .25, 1)
        feedback.observe('a', 1.5, 1)
        self.assertEqual(feedback.commit(sampler), {'a': (1., 3), 'b': (.25, 1)})
        self.assertEqual(sampler.counts, {'a': 3, 'b': 1, 'c': 0})
        self.assertEqual(sampler.step, 1)
        feedback.observe('c', 2., 7)
        self.assertEqual(feedback.commit(sampler), {'c': (2., 7)})
        self.assertEqual(sampler.step, 2)
        self.assertEqual(sampler.losses['a'].step, 1)
        self.assertEqual(sampler.frequencies['a'].step, 2)

    def test_uniform_is_over_sources_not_rows(self):
        t = training(UniformSampler)
        for step in range(1, 10):
            t.sampler.update(step, {'a': (1000., 16)})
            np.testing.assert_array_equal(t.sampler.probabilities(), [1/3] * 3)
        counts = dict.fromkeys(t.sampler.sources, 0)
        for source, _ in t.draw(12000):
            counts[source] += 1
        self.assertTrue(all(abs(n / 12000 - 1/3) < .02 for n in counts.values()))

    def test_paper_sampling_order(self):
        # Seed 42 trace from the original pandas sampler, including wraparound.
        rows = {'c': [5, 6, 7, 8], 'a': [0, 1], 'b': [2, 3, 4]}
        expected = [6, 3, 8, 5, 1, 7, 6, 8, 0, 4, 2, 5, 3, 7, 4, 1]
        for kind in (UniformSampler, DUCBSampler):
            sampler = SourceRows(policy(kind), rows, seed=42)
            self.assertEqual([sampler.draw()[1] for _ in expected], expected)

    def test_local_rng_determinism_and_row_cycles(self):
        np.random.seed(19)
        before = np.random.get_state()
        a = training()
        first = a.draw(60)
        np.random.seed(21)
        b = training()
        self.assertEqual(first, b.draw(60))
        self.assertNotEqual(first, training(seed=43).draw(60))
        for source in a.sampler.sources:
            rows = [row for s, row in first if s == source]
            size = len(a.rows.rows[source])
            self.assertEqual(len(set(rows[:size])), size)
            self.assertEqual(rows[:size], rows[size:2*size])
        # Construction and draws leave ambient RNG untouched.
        np.random.set_state(before)
        expected = np.random.random(3)
        np.random.set_state(before)
        training().draw(10)
        np.testing.assert_array_equal(np.random.random(3), expected)
        # Per-source ordering is independent of how often other sources draw.
        self.assertEqual(a.rows.orders, training(seed=42).rows.orders)

    def test_save_load_continuation_both_policies(self):
        for kind in (DUCBSampler, UniformSampler):
            original = training(kind)
            for step in range(1, 8):
                for source, _ in original.draw(16):
                    original.feedback.observe(source, .1 * step, 1)
                original.feedback.commit(original.sampler)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'state.json'
                original.save(path)
                restored = training(kind, seed=999).load(path)
                self.assertEqual(original.state_dict(), restored.state_dict())
                for step in range(8, 28):
                    rows = original.draw(16)
                    self.assertEqual(rows, restored.draw(16))
                    for source, _ in rows:
                        for t in (original, restored):
                            t.feedback.observe(source, step / 10, 1)
                    original.feedback.commit(original.sampler)
                    restored.feedback.commit(restored.sampler)
                    self.assertEqual(original.state_dict(), restored.state_dict())

    def test_validation_and_checkpoint_boundary(self):
        for config in ({'beta': 1}, {'eps': 0}, {'horizon': 0}):
            with self.assertRaises(ValueError):
                DUCBSampler(['a'], pairs_per_step=16, **({'horizon': 1000} | config))
        t = training()
        before = t.sampler.state_dict()
        for statistics in ({}, {'bad': (1., 2)}, {'a': (float('nan'), 2)}, {'a': (.2, 0)}):
            with self.assertRaises(ValueError):
                t.sampler.update(1, statistics)
            self.assertEqual(before, t.sampler.state_dict())
        with self.assertRaises(ValueError):
            t.sampler.update(2, {'a': (.1, 1)})
        with self.assertRaises(ValueError):
            policy(beta=.5).load_state_dict(before)
        t.feedback.observe('a', .1, 1)
        with self.assertRaises(RuntimeError):
            t.state_dict()
        t = training()
        t.draw(1)
        with self.assertRaises(RuntimeError):
            t.state_dict()

    def test_invalid_restore_does_not_modify_training_state(self):
        t = training()
        before = t.state_dict()
        for key, value in (('positions', {'a': 1, 'b': 0, 'c': 0}),
                           ('orders', {'a': [0, 0], 'b': [2, 3, 4], 'c': [5, 6, 7, 8]}),
                           ('source_rng', {})):
            damaged = copy.deepcopy(before)
            damaged['rows'][key] = value
            with self.assertRaises(ValueError):
                t.load_state_dict(damaged)
            self.assertEqual(t.state_dict(), before)

    def test_individual_sampler_and_row_state_io(self):
        t = training()
        t.sampler.update(1, {'a': (.5, 3)})
        t.draw(13)
        with tempfile.TemporaryDirectory() as tmp:
            sampler_path, rows_path = Path(tmp) / 'sampler.json', Path(tmp) / 'rows.json'
            t.sampler.save(sampler_path)
            t.rows.save(rows_path)
            restored = training(seed=123)
            restored.sampler.load(sampler_path)
            restored.rows.load(rows_path)
            self.assertEqual(t.draw(100), restored.draw(100))
            self.assertEqual(t.sampler.state_dict(), restored.sampler.state_dict())

    def test_real_optimizer_integration_both_policies(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest('optional torch integration dependency unavailable')
        for kind in (DUCBSampler, UniformSampler):
            t = training(kind)
            parameter = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
            optimizer = torch.optim.SGD([parameter], lr=.1)
            recorded = []

            def loss_fn(rows):
                result = {}
                for source in dict(rows):
                    targets = [row for s, row in rows if s == source]
                    losses = (parameter - torch.tensor(targets, dtype=torch.float64)) ** 2
                    result[source] = (losses.mean(), len(targets))
                    recorded.extend((source, row, float(loss.detach()))
                                    for row, loss in zip(targets, losses))
                return result

            feedback = t.optimizer_step(optimizer, loss_fn, [2, 1, 4])
            expected_gradient = sum(2 * (1 - row) for _, row, _ in recorded) / 7
            self.assertAlmostEqual(parameter.item(), 1 - .1 * expected_gradient)
            for source, (loss, pairs) in feedback.items():
                observations = [value for s, _, value in recorded if s == source]
                self.assertEqual(pairs, len(observations))
                self.assertAlmostEqual(loss, sum(observations) / len(observations))
            self.assertEqual(t.sampler.step, 1)
            self.assertEqual(sum(t.sampler.counts.values()), 7)
            recorded.clear()
            t.optimizer_step(optimizer, loss_fn, [1])
            self.assertEqual(t.sampler.step, 2)
            self.assertEqual(sum(t.sampler.counts.values()), 8)


if __name__ == '__main__':
    unittest.main()
