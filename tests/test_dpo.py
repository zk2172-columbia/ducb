from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.processors.helpsteer3 import convert_example, prepare_splits
from src.data import load_prepared
from src.cli import commands
from src.training.train_dpo import RunConfig, arguments


class ConfigTests(unittest.TestCase):
    def test_seed42_configs_match_and_pin_the_model(self):
        _, runs = commands(['--config', str(ROOT / 'configs/helpsteer3_uniform.json'),
                            str(ROOT / 'configs/helpsteer3_ducb.json'),
                            '--steps', '100', '--dry-run'])
        left, right = [asdict(config) for _, config in runs]
        self.assertEqual((left.pop('sampler'), right.pop('sampler')), ('uniform', 'ducb'))
        self.assertNotEqual(left.pop('output_dir'), right.pop('output_dir'))
        self.assertEqual(left, right)
        self.assertEqual(left['seed'], 42)
        self.assertEqual(left['model_revision'], 'aa8e72537993ba99e69dfaafa59ed015b17504d1')
        self.assertEqual((left['steps'], left['horizon']), (100, 1000))
        self.assertEqual(left['batch_size'] * left['accumulation_steps'], 16)

    def test_model_revision_defaults_and_overrides(self):
        config, _ = arguments([])
        self.assertEqual(config.model_revision, "aa8e72537993ba99e69dfaafa59ed015b17504d1")
        custom, _ = arguments(["--model", "other/model"])
        self.assertEqual(custom.model_revision, "main")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            path.write_text(json.dumps({"model_revision": "v1"}))
            self.assertEqual(arguments(["--config", str(path)])[0].model_revision, "v1")
            _, runs = commands(["--config", str(path), "--model-revision", "v2"])
            command, resolved = runs[0]
            self.assertEqual(resolved.model_revision, "v2")
            self.assertEqual(arguments(command[3:])[0].model_revision, "v2")

    def test_default_full_ducb_and_matched_reproduction(self):
        config, _ = arguments([])
        self.assertEqual(config.sampler, 'ducb')
        self.assertEqual(config.steps, 1000)
        _, runs = commands(['--config', str(ROOT / 'configs/helpsteer3_uniform.json'),
                            str(ROOT / 'configs/helpsteer3_ducb.json'), '--steps', '100', '--dry-run'])
        left, right = [asdict(config) for _, config in runs]
        self.assertEqual((left.pop('sampler'), right.pop('sampler')), ('uniform', 'ducb'))
        self.assertNotEqual(left.pop('output_dir'), right.pop('output_dir'))
        self.assertEqual(left, right)
        self.assertEqual(left['horizon'], 1000)
        self.assertEqual(left['steps'], 100)

    def test_launcher_accepts_independent_models_datasets_and_samplers(self):
        from src.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, sampler in enumerate(('ducb', 'uniform')):
                path = Path(tmp) / f'run-{i}.json'
                path.write_text(json.dumps(dict(sampler=sampler, model=f'model-{i}',
                                                dataset=f'dataset-{i}', data_dir=f'data-{i}',
                                                output_dir=str(Path(tmp) / f'output-{i}'))))
                paths.append(str(path))
            _, runs = commands(['--config', *paths, '--dry-run'])
            self.assertEqual([config.model for _, config in runs], ['model-0', 'model-1'])
            self.assertEqual([config.dataset for _, config in runs], ['dataset-0', 'dataset-1'])
            with patch('src.cli.subprocess.run') as launch:
                main(['--config', *paths, '--dry-run'])
                launch.assert_not_called()
                main(['--config', *paths])
                self.assertEqual(launch.call_count, 2)

    def test_launcher_rejects_duplicate_destinations(self):
        with self.assertRaises(SystemExit):
            commands(['--config', str(ROOT / 'configs/helpsteer3_ducb.json'),
                      str(ROOT / 'configs/helpsteer3_ducb.json'), '--dry-run'])

    def test_conversion_direction_prompt_and_ties(self):
        row = dict(domain='code', context=[{'role': 'user', 'content': 'Hello'}],
                   response1=' First', response2=' Second', overall_preference=1)
        self.assertEqual(convert_example(row), dict(data_source='code', prompt='user: Hello\n\n',
                                                    chosen='Second', rejected='First'))
        row['overall_preference'] = -1
        self.assertEqual(convert_example(row)['chosen'], 'First')
        row['overall_preference'] = 0
        self.assertIsNone(convert_example(row))


class DPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            import trl
            import datasets
        except ImportError as error:
            raise unittest.SkipTest(f'optional training dependencies unavailable: {error}')
        torch.set_num_threads(1)

    def test_dataset_revision_default_and_override(self):
        from src.data.processors.helpsteer3 import main

        for flags, expected in [([], "f6d145777bcbde96137596340fab89793acd1031"),
                                (["--revision", "main"], "main")]:
            with tempfile.TemporaryDirectory() as tmp, patch("datasets.load_dataset") as fetch, \
                    patch("src.data.processors.helpsteer3.prepare_splits") as prepare:
                prepare.return_value = fetch.return_value, {}
                main(["--output", str(Path(tmp) / "prepared"), *flags])
                fetch.assert_called_once_with("nvidia/HelpSteer3", "preference", revision=expected)

    def test_processor_splits_and_local_loading(self):
        from datasets import Dataset, DatasetDict
        rows = [dict(domain=domain, context='hello', response1='first', response2='second',
                     overall_preference=preference) for domain in ('code', 'general', 'stem')
                for preference in (-1, 0, 1)]
        raw = DatasetDict({s: Dataset.from_list(rows) for s in ('train', 'validation')})
        train, evaluation = prepare_splits(raw)
        self.assertEqual(train['data_source'], ['code', 'code', 'stem', 'stem'])
        self.assertEqual(set(evaluation), {'code', 'stem'})
        with tempfile.TemporaryDirectory() as tmp:
            train.save_to_disk(str(Path(tmp) / 'train_dpo'))
            for s, ds in evaluation.items():
                ds.save_to_disk(str(Path(tmp) / f'eval_{s}_dpo'))
            loaded, splits = load_prepared(tmp)
            self.assertEqual(loaded.to_list(), train.to_list())
            self.assertEqual(set(splits), set(evaluation))

    def test_trl_collator_grouping_feedback_and_resume(self):
        import torch
        from datasets import Dataset
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        from peft import get_peft_model_state_dict
        from src.training.train_dpo import build_trainer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / 'model'
            tokenizer = Tokenizer(WordLevel({'[PAD]': 0, '[EOS]': 1, '[UNK]': 2,
                                            'hello': 3, 'good': 4, 'bad': 5}, unk_token='[UNK]'))
            tokenizer.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token='[PAD]',
                                               eos_token='[EOS]', unk_token='[UNK]')
            tokenizer.save_pretrained(model_path)
            torch.manual_seed(17)
            GPT2LMHeadModel(GPT2Config(vocab_size=6, n_positions=32, n_embd=8, n_layer=1,
                                     n_head=1, bos_token_id=1, eos_token_id=1, pad_token_id=0)).save_pretrained(model_path)
            data = root / 'data'
            rows = [dict(prompt='hello ', chosen='good', rejected='bad', data_source=s)
                    for s in ('a', 'b') for _ in range(4)]
            # keep_start truncation removes both completions for this pair.
            rows[0]['prompt'] = 'hello ' * 20
            Dataset.from_list(rows).save_to_disk(str(data / 'train_dpo'))
            for s in ('a', 'b'):
                Dataset.from_list([r for r in rows if r['data_source'] == s][:1]).save_to_disk(str(data / f'eval_{s}_dpo'))

            for sampler in ('ducb', 'uniform'):
                common = dict(sampler=sampler, model=str(model_path), data_dir=str(data),
                              horizon=4, batch_size=2, accumulation_steps=2, eval_steps=2,
                              precision='fp32', max_length=16)
                uninterrupted = build_trainer(RunConfig(**common, steps=4, output_dir=str(root / f'full-{sampler}')))
                uninterrupted.train()
                expected = {k: v.clone() for k, v in get_peft_model_state_dict(uninterrupted.model).items()}
                expected_sampling = uninterrupted.sampling.state_dict()

                output = root / f'resume-{sampler}'
                interrupted = build_trainer(RunConfig(**common, steps=2, output_dir=str(output)))
                self._check_empty_completion_metrics(interrupted)
                # A mixed microbatch groups sequence indices as [chosen, rejected].
                batch = interrupted.data_collator([interrupted.train_dataset[i] for i in (0, 4, 1)])
                counts = []
                original = interrupted._source_loss
                def source_loss(model, inputs, return_outputs=False):
                    counts.append(len(inputs['input_ids']) // 2)
                    return original(model, inputs, return_outputs)
                interrupted._source_loss = source_loss
                uninterrupted.model.eval()
                interrupted.model.train()
                loss = interrupted.compute_loss(interrupted.model, interrupted._prepare_inputs(batch))
                self.assertEqual(counts, [2, 1])
                self.assertEqual(interrupted.sampling.feedback.counts, {'a': 2, 'b': 1})
                self.assertTrue(torch.isfinite(loss))
                # This isolated forward was not a training step; clear only test feedback.
                interrupted.sampling.feedback.sums.clear()
                interrupted.sampling.feedback.counts.clear()
                interrupted._source_loss = original
                interrupted.train()
                checkpoint = output / 'checkpoint-2'
                self.assertTrue((checkpoint / 'sampler.json').is_file())
                self.assertEqual(interrupted.sampling.sampler.step, 2)
                self.assertEqual(sum(interrupted.sampling.sampler.counts.values()), 8)

                restored = build_trainer(RunConfig(**common, steps=4, output_dir=str(output)))
                restored.train(resume_from_checkpoint=str(checkpoint))
                self.assertEqual(expected_sampling, restored.sampling.state_dict())
                for key, value in get_peft_model_state_dict(restored.model).items():
                    torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
                self.assertEqual(restored.state.global_step, 4)
                for row in restored.state.log_history:
                    for key, value in row.items():
                        if 'entropy' in key:
                            self.assertTrue(torch.isfinite(torch.tensor(value)), (key, value))

    def _check_empty_completion_metrics(self, trainer):
        import math
        import torch
        trainer.model.train()
        features = [trainer.train_dataset[0]]
        inputs = trainer._prepare_inputs(trainer.data_collator(features))
        inputs.pop('source_ids')
        parameters = [p for p in trainer.model.parameters() if p.requires_grad]
        for reference_first in (False, True):
            trainer.reference_first = reference_first
            trainer._metrics['train'].clear()
            raw_loss = trainer._dpo_loss(trainer.model, inputs)
            self.assertTrue(math.isnan(trainer._metrics['train']['entropy'][-1]))
            raw_gradients = torch.autograd.grad(raw_loss, parameters, allow_unused=True)
            trainer._metrics['train'].clear()
            fixed_loss = trainer._source_loss(trainer.model, inputs)
            fixed_gradients = torch.autograd.grad(fixed_loss, parameters, allow_unused=True)
            torch.testing.assert_close(fixed_loss, raw_loss, rtol=0, atol=0)
            self.assertAlmostEqual(fixed_loss.item(), math.log(2), places=6)
            self.assertNotIn('entropy', trainer._metrics['train'])
            self.assertEqual(trainer._metrics['train']['zero_completion_pair_fraction'], [1.])
            for raw, fixed in zip(raw_gradients, fixed_gradients):
                if raw is None:
                    self.assertIsNone(fixed)
                else:
                    torch.testing.assert_close(raw, fixed, rtol=0, atol=0)
                    self.assertEqual(torch.count_nonzero(fixed).item(), 0)
        trainer.reference_first = True
        # A mixed batch still reports entropy for the completion tokens present.
        mixed = trainer._prepare_inputs(trainer.data_collator(
            [trainer.train_dataset[0], trainer.train_dataset[1]]))
        mixed.pop('source_ids')
        trainer._metrics['train'].clear()
        trainer._source_loss(trainer.model, mixed)
        self.assertTrue(math.isfinite(trainer._metrics['train']['entropy'][-1]))
        self.assertEqual(trainer._metrics['train']['zero_completion_pair_fraction'], [.5])
        trainer._metrics['train'].clear()


if __name__ == '__main__':
    unittest.main()
