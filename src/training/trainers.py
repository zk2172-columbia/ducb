"""TRL 0.29.1 DPO integration for synchronous, single-process source sampling."""
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Sampler
from transformers import TrainerCallback
from trl import DPOTrainer
from trl.trainer.dpo_trainer import DataCollatorForPreference

from ..core.samplers import StateIO


class DataCollatorWithSource:
    def __init__(self, pad_token_id, source_to_id):
        self.base = DataCollatorForPreference(pad_token_id=pad_token_id)
        self.source_to_id = source_to_id

    def __call__(self, features):
        result = self.base(features)
        # Keep source IDs at the pair level; TRL tensors have two sequence halves.
        result["source_ids"] = torch.tensor([self.source_to_id[f["data_source"]] for f in features])
        return result


class RowSampler(Sampler):
    def __init__(self, sampling, total_pairs):
        self.sampling, self.total_pairs = sampling, total_pairs

    def __len__(self):
        return self.total_pairs

    def __iter__(self):
        remaining = self.total_pairs - sum(self.sampling.rows.positions.values())
        for _ in range(remaining):
            yield self.sampling.rows.draw()[1]


class SamplerCheckpoint(StateIO):
    def __init__(self, trainer):
        self.trainer = trainer

    def state_dict(self):
        trainer = self.trainer
        return {"fingerprint": trainer.dataset_fingerprint,
                "signature": trainer.run_signature,
                "state": trainer.sampling.state_dict()}

    def load_state_dict(self, state):
        trainer = self.trainer
        if (state["fingerprint"] != trainer.dataset_fingerprint
                or state["signature"] != trainer.run_signature):
            raise ValueError("checkpoint dataset or training configuration differs")
        trainer.sampling.load_state_dict(state["state"])


class SamplerUpdate(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state, control, **kwargs):
        trainer = self.trainer
        if trainer.accelerator.optimizer_step_was_skipped:
            raise RuntimeError("skipped optimizer steps are unsupported; use BF16 or FP32")
        if state.global_step != trainer.sampling.sampler.step + 1:
            raise RuntimeError("trainer and sampler step clocks differ")
        trainer.last_source_statistics = trainer.sampling.feedback.commit(trainer.sampling.sampler)
        if state.global_step >= trainer.stop_after:
            control.should_training_stop = True
            control.should_save = True
            control.should_evaluate = trainer.eval_dataset is not None
        return control

    def on_save(self, args, state, control, **kwargs):
        self.trainer.sampler_checkpoint.save(Path(args.output_dir) / f"checkpoint-{state.global_step}" / "sampler.json")


class MultiSourceDPOTrainer(DPOTrainer):
    def __init__(self, *args, sampling, stop_after=None, run_signature=None,
                 reference_first=True, **kwargs):
        self.sampling = sampling
        self.reference_first = reference_first
        self.run_signature = run_signature or {}
        # TRL's tokenization fingerprint can depend on the trainer/output path.
        # Identify the immutable input splits before TRL preprocessing instead.
        self.dataset_fingerprint = {
            "train": kwargs["train_dataset"]._fingerprint,
            "eval": {s: ds._fingerprint for s, ds in (kwargs.get("eval_dataset") or {}).items()},
        }
        config = kwargs["args"]
        if (config.world_size != 1 or config.dataloader_num_workers != 0
                or config.fp16 or config.precompute_ref_log_probs or config.use_liger_kernel):
            raise ValueError("use one process, zero workers, BF16/FP32, no precomputation or Liger")
        config.ignore_data_skip = True
        config.remove_unused_columns = False
        self.stop_after = stop_after or config.max_steps
        tokenizer = kwargs["processing_class"]
        self.source_to_id = {s: i for i, s in enumerate(sampling.sampler.sources)}
        kwargs["data_collator"] = DataCollatorWithSource(tokenizer.pad_token_id, self.source_to_id)
        kwargs["callbacks"] = [*kwargs.get("callbacks", []), SamplerUpdate(self)]
        super().__init__(*args, **kwargs)
        self.sampler_checkpoint = SamplerCheckpoint(self)
        # Our loss is a raw per-pair mean. Let Trainer scale by accumulation steps.
        self.model_accepts_loss_kwargs = False

    def get_train_dataloader(self):
        total = self.args.max_steps * self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps
        return DataLoader(self.train_dataset, batch_size=self.args.per_device_train_batch_size,
                          sampler=RowSampler(self.sampling, total), collate_fn=self.data_collator,
                          num_workers=0, generator=torch.Generator().manual_seed(self.args.seed))

    def _source_loss(self, model, inputs, return_outputs=False):
        result = self._dpo_loss(model, inputs, return_outputs)
        # TRL 0.29.1 logs mean(entropy[completion_mask]), even when the
        # keep_start truncation removed every completion token. An empty mean
        # is undefined. Omit only that diagnostic observation, preserving the
        # original DPO loss, gradient, reference scores, and sampler feedback.
        _, _, completion_mask = self._truncate_inputs(
            inputs["input_ids"], inputs["attention_mask"], inputs["completion_mask"])
        token_counts = completion_mask[:, 1:].sum(dim=1)
        chosen, rejected = token_counts.chunk(2)
        mode = "train" if self.model.training else "eval"
        metrics = self._metrics[mode]
        metrics["zero_completion_pair_fraction"].append(
            ((chosen == 0) & (rejected == 0)).float().mean().item())
        if not token_counts.any():
            entropy = metrics.get("entropy")
            if entropy:
                entropy.pop()
                if not entropy:
                    del metrics["entropy"]
        return result

    def _dpo_loss(self, model, inputs, return_outputs=False):
        if not self.reference_first:
            return super().compute_loss(model, inputs, return_outputs=return_outputs)
        chosen, rejected = self.compute_ref_log_probs(inputs)
        inputs = {**inputs, "ref_chosen_logps": chosen, "ref_rejected_logps": rejected}
        self.precompute_ref_logps = True
        try:
            return super().compute_loss(model, inputs, return_outputs=return_outputs)
        finally:
            self.precompute_ref_logps = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        source_ids = inputs.pop("source_ids", None)
        if not model.training or source_ids is None:
            return self._source_loss(model, inputs, return_outputs)
        pairs = len(source_ids)
        combined = None
        for source_id in source_ids.unique():
            selected = (source_ids == source_id).nonzero(as_tuple=True)[0]
            sequence_indices = torch.cat([selected, selected + pairs])
            subset = {}
            for key, value in inputs.items():
                if not isinstance(value, torch.Tensor) or value.shape[0] != 2 * pairs:
                    raise ValueError(f"unsupported DPO collator field: {key}")
                subset[key] = value[sequence_indices]
            loss = self._source_loss(model, subset)
            count = len(selected)
            source = self.sampling.sampler.sources[int(source_id)]
            self.sampling.feedback.observe(source, float(loss.detach()), count)
            term = loss * count / pairs
            combined = term if combined is None else combined + term
        return (combined, {}) if return_outputs else combined

    def train(self, resume_from_checkpoint=None, **kwargs):
        if resume_from_checkpoint:
            if isinstance(resume_from_checkpoint, bool):
                raise ValueError("provide an explicit checkpoint directory")
            checkpoint = Path(resume_from_checkpoint)
            self.sampler_checkpoint.load(checkpoint / "sampler.json")
            state = json.loads((checkpoint / "trainer_state.json").read_text())
            if state["global_step"] != self.sampling.sampler.step:
                raise ValueError("sampler and trainer checkpoint steps differ")
            if self.stop_after <= self.sampling.sampler.step:
                raise ValueError("stop step must exceed the restored step")
        return super().train(resume_from_checkpoint=resume_from_checkpoint, **kwargs)
