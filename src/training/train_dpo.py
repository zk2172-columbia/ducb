"""DPO execution backend for prepared datasets; full practical DUCB is default."""
import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path


DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"


@dataclass
class RunConfig:
    sampler: str = "ducb"
    dataset: str = "helpsteer3"
    model: str = DEFAULT_MODEL
    model_revision: str | None = None
    data_dir: str = "data/helpsteer3"
    output_dir: str | None = None
    seed: int = 42
    steps: int = 1000
    horizon: int = 1000
    batch_size: int = 1
    accumulation_steps: int = 16
    learning_rate: float = 5e-5
    max_length: int = 4096
    eval_steps: int = 100
    dpo_beta: float = .1
    ducb_eps: float = 1.
    precision: str = "bf16"
    reference_first: bool = True

    def validate(self):
        # Resolve after parsing so a model override never inherits the default Qwen pin.
        if self.model_revision is None:
            self.model_revision = DEFAULT_MODEL_REVISION if self.model == DEFAULT_MODEL else "main"
        if not isinstance(self.model_revision, str) or not self.model_revision:
            raise ValueError("model_revision must be a nonempty revision identifier")
        if not isinstance(self.dataset, str) or not self.dataset:
            raise ValueError("dataset must be a nonempty run label; data_dir selects prepared DPO data")
        if self.sampler not in ("ducb", "uniform") or self.precision not in ("bf16", "fp32"):
            raise ValueError("invalid sampler or precision")
        for name in ("steps", "horizon", "batch_size", "accumulation_steps", "max_length", "eval_steps"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.steps > self.horizon:
            raise ValueError("steps must not exceed the fixed scheduler/DUCB horizon")
        import math
        for value in (self.learning_rate, self.dpo_beta, self.ducb_eps):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("learning rate, DPO beta, and DUCB epsilon must be positive and finite")
        if not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if self.output_dir is None:
            self.output_dir = f"outputs/{self.sampler}-seed{self.seed}"
        return self


def arguments(argv=None):
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config", type=Path)
    known, _ = preliminary.parse_known_args(argv)
    defaults = RunConfig(**(json.loads(known.config.read_text()) if known.config else {}))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    for name, default in asdict(defaults).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
        else:
            parser.add_argument(flag, type=type(default) if default is not None else str, default=default)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = RunConfig(**{name: getattr(args, name) for name in asdict(defaults)}).validate()
    return config, args


def build_trainer(config):
    config.validate()
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import DPOConfig
    from ..data.loaders import load_prepared
    from .integration import TrainingSampler
    from ..core.rows import SourceRows
    from ..core.samplers import DUCBSampler, UniformSampler
    from .trainers import MultiSourceDPOTrainer

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("this reproduction supports one process/GPU")
    if config.precision == "bf16" and not torch.cuda.is_available():
        raise RuntimeError("BF16 reproduction requires CUDA; use --precision fp32 for CPU checks")
    set_seed(config.seed)  # Before source order, model, and adapter initialization.
    train, evaluations = load_prepared(config.data_dir)
    rows = {}
    for row, source in enumerate(train["data_source"]):
        rows.setdefault(source, []).append(row)
    sources = sorted(rows)
    policy = (DUCBSampler(sources, horizon=config.horizon,
                          pairs_per_step=config.batch_size * config.accumulation_steps,
                          eps=config.ducb_eps) if config.sampler == "ducb" else UniformSampler(sources))
    sampling = TrainingSampler(SourceRows(policy, rows, seed=config.seed))
    tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.model_revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.model, revision=config.model_revision,
        torch_dtype=torch.bfloat16 if config.precision == "bf16" else torch.float32)
    signature = {k: v for k, v in asdict(config).items() if k not in ("steps", "output_dir", "data_dir")}
    return MultiSourceDPOTrainer(
        model=model, processing_class=tokenizer, train_dataset=train, eval_dataset=evaluations,
        sampling=sampling, stop_after=config.steps, run_signature=signature,
        reference_first=config.reference_first,
        args=DPOConfig(
            output_dir=config.output_dir, seed=config.seed, data_seed=config.seed,
            max_steps=config.horizon, learning_rate=config.learning_rate,
            lr_scheduler_type="cosine", optim="adamw_torch_fused",
            per_device_train_batch_size=config.batch_size,
            per_device_eval_batch_size=1, gradient_accumulation_steps=config.accumulation_steps,
            max_length=config.max_length, beta=config.dpo_beta, loss_type="sigmoid",
            bf16=config.precision == "bf16", fp16=False, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            dataloader_num_workers=0, remove_unused_columns=False, ignore_data_skip=True,
            eval_strategy="steps", eval_steps=config.eval_steps, eval_on_start=True,
            save_steps=config.eval_steps, save_total_limit=1, logging_steps=1, report_to=[],
        ),
        peft_config=LoraConfig(r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM"),
    )


def main(argv=None):
    config, args = arguments(argv)
    if args.dry_run:
        print(json.dumps(asdict(config), indent=2))
        return
    output = Path(config.output_dir)
    if not args.resume and output.exists():
        raise FileExistsError(f"choose a fresh output directory: {output}")
    if args.resume and not (args.resume / "sampler.json").is_file():
        raise FileNotFoundError(args.resume / "sampler.json")
    trainer = build_trainer(config)
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        (output / "run_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_model(str(output / "final"))
    trainer.sampler_checkpoint.save(output / "final" / "sampler.json")


if __name__ == "__main__":
    main()
