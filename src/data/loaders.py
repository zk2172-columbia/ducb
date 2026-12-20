"""Load any prepared DPO dataset with per-source evaluation splits."""
from pathlib import Path


def load_prepared(data_dir):
    from datasets import load_from_disk
    data_dir = Path(data_dir)
    train = load_from_disk(str(data_dir / "train_dpo"))
    evaluations = {p.name[len("eval_"):-len("_dpo")]: load_from_disk(str(p))
                   for p in sorted(data_dir.glob("eval_*_dpo"))}
    required = {"prompt", "chosen", "rejected", "data_source"}
    for dataset in [train, *evaluations.values()]:
        if not len(dataset) or not required <= set(dataset.column_names):
            raise ValueError("expected nonempty DPO data with prompt/chosen/rejected/data_source")
    if set(evaluations) != set(train["data_source"]):
        raise ValueError("expected an evaluation split for every training source")
    for source, dataset in evaluations.items():
        if set(dataset["data_source"]) != {source}:
            raise ValueError(f"mixed source labels in evaluation split {source}")
    return train, evaluations
