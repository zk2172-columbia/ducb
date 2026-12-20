"""HelpSteer3 preference conversion, preserving the original plain-text format."""
import argparse
from pathlib import Path


HELPSTEER3_REVISION = "f6d145777bcbde96137596340fab89793acd1031"


def format_context_as_prompt(context):
    if isinstance(context, str):
        return context
    if isinstance(context, list):
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}"
                         if isinstance(m, dict) else str(m) for m in context)
    return str(context)


def convert_example(example):
    preference = example["overall_preference"]
    if preference == 0:
        return None
    chosen, rejected = ((example["response2"], example["response1"]) if preference > 0
                        else (example["response1"], example["response2"]))
    return {"prompt": format_context_as_prompt(example["context"]).rstrip() + "\n\n",
            "chosen": chosen.lstrip(), "rejected": rejected.lstrip(),
            "data_source": example["data_source"] if "data_source" in example else example["domain"]}


def prepare_splits(dataset, drop_domain="general"):
    from datasets import concatenate_datasets

    def convert(split):
        required = {"context", "response1", "response2", "overall_preference", "domain"}
        if not required <= set(split.column_names):
            raise ValueError(f"missing HelpSteer3 columns: {required - set(split.column_names)}")
        kept = split.filter(lambda row: row["domain"] != drop_domain and row["overall_preference"] != 0)
        if not len(kept):
            raise ValueError("no non-tied pairs remain")
        return kept.map(convert_example, remove_columns=split.column_names)

    train, validation = convert(dataset["train"]), convert(dataset["validation"])
    sources = sorted(set(train["data_source"]))
    if set(validation["data_source"]) != set(sources):
        raise ValueError("training and validation domains must match")
    parts = {s: train.filter(lambda row, s=s: row["data_source"] == s) for s in sources}
    evaluations = {s: validation.filter(lambda row, s=s: row["data_source"] == s) for s in sources}
    return concatenate_datasets(list(parts.values())), evaluations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="local raw DatasetDict; otherwise fetch NVIDIA HelpSteer3")
    parser.add_argument("--revision", default=HELPSTEER3_REVISION,
                        help="HelpSteer3 revision (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=Path("data/helpsteer3"))
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    from datasets import load_dataset, load_from_disk
    raw = (load_from_disk(str(args.input)) if args.input else
           load_dataset("nvidia/HelpSteer3", "preference", revision=args.revision))
    train, evaluations = prepare_splits(raw)
    args.output.mkdir(parents=True, exist_ok=False)
    train.save_to_disk(str(args.output / "train_dpo"))
    for source, dataset in evaluations.items():
        dataset.save_to_disk(str(args.output / f"eval_{source}_dpo"))


if __name__ == "__main__":
    main()
