# Dynamic Minimax Regret Optimization for Robust LLM Post-Training

**Accepted at ICLR 2027.**

Chengbo Zang<sup>1</sup>, Haoyu Dong<sup>1,2</sup>, Mehmet Kerem Turkcan<sup>3</sup>, Gil Zussman<sup>1</sup>, Zoran Kostic<sup>1</sup>, Javad Ghaderi<sup>1</sup>

> <sup>1</sup>Department of Electrical Engineering, Columbia University<br>
> <sup>2</sup>Department of Computer Science & Engineering, University of California, Santa Cruz<br>
> <sup>3</sup>Department of Civil Engineering, Columbia University

[![arXiv](https://img.shields.io/badge/arXiv-2610.06329-B31B1B.svg)](https://arxiv.org/abs/2610.06329) [![DUCB on veRL](https://img.shields.io/badge/veRL-Recipe-6D4BC3.svg)](https://github.com/zk2172-columbia/verl-recipe/tree/ducb/ducb) [![license](https://img.shields.io/badge/License-Apache_2.0-15856B.svg)](LICENSE)<br>
[![lab](https://img.shields.io/badge/lab-AIDL_Lab-1D4F91.svg)](https://www.aidl.ee.columbia.edu) [![lab](https://img.shields.io/badge/lab-NEAL-1D4F91.svg)](https://www.ee.columbia.edu/~jghaderi/) [![lab](https://img.shields.io/badge/lab-wim.net-1D4F91.svg)](https://wimnet.ee.columbia.edu)

## Overview

We introduce **DUCB-OGD**, a dynamic data sampling algorithm for robust LLM post-training. Using only feedback from sampled mini-batches, DUCB adaptively prioritizes underperforming data sources through discounted loss estimates and uncertainty-aware exploration. The algorithm requires no historical data re-evaluation and integrates seamlessly into standard training pipelines. We establish a dynamic minimax regret bound of $\tilde{O}(K^{1/4}T^{3/4})$ and demonstrate improved worst-group performance across SFT, DPO, and GRPO with negligible computational overhead.

## Quick Start

### Installation

See the [official TRL installation guide](https://huggingface.co/docs/trl/en/installation) for environment setup. This implementation is currently tested against TRL 0.29.1.

Install the training dependencies with the command below. The `train` extra pins TRL and PyTorch and includes PEFT for LoRA and NumPy for the sampler. The DPO example uses one CUDA GPU with BF16 support.

```bash
python -m pip install -e '.[train]'
```

### Prepare the data

Download and prepare the [HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) preference data. The processor excludes tied preferences and the general domain, then writes a shared training set and separate validation sets for *Code*, *Multilingual*, and *STEM*. Choose a fresh output directory.

```bash
python -m src.data.processors.helpsteer3 --output data/helpsteer3
```

The processor defaults to the HelpSteer3 revision used in our runs. Use `--revision` to select another version.

### Compare uniform sampling and DUCB

Train Qwen2.5-3B-Instruct on HelpSteer3 with uniform source sampling first, then DUCB. Both configurations use seed 42 and 1,000 optimizer steps of 16 preference pairs each (16,000 pairs per run).

```bash
python run.py --config \
  configs/helpsteer3_uniform.json \
  configs/helpsteer3_ducb.json
```

Each config specifies a separate run directory under `outputs/`. Fresh runs require unused directories. The latest `checkpoint-*/trainer_state.json` contains the training and evaluation history. The `final/` directory contains the LoRA adapter and sampler state.

## Results

At 1,000 steps on HelpSteer3, DUCB improved minimum source accuracy over uniform sampling on all three seeds. The mean gain was **1.65 percentage points (pp)** for minimum accuracy and **0.50 pp** for average accuracy. The reproduction runs on an A100 40G GPU and adopts explicit RNG initialization.

| Sampler | Code / Multilingual / STEM | Minimum | Average |
| --- | ---: | ---: | ---: |
| Uniform (%) | 82.02 / 83.84 / 79.29 | 79.29 | 81.72 |
| DUCB (%) | 82.79 / 82.93 / 80.93 | **80.93** | **82.22** |
| Δ (pp) | +0.77 / −0.91 / +1.65 | **+1.65 ± 0.89** | **+0.50 ± 0.28** |

![ducb](results/helpsteer3/comparison.png)

*Fig. Sampling weights and minimum source-wise accuracies for uniform and DUCB.*

## veRL integration

The [DUCB recipe](https://github.com/zk2172-columbia/verl-recipe/tree/ducb/ducb) for veRL v0.10.0 compares uniform sampling and DUCB on ARC, Countdown, and Zebra using synchronous GRPO.

## Limitations

- **Synchronous training.** DUCB updates sampling probabilities once per optimizer step. Asynchronous training and data-loader prefetching are currently untested.
- **Source-level sampling.** DUCB adapts sampling probabilities across predefined data sources. It does not perform example-level selection within each source.

## Acknowledgments

This work was supported in part by NSF grant CNS-2450567 and EEC-2133516, NSF grant CNS-2038984 and corresponding support from the Federal Highway Administration (FHA), MediaTek Inc USA, NSF grant CNS-2148128 and by funds from federal agency and industry partners as specified in the Resilient \& Intelligent NextG Systems (RINGS) program, and ARO grant W911NF2210031. We gratefully acknowledge use of the research computing resources of the Empire AI Consortium, Inc, with support from Empire State Development of the State of New York, the Simons Foundation, and the Secunda Family Foundation. We would also like to thank the anonymous reviewers for their suggestions and insights that improved this work.

## Citation

C. Zang, H. Dong, M. K. Turkcan, G. Zussman, Z. Kostic, and J. Ghaderi, “Dynamic minimax regret optimization for robust LLM post-training,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2027. [Online]. Available: https://arxiv.org/abs/2610.06329
