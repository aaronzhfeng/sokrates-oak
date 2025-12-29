<div align="center">

# SOKRATES

**Distilling Symbolic Knowledge into Option-Level Reasoning via Solver-Guided Preference Optimization**

[![Paper](https://img.shields.io/badge/Paper-AAAI--26_Bridge-blue)](paper/sokrates.pdf)
[![Models](https://img.shields.io/badge/🤗_Models-HuggingFace-yellow)](https://huggingface.co/Moonlight556)
[![Dataset](https://img.shields.io/badge/🤗_Dataset-HuggingFace-yellow)](https://huggingface.co/datasets/Moonlight556/sokrates-prontoqa-data)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*Accepted at AAAI-26 Bridge Workshop on Logical and Symbolic Reasoning in Language Models*

</div>

---

## The Problem

LLMs achieve high accuracy on logical reasoning benchmarks—but **94% accuracy masks 2% valid proofs**. Models produce plausible-sounding rationales that frequently contain invalid inference steps, hidden contradictions, or skipped derivations. The right answer emerges *despite*, not *because of*, the reasoning process.

## Our Solution

**SOKRATES** (Symbolic Option-Knowledge Reasoning Alignment via Trace Evaluation with Solver) is a neuro-symbolic method that:

1. **Optionizes proofs** → Represents reasoning as sequences of discrete inference-rule *options* (`MODUS_PONENS`, `UNIV_INSTANTIATION`, etc.)
2. **Verifies with solver** → Checks each step using a first-order logic solver
3. **Aligns via DPO** → Uses solver feedback to construct preference pairs for Direct Preference Optimization
4. **Iterates** → Runs generate→verify→train cycles following Sutton's Options and Knowledge (OaK) framework

## Results

| Model | Accuracy | Step Validity | Trace Validity |
|-------|----------|---------------|----------------|
| Base (Qwen3-8B) | 85.0% | — | — |
| + SFT | 94.2% | 27.3% | 2.1% |
| + OaK-DPO (3 iter) | **97.6%** | **98.5%** | **92.0%** |

**44× improvement** in logically sound proofs (2.1% → 92.0%), with zero-shot transfer to FOLIO (+7.9% accuracy).

---

## 🤗 Pretrained Models

All models available on HuggingFace:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "Moonlight556/sokrates-qwen3-8b-prontoqa-oak-dpo-iter3",
    torch_dtype="bfloat16",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(
    "Moonlight556/sokrates-qwen3-8b-prontoqa-oak-dpo-iter3"
)
```

| Model | Accuracy | Link |
|-------|----------|------|
| SFT (Optionized) | 94.2% | [`sokrates-qwen3-8b-prontoqa-sft-optionized`](https://huggingface.co/Moonlight556/sokrates-qwen3-8b-prontoqa-sft-optionized) |
| OaK-DPO Iter 1 | 96.8% | [`sokrates-qwen3-8b-prontoqa-oak-dpo-iter1`](https://huggingface.co/Moonlight556/sokrates-qwen3-8b-prontoqa-oak-dpo-iter1) |
| OaK-DPO Iter 2 | 98.1% | [`sokrates-qwen3-8b-prontoqa-oak-dpo-iter2`](https://huggingface.co/Moonlight556/sokrates-qwen3-8b-prontoqa-oak-dpo-iter2) |
| **OaK-DPO Iter 3** | **97.6%** | [`sokrates-qwen3-8b-prontoqa-oak-dpo-iter3`](https://huggingface.co/Moonlight556/sokrates-qwen3-8b-prontoqa-oak-dpo-iter3) |

## 📊 Dataset

Training data and generated traces: [`Moonlight556/sokrates-prontoqa-data`](https://huggingface.co/datasets/Moonlight556/sokrates-prontoqa-data)

```python
from datasets import load_dataset

train_data = load_dataset(
    "Moonlight556/sokrates-prontoqa-data", 
    data_files="processed/prontoqa_train.jsonl",
    split="train"
)
```

---

## Quick Start

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/sokrates-oak.git
cd sokrates-oak
pip install -e .
```

### 1. Prepare Data

```bash
python scripts/prepare_data.py --raw-dir data/raw --output-dir data/processed
```

### 2. Supervised Fine-Tuning

```bash
python scripts/train_sft.py \
    --config configs/training.yaml \
    --data data/processed/prontoqa_train.jsonl \
    --output-dir outputs/sft
```

### 3. OaK-DPO Loop

```bash
python scripts/run_oak_dpo.py \
    --config configs/training.yaml \
    --sft-model outputs/sft/final \
    --train-data data/processed/prontoqa_train.jsonl \
    --iterations 3
```

### 4. Evaluate

```bash
python scripts/evaluate.py \
    --model outputs/oak_loop/checkpoints/iter_2/model \
    --data data/processed/prontoqa_test.jsonl \
    --output-dir outputs/evaluation
```

---

## Method Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         SOKRATES Pipeline                                │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────────────────┐  │
│  │  Raw     │───▶│ Optionize    │───▶│  SFT Training                │  │
│  │  Dataset │    │ Proofs       │    │  (Learn Thought/Action)      │  │
│  └──────────┘    └──────────────┘    └──────────────────────────────┘  │
│                                                    │                    │
│                                                    ▼                    │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │                     OaK-DPO Loop (×3 iterations)                 │  │
│  │  ┌────────────┐   ┌────────────┐   ┌────────────┐   ┌─────────┐  │  │
│  │  │ Generate   │──▶│ Verify w/  │──▶│ Build DPO  │──▶│ Train   │  │  │
│  │  │ Traces     │   │ Solver     │   │ Pairs      │   │ DPO     │  │  │
│  │  └────────────┘   └────────────┘   └────────────┘   └─────────┘  │  │
│  │        ▲                                                  │      │  │
│  │        └──────────────────────────────────────────────────┘      │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Option Vocabulary

| Option | Description | Example |
|--------|-------------|---------|
| `MODUS_PONENS` | P ∧ (P→Q) ⊢ Q | "Socrates is a man" + "All men are mortal" → "Socrates is mortal" |
| `MODUS_TOLLENS` | ¬Q ∧ (P→Q) ⊢ ¬P | "Not mortal" + "Men are mortal" → "Not a man" |
| `UNIV_INSTANTIATION` | ∀x.P(x) ⊢ P(c) | "All cats are mammals" → "Felix is a mammal" |
| `AND_ELIM` | P∧Q ⊢ P | "Cold and rainy" → "Cold" |
| `CONCLUDE` | Terminal step | TRUE / FALSE / UNKNOWN |

### Example Trace

```
Premises:
  [0] Alex is a tumpus.
  [1] Every tumpus is a wumpus.
  [2] Every wumpus is floral.

Conclusion: Alex is floral.

Reasoning:
Thought: Since Alex is a tumpus and every tumpus is a wumpus, Alex is a wumpus.
Action:
    <Option type="MODUS_PONENS" args="[0, 1]" />
Thought: Since Alex is a wumpus and every wumpus is floral, Alex is floral.
Action:
    <Option type="MODUS_PONENS" args="[3, 2]" />
Thought: This matches the conclusion.
Action:
    <Option type="CONCLUDE" args="[0]" />
```

---

## Project Structure

```
sokrates-llm/
├── configs/              # Training configurations
├── src/
│   ├── data/            # Data structures and optionization
│   ├── models/          # Option success predictor (q̂)
│   ├── solvers/         # FOL verification (PrOntoQA, FOLIO/Z3)
│   ├── training/        # SFT and DPO pipelines
│   ├── inference/       # Constrained trace generation
│   └── evaluation/      # Metrics and calibration
├── scripts/             # Training and evaluation scripts
├── tests/               # Unit tests
└── paper/               # Published paper
```

---

## Citation

```bibtex
@inproceedings{feng2026sokrates,
  title={{SOKRATES}: Distilling Symbolic Knowledge into Option-Level Reasoning 
         via Solver-Guided Preference Optimization},
  author={Feng, Zhaoxiang and Lewis, David Scott},
  booktitle={AAAI-26 Bridge Workshop on Logical and Symbolic Reasoning 
             in Language Models},
  year={2026}
}
```

## Acknowledgments

- **PrOntoQA**: Saparov & He (ICLR 2023)
- **FOLIO**: Han et al. (NeurIPS 2022)
- **Options and Knowledge**: Sutton et al. (2023)

## License

MIT License — see [LICENSE](LICENSE) for details.

