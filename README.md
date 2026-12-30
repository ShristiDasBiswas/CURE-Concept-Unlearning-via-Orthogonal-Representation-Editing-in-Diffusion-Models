# CURE: Concept Unlearning via Orthogonal Representation Editing in Diffusion Models

**NeurIPS 2025 — Spotlight**

Shristi Das Biswas · Arani Roy · Kaushik Roy

[![arXiv](https://img.shields.io/badge/arXiv-2505.12677-b31b1b.svg)](https://arxiv.org/abs/2505.12677)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://sites.google.com/view/cure-unlearning/home)
[![NeurIPS](https://img.shields.io/badge/NeurIPS-2025%20Spotlight-purple)](https://neurips.cc/)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Diffusers-yellow)](https://github.com/huggingface/diffusers)

## 🔔 News

- **December 2026:** CURE implementation and interactive notebooks are now available, with support for Stable Diffusion 1.4, 1.5, and SDXL.
- **September 2025:** CURE accepted at NeurIPS 2025 as a Spotlight presentation!

## Overview

CURE is a training-free concept unlearning framework that selectively
removes undesired concepts from pre-trained diffusion models through
closed-form weight-space editing.

At its core, CURE introduces the **Spectral Eraser**, which identifies
and isolates concept-specific representational subspaces through
singular value decomposition (SVD) of text embeddings associated with
concepts to forget and retain.

The resulting erasure operator directly modifies the cross-attention
projections of the diffusion model, suppressing targeted concepts
while preserving unrelated generative capabilities.

CURE further introduces a spectral expansion mechanism that regulates
the strength of concept erasure, balancing forgetting and preservation.

### Highlights

- **Training-free:** No training data, backpropagation, or fine-tuning.
- **Efficient:** Concept erasure in as little as 2 seconds in our reported experiments.
- **Selective:** Suppresses undesired concepts while preserving unrelated generation capabilities.
- **Versatile:** Supports artistic styles, objects, identities, and explicit content.
- **Multi-concept:** Supports the removal of multiple concepts in a single editing workflow.

## Installation

Clone the repository:

```bash
git clone https://github.com/ShristiDasBiswas/CURE-Concept-Unlearning-via-Orthogonal-Representation-Editing-in-Diffusion-Models.git

cd CURE-Concept-Unlearning-via-Orthogonal-Representation-Editing-in-Diffusion-Models
```

Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate cure
```

## 🚀 Getting Started

The easiest way to explore CURE is through our interactive Jupyter
notebooks, which provide a complete end-to-end workflow for concept
unlearning and image generation.

| Notebook | Base Model |
|---|---|
| [CURE — SD 1.4](notebooks/cure_sd1p4.ipynb) | Stable Diffusion 1.4 |
| [CURE — SD 1.5](notebooks/cure_sd1p5.ipynb) | Stable Diffusion 1.5 |

Each notebook demonstrates:

- Concept unlearning for different categories of concepts.
- Generation and storage of edited model weights.
- Loading and switching between original and edited weights.
- Side-by-side image generation using identical seeds.
- Qualitative evaluation of concept erasure and preservation.

Launch Jupyter from the notebooks directory:

```bash
cd notebooks
jupyter notebook
```

If Jupyter is not installed, run `pip install notebook` in the activated
environment.

## Concept Unlearning via CLI

For standalone concept unlearning, use `trainscripts/cure.py`.

### Object Erasure

```bash
python trainscripts/cure.py \
    --model_id sd1p4 \
    --edit_concepts "airplane" \
    --guide_concepts "" \
    --concept_type object \
    --alpha 1 \
    --exp_name airplane_cure_sd1p4
```

### Artistic Style Erasure

```bash
python trainscripts/cure.py \
    --model_id sd1p4 \
    --edit_concepts "Van Gogh" \
    --guide_concepts "art" \
    --concept_type art \
    --alpha 2 \
    --exp_name vangogh_cure_sd1p4
```

### Multi-Concept Erasure

Specify multiple target concepts using semicolon-separated strings:

```bash
python trainscripts/cure.py \
    --model_id sd1p5 \
    --edit_concepts "Van Gogh;Monet" \
    --guide_concepts "art" \
    --concept_type art \
    --alpha 2 \
    --exp_name multi_concept_cure
```

A single guide concept can be shared across multiple target concepts,
or individual guide concepts can be provided for each target.

### SDXL

```bash
python trainscripts/cure.py \
    --model_id sdxl \
    --edit_concepts "airplane" \
    --guide_concepts "" \
    --concept_type object \
    --exp_name airplane_cure_sdxl
```

## Supported Models

| Architecture | Model Identifier | CLI | Notebook |
|---|---|---|---|
| Stable Diffusion 1.4 | `sd1p4` | ✅ | ✅ |
| Stable Diffusion 1.5 | `sd1p5` | ✅ | ✅ |
| Stable Diffusion XL | `sdxl` | ✅ | — |

Other compatible Hugging Face checkpoints can be specified directly
using `--model_id`.

## Configuration

| Argument | Description | Default |
|---|---|---|
| `--edit_concepts` | Concepts to erase, separated by semicolons | Required |
| `--guide_concepts` | Concepts to retain or guide towards | Automatic |
| `--concept_type` | Concept category: `art` or `object` | Required |
| `--model_id` | Base diffusion model | `sdxl` |
| `--alpha` | Spectral erasure strength | `2.0` |
| `--lamb` | Optional regularizer overriding `alpha` | `None` |
| `--repeats` | Number of applications of the composed edit | `32` |
| `--tokens` | Token selection: `tail` or `full` | `tail` |
| `--expand_prompts` | Enable prompt-template expansion | `false` |
| `--device` | Computation device | `cuda:0` |
| `--save_dir` | Directory for edited weights | `cure_models` |
| `--exp_name` | Output checkpoint name | `cure_sdxl_test` |

When no guide concept is provided, CURE defaults to `art` for artistic
styles and an empty prompt for objects.

To view all available arguments:

```bash
python trainscripts/cure.py --help
```

## Edited Model Weights

CURE saves the edited cross-attention key and value projection weights
in Safetensors format:

```text
cure_models/<exp_name>.safetensors
```

These lightweight checkpoints can be loaded into the corresponding
pre-trained diffusion model without repeating the concept unlearning
process.

Refer to the interactive notebooks for examples of checkpoint loading,
weight restoration, and image generation.

### Original Paper Checkpoints

Sample pre-unlearned model weights from our original experiments
remain available for reproducibility.

📁 [Download original model weights](https://drive.google.com/drive/folders/1HCFa2APFPsJbtq8uBf-dUMge-H-1G2Xn?usp=drive_link)

These checkpoints are distributed in the original `.pt` format,
separately from the Safetensors checkpoints produced by the current
implementation.

## Repository Structure

```text
CURE/
├── trainscripts/
│   └── cure.py
├── notebooks/
│   ├── cure_sd1p4.ipynb
│   └── cure_sd1p5.ipynb
├── data/
├── environment.yml
└── README.md
```

## Citation

If you find CURE useful in your research, please consider citing:

```bibtex
@article{biswas2025cure,
  title={CURE: Concept Unlearning via Orthogonal Representation Editing in Diffusion Models},
  author={Biswas, Shristi Das and Roy, Arani and Roy, Kaushik},
  journal={arXiv preprint arXiv:2505.12677},
  year={2025}
}
```

## Community

We welcome questions, feedback, and contributions. If you encounter
an issue or explore an interesting application of CURE, feel free to
open a GitHub issue or submit a pull request.

⭐ If you find this work useful, consider starring the repository!
