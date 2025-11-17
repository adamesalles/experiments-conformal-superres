# Image Super-Resolution with Guarantees via Conformalized Generative Models

This repository contains the code for the NeurIPS 2025 paper "Image Super-Resolution with Guarantees via Conformalized Generative Models" by Eduardo Adame, Daniel Csillag, and Guilherme Tegoni Goedert.

**Paper Links:**
- [arXiv](https://arxiv.org/pdf/2502.09664)
- [NeurIPS 2025 Poster](https://neurips.cc/virtual/2025/loc/san-diego/poster/117061)
- [EurIPS 2025 Poster](https://eurips.cc/conference/posters/#poster:117061)

## Abstract

The increasing use of generative ML foundation models for image restoration tasks such as super-resolution calls for robust and interpretable uncertainty quantification methods. We address this need by presenting a novel approach based on conformal prediction techniques to create a 'confidence mask' capable of reliably and intuitively communicating where the generated image can be trusted. Our method is adaptable to any black-box generative model, including those locked behind an opaque API, requires only easily attainable data for calibration, and is highly customizable via the choice of a local image similarity metric. We prove strong theoretical guarantees for our method that span fidelity error control (according to our local image similarity metric), reconstruction quality, and robustness in the face of data leakage. Finally, we empirically evaluate these results and establish our method's solid performance.

## Installation

### Requirements
- Python 3.11 (required, <3.12)
- [uv](https://github.com/astral-sh/uv) package manager (recommended)

### Setup
```bash
# Install dependencies using uv
cd src
uv sync

# Or using pip
pip install -e src/
```

## Project Structure

### Core Modules

- **`src/base_model.py`**: Protocol definition for super-resolution model interface
- **`src/conformal.py`**: Core conformal calibration implementation with dynamic programming and bisection search methods for computing risk-controlling thresholds
- **`src/super_resolution.py`**: Wrapper for LDM-based super-resolution models from HuggingFace diffusers

### Calibration Scripts

- **`src/calibrate.py`**: Main calibration script for LIU4K dataset using conformal prediction
- **`src/calibrate_col.py`**: Calibration with colorization-specific handling
- **`src/contamination.py`**: Contamination analysis for evaluating conformal prediction coverage

### Mask Generation

Uncertainty masks are generated based on variance across multiple super-resolution predictions:

- **`src/masks/generate_masks.py`**: JAX/Flax implementation for variance-based mask generation
- **`src/masks/generate_masks_div2k.py`**: Mask generation for DIV2K dataset
- **`src/masks/generate_masks_col.py`**: Mask generation with colorization-specific handling

### Calculations and Metrics

- **`src/calculations/calculate_psnr.py`**: PSNR metric computation
- **`src/calculations/calculate_psnr_div2k.py`**: PSNR for DIV2K dataset
- **`src/calculations/calculate_avg_mask.py`**: Compute average mask coverage statistics
- **`src/calculations/calculate_avg_mask_div2k.py`**: Mask statistics for DIV2K
- **`src/calculations/calculate_contamination.py`**: Analyze contamination rates
- **`src/calculations/calculate_table.py`**: Generate results tables for paper
- **`src/calculations/calculate_table_div2k.py`**: Results tables for DIV2K dataset

### Figure Reproduction

All figures from the paper can be reproduced:

- **`src/figures/fig1.py`** through **`src/figures/fig7.py`**: Individual figure generation scripts
- **`src/figures/generate_all_imgs.sh`**: Batch script to generate all figures at once

```bash
# Generate all figures
bash src/figures/generate_all_imgs.sh

# Or generate individual figures
uv run python -m src.figures.fig1
```

### Baseline Methods

Implementations of comparison methods:

- **`src/baseline_methods/angelopoulos.py`**: Angelopoulos et al. conformal prediction baseline
- **`src/baseline_methods/kutiel.py`**: Kutiel et al. conformal prediction baseline

### Super-Resolution Backends

- **`src/SinSR/inference.py`**: Modification of the wrapper for [SinSR model](https://github.com/wyf0912/SinSR) inference

### Utilities

- **`src/brusher/app.py`**: Flask web application for manual mask annotation and visualization
- **`src/cleaner.py`**: Cleanup script for removing invalid output files
- **`src/move_images.py`**: Utility to organize SinSR generated images

## Usage

### Running Calibration

```bash
# Calibrate on LIU4K dataset
uv run python -m src.calibrate

# Calibrate with colorization-specific handling
uv run python -m src.calibrate_col
```

### Generating Masks

```bash
# Generate uncertainty masks
uv run python -m src.masks.generate_masks

# Generate masks for DIV2K
uv run python -m src.masks.generate_masks_div2k
```

### Computing Metrics

```bash
# Calculate PSNR
uv run python -m src.calculations.calculate_psnr

# Calculate average mask coverage
uv run python -m src.calculations.calculate_avg_mask

# Analyze contamination rates
uv run python -m src.calculations.calculate_contamination
```

### Running Baseline Methods

```bash
# Angelopoulos et al. method
uv run python -m src.baseline_methods.angelopoulos --test

# Kutiel et al. method
uv run python -m src.baseline_methods.kutiel --residuals
```

## Key Implementation Details

- **Color Space**: All metrics and conformal risk computations are performed in LAB color space (not RGB)
- **Risk Function**: Supremum of L1 error over confident regions in LAB space
- **Optimization**: Performance-critical loops use Numba JIT compilation
- **Type Safety**: Array shapes are annotated using `jaxtyping` for improved code clarity

## Data

This code expects datasets to be organized in the following structure:
```
../SinSR/datasets/
  LIU4K_v2_train/
      Animal/
      Building/
      Mountain/
      Street/
  LIU4K_v2_valid/
      Animal/
      Building/
      Mountain/
      Street/
```

The code assumes the SinSR repository exists as a sibling directory to this repository. Datasets without sub-folders are equivalent to DIV2K.

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{adame2025conformal,
  title={Image Super-Resolution with Guarantees via Conformalized Generative Models},
  author={Adame, Eduardo and Csillag, Daniel and Goedert, Guilherme Tegoni},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Authors

- [Eduardo Adame](https://eadame.ovh) (eduardo.salles@fgv.br)
- [Daniel Csillag](https://dccsillag.xyz) (daniel.csillag@fgv.br)
- [Guilherme Tegoni Goedert](https://gtgoedert.com) (guilherme.goedert@fgv.br)
