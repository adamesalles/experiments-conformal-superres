# Authors: Eduardo Adame, Daniel Csillag, Guilherme Tegoni Goedert
# Compute average mask coverage statistics for DIV2K dataset

import os
import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from torchvision.transforms import CenterCrop
from skimage.color import rgb2lab, lab2rgb
from skimage.transform import rescale
from imageio.v3 import imread
from PIL import Image
from tqdm import tqdm
import pandas as pd
from icecream import ic
from scipy.signal import convolve2d  # type: ignore
from scipy.stats import bootstrap  # type: ignore

parser = argparse.ArgumentParser()
parser.add_argument("--force", action="store_true")
args = parser.parse_args()
force = args.force

root_path = Path(__file__).parent.parent.parent
sinsr_path = root_path.parent / "SinSR"


dataset_basename = "DIV2K_valid_HR"

downscaled_path = sinsr_path / "datasets" / (dataset_basename + "_downscaled")
output_path = root_path / "output_sinsr" / dataset_basename
dataset_path = sinsr_path / "datasets" / dataset_basename
diffs_path = sinsr_path / "masks" / dataset_basename
table_path = root_path / "table_data_div2k"
table_path.mkdir(exist_ok=True)

angelopoulos_path = root_path / "masks_angelopoulos_new/DIV2K_valid_HR_intervals"

kutiel_path = root_path / "masks_kutiel"


valid_fnames = [
    fname.stem
    for fname in tqdm(dataset_path.resolve().glob("*.png"))
    if fname.is_file()
]


non_semantic_kernel_sizes = [32, 64]
semantic_kernel_sizes = [32, 64]

mask = "s64_varmask"
configs = [
    {
        "name": "Non-semantic $D_p$",
        "save_path": table_path
        / f"avg_mask_fidelity_non-semantic_dim{kernel_size}.csv",
        "thresholds_path": root_path
        / f"conformal/sinsr-thresholds-s64-dp{kernel_size}-bs.json",
        "kernel_size": kernel_size,
    }
    for kernel_size in non_semantic_kernel_sizes
]

configs += [
    {
        "name": "Semantic $D_p$",
        "save_path": table_path / f"avg_mask_fidelity_semantic_dim{kernel_size}.csv",
        "thresholds_path": root_path
        / f"conformal/sinsr-thresholds-s64-d{kernel_size}-bs.json",
        "kernel_size": kernel_size,
    }
    for kernel_size in semantic_kernel_sizes
]


def my_left_corner_crop(x):
    return x[:1024, :1024]


def my_rgb2lab(x):
    x = rgb2lab(x)
    return x / np.array([[[100, 127 * 2, 127 * 2]]]) + np.array([[[0, 0.5, 0.5]]])


def safemax(x):
    if len(x) == 0:
        return 0
    else:
        return np.max(x)


def infer_mean(x: list[float]) -> tuple[float, float]:
    if len(x) < 2:
        # If we have fewer than 2 samples, return the mean with zero confidence interval
        return (np.mean(x) if len(x) > 0 else 0.0, 0.0)

    result = bootstrap(
        (x,),
        np.mean,
        confidence_level=0.95,
        n_resamples=500,
        method="basic",
        random_state=np.random.default_rng(),
    )
    return (
        result.confidence_interval.low + result.confidence_interval.high
    ) * 0.5, result.confidence_interval.high - result.confidence_interval.low


alphas = [0.075, 0.1, 0.2, 0.3]


def find_quantile(prob_masks, alpha):
    quantiles = []
    for prob_mask in prob_masks:
        quantile = np.quantile(prob_mask, alpha)
        quantiles.append(quantile)

    return np.mean(quantiles)


prob_masks = [
    np.load(output_path / f"{i}_{mask}.npy")
    for i in tqdm(valid_fnames, desc="load masks")
]

for config in tqdm(configs, desc="configurations"):
    kernel_size = config["kernel_size"]

    alphas = []
    avg_mask_size_error = []
    avg_mask_size_error_interval = []

    with open(config["thresholds_path"], "r", encoding="utf-8") as file:
        thresholds = json.load(file)

    for alpha, threshold in tqdm(thresholds.items()):
        alpha = float(alpha)
        if alpha > 0.50:
            continue

        eff_samples = [
            np.mean(
                ((prob_mask - prob_mask.min()) / (prob_mask.max() - prob_mask.min()))
                > threshold
            )
            for prob_mask in prob_masks
        ]

        mask_size_err = infer_mean(eff_samples)

        alphas.append(alpha)
        avg_mask_size_error.append(mask_size_err[0])
        avg_mask_size_error_interval.append(mask_size_err[1])

    # Creating a DataFrame
    df = pd.DataFrame(
        {
            "FidelityLevel": alphas,
            "AverageConformalMaskSize": avg_mask_size_error,
            "AverageConformalMaskSizeInterval": avg_mask_size_error_interval,
        }
    )

    # Save DF
    config["df"] = df
    df.to_csv(config["save_path"], index=False)
