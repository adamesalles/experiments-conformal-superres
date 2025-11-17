# Authors: Eduardo Adame, Daniel Csillag, Guilherme Tegoni Goedert
# Compute average mask coverage statistics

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


dataset_basename = "LIU4K_v2_valid"
subdatasets = ["Animal", "Building", "Mountain", "Street"]

downscaled_path = sinsr_path / "datasets" / (dataset_basename + "_downscaled")
output_path = root_path / "output_sinsr" / dataset_basename
dataset_path = sinsr_path / "datasets" / dataset_basename
diffs_path = sinsr_path / "masks" / dataset_basename
table_path = root_path / "table_data"
table_path.mkdir(exist_ok=True)

angelopoulos_path = root_path / "masks_angelopoulos_new/LIU4K_v2_valid_intervals"

kutiel_path = root_path / "masks_kutiel"


valid_fnames = [
    fname.parent.name + "/" + fname.stem
    for fname in tqdm(dataset_path.resolve().glob("**/*.png"))
    if fname.is_file() and fname.parent.name != "Capture"
]


EPS = 0.001
configs = [
    {
        "name": "kutiel",
        "save_path": table_path / "avg_mask_fidelity_kutiel.csv",
        "thresholds_path": root_path
        / "masks_kutiel/kutiel_LIU4K_v2_train_thresholds.json",
        "masks_path": output_path,
        "mask": "simple_varmask",
    },
    {
        "name": "angelopoulos",
        "save_path": table_path / "avg_mask_fidelity_angelopoulos.csv",
        "thresholds_path": root_path
        / "masks_angelopoulos_new/LIU4K_v2_train_thresholds.json",
        "masks_path": angelopoulos_path,
        "mask": "width",
    },
]


def my_left_corner_crop(x):
    return x[:2048, :2048]


def my_rgb2lab(x):
    x = rgb2lab(x)
    return x / np.array([[[100, 127 * 2, 127 * 2]]]) + np.array([[[0, 0.5, 0.5]]])


def safemax(x):
    if len(x) == 0:
        return 0
    else:
        return np.max(x)


def infer_mean(x: list[float]) -> str:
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


for config in tqdm(configs, desc="configurations"):
    mask = config["mask"]
    masks_path = config["masks_path"]
    name = config["name"]

    prob_masks = [
        np.load(masks_path / f"{i}_{mask}.npy")
        for i in tqdm(valid_fnames, desc="load masks")
    ]

    if name == "angelopoulos":
        prob_masks = [
            np.max(lab2rgb(prob_mask), axis=2)
            for prob_mask in tqdm(prob_masks, desc="lab2rgb")
        ]

    avg_mask_size_error = []
    avg_mask_size_error_interval = []
    with open(config["thresholds_path"], "r", encoding="utf-8") as file:
        thresholds = json.load(file)

    for alpha in tqdm(alphas):
        threshold = thresholds[str(alpha)]

        if alpha > 0.50:
            continue

        if name == "kutiel":
            prob_masks = [
                1 - np.minimum(threshold / (1 - prob_mask / np.max(prob_mask) + EPS), 1)
                for prob_mask in tqdm(prob_masks, desc="kutiel sucks")
            ]

        quantile = find_quantile(prob_masks, alpha)
        ic(quantile)

        eff_samples = [np.mean(prob_mask > quantile) for prob_mask in prob_masks]

        mask_size_err = infer_mean(eff_samples)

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
