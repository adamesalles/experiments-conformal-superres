# Authors: Eduardo Adame, Daniel Csillag, Guilherme Tegoni Goedert
# Generate results tables for DIV2K dataset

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
from typing import Callable, List, Tuple
from scipy.stats import bootstrap  # type: ignore

parser = argparse.ArgumentParser()
parser.add_argument("--force", action="store_true")
args = parser.parse_args()
force = args.force
Image.MAX_IMAGE_PIXELS = None

root_path = Path(__file__).parent.parent.parent
sinsr_path = root_path.parent / "SinSR"


dataset_basename = "DIV2K_valid_HR"

downscaled_path = sinsr_path / "datasets" / (dataset_basename + "_downscaled")
sr_path = root_path / "output_sinsr" / dataset_basename
hr_path = sinsr_path / "datasets" / dataset_basename
diffs_path = sinsr_path / "masks" / dataset_basename
table_path = root_path / "table_data_div2k"
table_path.mkdir(exist_ok=True)

matplotlib.rc("text.latex", preamble=r"\usepackage{amsmath}")

COLORS = [
    "#377eb8",
    "#ff7f00",
    "#4daf4a",
    "#f781bf",
    "#a65628",
    "#984ea3",
    "#999999",
    "#e41a1c",
    "#dede00",
]


dfs = []
kernel_size = 32
mask_name = "s64_varmask"


alpha = 0.1
names = ["semantic", "non-semantic"]
configs = [
    {
        "name": name,
        "psnr": pd.read_csv(
            root_path / "psnr_div2k" / f"psnr_{name}_dim{kernel_size}.csv"
        )[1:],
    }
    for name in names
]


for config in configs:
    config["psnr"]["FidelityLevel"] = config["psnr"]["FidelityLevel"].round(3)

    baseline_psnr = config["psnr"]["BaselinePSNR"].iloc[0]
    baseline_psnr_interval = config["psnr"]["BaselinePSNRInterval"].iloc[0]
    baseline = {
        "FidelityLevel": "W/o our method",
        "Avg. PSNR": rf"{baseline_psnr:.2f} $\pm$ {baseline_psnr_interval:.2f}",
    }

    # format avg as PSNR +- interval
    config["psnr"]["Avg. PSNR"] = config["psnr"][
        ["FidelityLevel", "PSNR", "PSNRInterval"]
    ].apply(lambda x: rf"{x['PSNR']:.2f} $\pm$ {x['PSNRInterval']:.2f}", axis=1)

    config["psnr"] = config["psnr"][["FidelityLevel", "Avg. PSNR"]]

    # add baseline
    config["psnr"] = pd.concat(
        [pd.DataFrame([baseline]), config["psnr"]], ignore_index=True
    )

    config["joined"] = config["psnr"]

    print(config["joined"].columns)


table = pd.merge(
    configs[0]["joined"],
    configs[1]["joined"],
    on="FidelityLevel",
    suffixes=(f' ({configs[0]["name"]})', f' ({configs[1]["name"]})'),
)

filtered_table = table.copy()
filtered_table["FidelityLevel"] = filtered_table["FidelityLevel"].apply(
    lambda x: rf"$\alpha = {x:.3f}$" if isinstance(x, float) else x
)

print(filtered_table)
# save csv
filtered_table.to_csv(table_path / f"table_{kernel_size}.csv", index=False)

# save latex
latex_table = filtered_table.to_latex(
    index=False,
    escape=False,
    column_format="lcc",
    caption="PSNR comparison for semantic and non-semantic regions across different fidelity levels",
    label="tab:psnr_comparison",
)
with open(table_path / f"table_{kernel_size}.tex", "w") as f:
    f.write(latex_table)

print(f"\nLaTeX table saved to {table_path / f'table_{kernel_size}.tex'}")
