# Authors: Eduardo Adame, Daniel Csillag, Guilherme Tegoni Goedert
# Generate Figure 7 for the paper

import pathlib
import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import rescale
from imageio.v3 import imread
import json, os
from skimage.color import lab2rgb
from tueplots import figsizes, fonts

matplotlib.rc("text", usetex=True)
matplotlib.rc("text.latex", preamble=r"\usepackage{amsmath}")
plt.rcParams.update({"figure.dpi": 300})
plt.rcParams.update({"font.size": 25})
plt.rcParams["font.family"] = "Times"


def my_left_corner_crop(x):
    return x[:256, :256]


root_path = pathlib.Path(__file__).parent.parent.parent
sinsr_path = root_path.parent / "SinSR"


DATASET = "LIU4K_v2_valid"

dataset_path = sinsr_path / "datasets" / DATASET

colorizer_path = root_path.parent / "GCP-Colorization"

output_dir = colorizer_path / "results" / DATASET
fake_dir = output_dir / "fake"
gt_dir = output_dir / "gt"
gray_dir = output_dir / "gray"

masks_dir = root_path / "masks-colorization" / DATASET

fig_output_path = root_path / "figs-neurips"
fig_output_path.mkdir(exist_ok=True)

valid_fnames = [
    fname.stem
    for fname in dataset_path.resolve().glob("**/*.png")
    if fname.is_file() and fname.parent.name != "Capture"
]
valid_fnames.sort()

chosen_ids = [118, 185, 85, 88, 34, 172]
IS = [valid_fnames[i] for i in chosen_ids]

LEVEL_1 = "0.0875"
LEVEL_2 = "0.1"
LEVEL_3 = "0.125"
with open(root_path / "colorization/colorization-thresholds-s64-d64.json") as file:
    f = json.load(file)
    THRESHOLD_1 = f[LEVEL_1]
    THRESHOLD_2 = f[LEVEL_2]
    THRESHOLD_3 = f[LEVEL_3]

n_rows = len(IS)
n_cols = 6

fig, axs = plt.subplots(
    n_rows,
    n_cols,
    figsize=(4 * n_cols, 4.25 * n_rows),
    gridspec_kw={
        "wspace": 0.125,  # horizontal spacing between plots
        "hspace": 0.125,  # vertical spacing between plots
    },
    constrained_layout=True,
)

for row, I in enumerate(IS):

    real_image = imread(gt_dir / f"{I}_randdirectionnum0.png") / 255

    low_res = imread(gray_dir / f"{I}_randdirectionnum0.png") / 255
    pred = lab2rgb(np.load(masks_dir / f"{I}_pred.npy"))
    mask = np.load(masks_dir / f"{I}_s64_varmask.npy")

    ALPHA = 0.3

    axs[row, 0].imshow(mask)
    axs[row, 1].imshow(low_res)
    axs[row, 2].imshow(real_image)
    red_mask = np.stack(
        (np.ones((256, 256)), np.zeros((256, 256)), np.zeros((256, 256))),
        axis=2,
    )
    selection = np.stack((mask, mask, mask), axis=2) >= THRESHOLD_1
    axs[row, 3].imshow(np.where(selection, (1 - ALPHA) * red_mask + ALPHA * pred, pred))
    # selection = np.stack((mask, mask, mask), axis=2) >= THRESHOLD_1
    # axs[row, 4].imshow(
    #     np.where(selection, (1 - ALPHA) * red_mask + ALPHA * pred, pred)
    # )
    selection = np.stack((mask, mask, mask), axis=2) >= THRESHOLD_2
    axs[row, 4].imshow(np.where(selection, (1 - ALPHA) * red_mask + ALPHA * pred, pred))

    selection = np.stack((mask, mask, mask), axis=2) >= THRESHOLD_3
    axs[row, 5].imshow(np.where(selection, (1 - ALPHA) * red_mask + ALPHA * pred, pred))


for ax in np.ravel(axs):
    ax.set_xticks([])
    ax.set_yticks([])

axs[0, 0].set_title(r"$\sigma$ with 64-pixel-wide" + "\nGaussian blur", y=1.05)
axs[0, 1].set_title("Gray scale", y=1.05)
axs[0, 2].set_title("Ground truth", y=1.05)
axs[0, 3].set_title(f"Prediction with\nconformal mask\n" + r"($\alpha=0.0875$)", y=1.05)
axs[0, 4].set_title(f"Prediction with\nconformal mask\n" + r"($\alpha=0.1$)", y=1.05)
axs[0, 5].set_title(f"Prediction with\nconformal mask\n" + r"($\alpha=0.125$)", y=1.05)

fig.savefig(fig_output_path / "fig7.png", bbox_inches="tight", dpi=150)
