# Authors: Eduardo Adame, Daniel Csillag, Guilherme Tegoni Goedert
# Generate Figure 1 for the paper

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
plt.rcParams.update(figsizes.neurips2023())
plt.rcParams.update(fonts.neurips2023())
plt.rcParams.update({"font.size": 24})
plt.rcParams["font.family"] = "Times New Roman"


def my_left_corner_crop(x):
    return x[:2048, :2048]


root_path = pathlib.Path(__file__).parent.parent.parent
sinsr_path = root_path.parent / "SinSR"


dataset_basename = "LIU4K_v2_valid"
subdatasets = ["Animal", "Building", "Mountain", "Street"]

downscaled_path = sinsr_path / "datasets" / (dataset_basename + "_downscaled")
output_path = root_path / "output_sinsr" / dataset_basename
dataset_path = sinsr_path / "datasets" / dataset_basename
diffs_path = sinsr_path / "masks" / dataset_basename
fig_output_path = root_path / "figs-neurips"
fig_output_path.mkdir(exist_ok=True)

valid_fnames = [
    fname.parent.name + "/" + fname.stem
    for fname in dataset_path.resolve().glob("**/*.png")
    if fname.is_file() and fname.parent.name != "Capture"
]
valid_fnames.sort()

chosen_ids = [185, 83, 132]

IS = [valid_fnames[i] for i in chosen_ids]
LEVEL_1 = "0.18749999999999997"
with open(root_path / "conformal/sinsr-thresholds-s64-d128-bs.json") as file:
    THRESHOLD_1 = json.load(file)[LEVEL_1]

LEVEL_2 = "0.1"
with open(root_path / "conformal/sinsr-thresholds-s64-dp64-bs.json") as file:
    THRESHOLD_2 = json.load(file)[LEVEL_2]

n_rows = len(IS)
n_cols = 6

fig, axs = plt.subplots(
    n_rows,
    n_cols,
    figsize=(24, 4.25 * n_rows),
    gridspec_kw={
        "wspace": 0.125,  # horizontal spacing between plots
        "hspace": 0.125,  # vertical spacing between plots
    },
    constrained_layout=True,
)

for row, I in enumerate(IS):

    real_image = my_left_corner_crop(imread(dataset_path / f"{I}.png")) / 255

    low_res = rescale(real_image, 0.25, channel_axis=2)
    pred = lab2rgb(np.load(output_path / f"{I}_pred.npy"))
    mask = np.load(output_path / f"{I}_s64_varmask.npy")

    ALPHA = 0.3

    # Calculate prediction with conformal mask and pixel difference
    red_mask = np.stack(
        (np.ones((2048, 2048)), np.zeros((2048, 2048)), np.zeros((2048, 2048))),
        axis=2,
    )
    selection_nsem = np.stack((mask, mask, mask), axis=2) >= THRESHOLD_2
    pred_with_mask_nsem = np.where(
        selection_nsem, (1 - ALPHA) * red_mask + ALPHA * pred, pred
    )

    selection_sem = np.stack((mask, mask, mask), axis=2) >= THRESHOLD_1
    pred_with_mask_sem = np.where(
        selection_sem, (1 - ALPHA) * red_mask + ALPHA * pred, pred
    )

    pixel_diff = np.abs(pred - real_image)

    axs[row, 0].imshow(mask)
    axs[row, 1].imshow(low_res)
    axs[row, 2].imshow(real_image)
    axs[row, 3].imshow(pred_with_mask_nsem)
    axs[row, 4].imshow(pred_with_mask_sem)
    # Enhance pixel difference visualization
    pixel_diff_gray = (
        np.mean(pixel_diff, axis=2) if len(pixel_diff.shape) == 3 else pixel_diff
    )
    p95_diff = np.percentile(pixel_diff_gray, 95)
    axs[row, 5].imshow(pixel_diff_gray, cmap="afmhot", vmin=0, vmax=p95_diff)


for ax in np.ravel(axs):
    ax.set_xticks([])
    ax.set_yticks([])

axs[0, 0].set_title(r"$\sigma$ with 64-pixel-wide" + "\nGaussian blur", y=1.05)
axs[0, 1].set_title("Low resolution", y=1.05)
axs[0, 2].set_title("Ground truth", y=1.05)
axs[0, 3].set_title("Prediction with\nconformal mask\n(non-semantic $D_p$)", y=1.05)
axs[0, 4].set_title("Prediction with\nconformal mask\n(semantic $D_p$)", y=1.05)
axs[0, 5].set_title(r"Pixel difference" + "\n" + r"($|$pred $-$ gt$|$)", y=1.05)

fig.savefig(fig_output_path / "fig1.png", bbox_inches="tight", dpi=150)
