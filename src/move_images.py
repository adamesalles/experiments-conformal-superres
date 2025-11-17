# Authors: Eduardo Adame, Daniel Csillag, Guilherme Tegoni Goedert
# Utility to organize and process SinSR generated images with variance masks

import torch
import torch.nn.functional as nnf
import numpy as np
from pathlib import Path
from imageio.v3 import imread
from skimage.transform import rescale
from skimage.color import rgb2lab
from tqdm import tqdm
from icecream import ic

base_path = Path(__file__).parent.parent
sinsr_path = base_path.parent / "SinSR"

dataset_base = "LIU4K_v2_train"
subdatasets = ["Animal", "Building", "Mountain", "Street"]

runs = 9


def save_images(images, save_path: Path, filename: str = ""):
    directory = save_path / f"{filename}"
    directory.mkdir(exist_ok=True)

    for i, img in enumerate(images):
        np.save(directory / f"upscaled_{i}.npy", img)


@torch.compile
def calculate_mask(img, kernel_size, iters):
    var_mask = img
    for _ in range(iters):
        var_mask = (
            nnf.avg_pool2d(
                var_mask**2, kernel_size=kernel_size, padding=kernel_size // 2, stride=1
            )
            - nnf.avg_pool2d(
                var_mask, kernel_size=kernel_size, padding=kernel_size // 2, stride=1
            )
            ** 2
        )
    return var_mask.mean(axis=(0, 1)).cpu().numpy()


if __name__ == "__main__":
    # Load generated images from SinSR
    for subdataset in subdatasets:
        dataset_fullname = dataset_base + "/" + subdataset

        result_folder_in = sinsr_path / "output" / dataset_fullname
        first_result_folder_in = result_folder_in / "output_0"

        mask_folder_out = base_path / "output_sinsr" / dataset_fullname
        mask_folder_out.mkdir(parents=True, exist_ok=True)

        # result_folder_in / run / id.png
        for image in tqdm(first_result_folder_in.glob("*.png")):
            image_id = image.stem

            generated_images = np.stack(
                [
                    imread(str(result_folder_in / f"output_{run}" / f"{image_id}.png"))
                    for run in range(runs)
                ]
            )
            np.save(mask_folder_out / f"{image_id}_pred.npy", generated_images[0])
            generated_images = rgb2lab(generated_images)
            upscaled_tensor = (
                torch.tensor(generated_images, dtype=torch.float16)
                .permute(0, 3, 1, 2)
                .cpu()
            )  # [N, C, H, W]

            iters = 1
            for kernel_size in [13, 19, 25]:
                var_mask = upscaled_tensor
                var_mask_array = calculate_mask(var_mask, kernel_size, iters)
                np.save(
                    mask_folder_out / f"{image_id}_ker{kernel_size}_varmask.npy",
                    var_mask_array,
                )
