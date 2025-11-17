# Authors: Eduardo Adame, Daniel Csillag, Guilherme Tegoni Goedert
# LDM-based super-resolution model wrapper using HuggingFace diffusers

import gc
import pathlib
import requests
import torch
import torch.nn.functional as nnf
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from PIL import Image
from io import BytesIO
from diffusers import LDMSuperResolutionPipeline
from tqdm import tqdm
import numpy as np
from icecream import ic
from imageio.v3 import imread
from skimage.transform import rescale
from skimage.color import rgb2lab


class SuperResolutionModel:
    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        num_outputs: int = 10,
        shrinkage_scale: float = 0.25,
    ):
        self.device = device
        self.num_outputs = num_outputs
        self.pipeline = LDMSuperResolutionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
        ).to(device)
        self.shrinkage_scale = round(1 / shrinkage_scale)

    def load_image(self, url: str) -> np.ndarray:
        response = requests.get(url)
        low_res_img = Image.open(BytesIO(response.content)).convert("RGB")
        return np.asarray(low_res_img)

    def generate_upscaled_image(self, low_res_img: Image.Image) -> Image.Image:
        return self.pipeline(
            low_res_img, num_inference_steps=100, batch_size=self.num_outputs, eta=1
        ).images

    def predict(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

        low_res_img = torch.from_numpy(2 * (image / 255) - 1)

        batch = torch.stack(
            [low_res_img for _ in range(self.num_outputs // 3)]
        ).permute(0, 3, 1, 2)

        self.upscaled_images = []
        for _ in range(3):
            self.upscaled_images.extend(self.generate_upscaled_image(batch))

        upscaled_output = np.stack([np.asarray(img) for img in self.upscaled_images])

        upscaled_output = rgb2lab(upscaled_output)

        upscaled_tensor = (
            torch.tensor(upscaled_output, dtype=torch.float16).permute(0, 3, 1, 2).cpu()
        )  # [N, C, H, W]

        point_var_mask = (
            torch.mean(torch.var(upscaled_tensor, dim=0), dim=0).cpu().numpy()
        )

        # Calculate variance of the images in patches
        var_mask = (
            nnf.avg_pool2d(upscaled_tensor**2, kernel_size=5, padding=2, stride=1)
            - nnf.avg_pool2d(upscaled_tensor, kernel_size=5, padding=2, stride=1) ** 2
        )

        # Calculate mean variance across all images and channels
        var_mask_array = var_mask.mean(axis=(0, 1)).cpu().numpy()

        return upscaled_output[0], point_var_mask, var_mask_array

    def save_images(self, save_path: pathlib.Path, filename: str = ""):
        directory = save_path / f"{filename}"
        directory.mkdir(exist_ok=True)

        for i, img in enumerate(self.upscaled_images):
            img.save(directory / f"upscaled_{i}.png")

    def create_mask_image(self, mask: np.ndarray) -> Image.Image:
        img_min, img_max = mask.min(), mask.max()
        return Image.fromarray(
            np.interp(mask, (img_min, img_max), (0, 255)).astype(np.uint8)
        )


# Custom Dataset Loader for Paired Low-Res and High-Res Images
class Dataset(torch.utils.data.Dataset):
    def __init__(self, dataset_path: str, shrinkage_scale: float, transform=None):
        self.dataset_path = pathlib.Path(dataset_path)
        self.shrinkage_scale = shrinkage_scale
        self.high_res_images = sorted(
            list(self.dataset_path.glob("*.png"))
        )  # Assuming PNG files
        self.transform = transform

    def __len__(self):
        return len(self.high_res_images)

    def __getitem__(self, idx):
        # Load high-res image
        high_res_path = self.high_res_images[idx]

        high_res_img = imread(high_res_path)
        high_res_img = rescale(high_res_img, 0.5, channel_axis=2)
        high_res_img = np.asarray(
            transforms.CenterCrop(1024)(Image.fromarray(high_res_img.astype(np.uint8)))
        )

        ic(high_res_img.nbytes)

        # Create low-res image by applying the shrinkage scale
        low_res_img = np.clip(
            np.around(
                rescale(high_res_img / 255, self.shrinkage_scale, channel_axis=2) * 255
            ),
            0,
            255,
        ).astype(np.uint8)

        # Optionally apply transforms (e.g., ToTensor)
        if self.transform:
            low_res_img = self.transform(low_res_img)
            high_res_img = self.transform(high_res_img)

        return (
            low_res_img,
            high_res_img,
            high_res_path.stem,
        )  # Return the filename without extension


def get_dataloader(dataset_path: str, shrinkage_scale: float, batch_size: int = 1):
    dataset = Dataset(dataset_path, shrinkage_scale)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader


def make_predictions(model, dataloader, output_path, imgs_path):
    for batch in dataloader:
        low_res_images, high_res_images, filename = batch

        for low_res_img, filename in tqdm(zip(low_res_images, filename)):
            ic(filename)
            ic(low_res_img.dtype)

            # Run prediction and get upscaled image and mask
            upscaled_image, point_var_mask, var_mask_array = model.predict(
                low_res_img.numpy()
            )

            # Save the output
            np.save(output_path / f"{filename}_pred.npy", upscaled_image)
            np.save(output_path / f"{filename}_point_varmask.npy", point_var_mask)
            np.save(output_path / f"{filename}_ker5_varmask.npy", var_mask_array)

            del upscaled_image, point_var_mask, var_mask_array, model.upscaled_output
            gc.collect()
            torch.cuda.empty_cache()


def load_predictions(output_path):
    # return a zip of the predictions and masks
    predictions = sorted(list(output_path.glob("*_pred.npy")))
    masks = sorted(list(output_path.glob("*_mask.npy")))
    return zip(predictions, masks)


if __name__ == "__main__":
    root_path = pathlib.Path(__file__).parent.parent

    dataset_name = "LIU4K_v2_train/Street"

    # Load dataset
    dataset_path = root_path / "datasets" / dataset_name

    # Set up paths for saving images
    output_path = root_path / "output_square_rgb" / dataset_name
    output_path.mkdir(exist_ok=True)

    imgs_path = root_path / "generated_images_square_rgb" / dataset_name
    imgs_path.mkdir(exist_ok=True)

    # Initialize the model
    model = SuperResolutionModel(
        "CompVis/ldm-super-resolution-4x-openimages", num_outputs=10
    )

    dataloader = get_dataloader(dataset_path, shrinkage_scale=0.25)

    make_predictions(model, dataloader, output_path, imgs_path)
