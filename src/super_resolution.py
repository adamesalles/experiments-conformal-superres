# Authors: Eduardo Adame, Daniel Csillag, Guilherme Tegoni Goedert
# LDM-based super-resolution model wrapper using HuggingFace diffusers
# Modified for Late Branching / Split Sampling optimization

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
        # Use CPU if CUDA is not available, regardless of input
        if not torch.cuda.is_available() and device == "cuda":
            print("Warning: CUDA not available. Switching to CPU.")
            self.device = "cpu"
            
        self.num_outputs = num_outputs
        
        # Load the pipeline
        self.pipeline = LDMSuperResolutionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float32 if self.device == "cpu" else torch.float16,
        ).to(self.device)
        
        self.shrinkage_scale = round(1 / shrinkage_scale)

    def load_image(self, url: str) -> np.ndarray:
        response = requests.get(url)
        low_res_img = Image.open(BytesIO(response.content)).convert("RGB")
        return np.asarray(low_res_img)

    def generate_upscaled_image_branching(
        self, 
        low_res_img: Image.Image, 
        split_step: int = 20
    ) -> list[Image.Image]:
        """
        Custom diffusion loop implementing 'Late Branching'.
        
        Logic:
        1. Run the diffusion process with Batch_Size=1 from step T down to 'split_step'.
        2. At 'split_step', replicate (branch) the latents into 'num_outputs' copies.
        3. Continue diffusion with Batch_Size=num_outputs from 'split_step' down to 0.
        
        Args:
            low_res_img: The input low-resolution PIL image.
            split_step: Number of steps from the end to start branching (e.g., 20 means last 20 steps).
        """
        
        # 1. Configuration and Preprocessing
        # ----------------------------------
        # Number of steps usually defaults to 100 in LDM
        num_inference_steps = 100
        self.pipeline.scheduler.set_timesteps(num_inference_steps)
        timesteps = self.pipeline.scheduler.timesteps

        # Preprocess image: Convert to tensor, normalize to [-1, 1]
        # LDM expects the low-res image to be concatenated in latent space
        w, h = low_res_img.size
        low_res_img = low_res_img.convert("RGB")
        
        # Convert PIL to Tensor [1, 3, H, W] and normalize
        image_tensor = torch.tensor(np.array(low_res_img)).permute(2, 0, 1).float() / 127.5 - 1.0
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        # Handle dtype for GPU (float16) vs CPU (float32)
        dtype = self.pipeline.unet.dtype
        image_tensor = image_tensor.to(dtype=dtype)

        # Encode the low-resolution image using VQVAE (Conditioning)
        with torch.no_grad():
            # This creates the "guide" for the super resolution
            # The .latents property gives us the encoded representation
            cond_latents = self.pipeline.vqvae.encode(image_tensor).latents

        # Create random noise (Starting Latents)
        # Shape matches the condition latents
        latents = torch.randn(
            cond_latents.shape, 
            device=self.device, 
            dtype=dtype
        )

        # 2. TRUNK PHASE (Shared computation)
        # -----------------------------------
        # Identify steps for the single-path run
        # We run from the start until we hit the split point
        trunk_timesteps = [t for t in timesteps if t >= timesteps[len(timesteps) - split_step]]
        
        # Determine iterator based on environment (tqdm or simple)
        iterator = tqdm(trunk_timesteps, desc="Trunk (1/1)") if self.device == "cpu" else trunk_timesteps

        for t in iterator:
            # Concatenate noisy latents with the condition (low res) latents
            # This is specific to LDM-SuperResolution architecture
            latent_model_input = torch.cat([latents, cond_latents], dim=1)
            
            with torch.no_grad():
                # Predict the noise residual
                noise_pred = self.pipeline.unet(
                    latent_model_input, t
                ).sample
            
            # Step backward in time (denoise)
            latents = self.pipeline.scheduler.step(noise_pred, t, latents).prev_sample

        # 3. BRANCHING POINT
        # ------------------
        if self.device == "cpu":
            print(f"Splitting computation into {self.num_outputs} branches...")

        # Replicate the current state for each output branch
        latents = latents.repeat_interleave(self.num_outputs, dim=0)
        cond_latents = cond_latents.repeat_interleave(self.num_outputs, dim=0)

        # 4. BRANCH PHASE (Parallel computation)
        # --------------------------------------
        # Steps remaining until 0
        branch_timesteps = [t for t in timesteps if t < timesteps[len(timesteps) - split_step]]
        
        iterator = tqdm(branch_timesteps, desc=f"Branches ({self.num_outputs})") if self.device == "cpu" else branch_timesteps

        for t in iterator:
            latent_model_input = torch.cat([latents, cond_latents], dim=1)
            
            with torch.no_grad():
                noise_pred = self.pipeline.unet(
                    latent_model_input, t
                ).sample
            
            latents = self.pipeline.scheduler.step(noise_pred, t, latents).prev_sample

        # 5. DECODING
        # -----------
        with torch.no_grad():
            # Decode the latents back to pixel space
            images = self.pipeline.vqvae.decode(latents).sample

        # Post-process: [-1, 1] -> [0, 255] -> uint8 -> PIL
        images = (images / 2 + 0.5).clamp(0, 1)
        images = images.cpu().permute(0, 2, 3, 1).float().numpy()
        images = (images * 255).round().astype("uint8")
        
        return [Image.fromarray(image) for image in images]

    def predict(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Convert numpy array to PIL for the pipeline
        # Input image is expected to be uint8 [0, 255]
        pil_image = Image.fromarray(image.astype('uint8'))

        # CALL THE NEW BRANCHING METHOD
        # split_step=20: Means first 80 steps are shared, last 20 are branched.
        # Adjust 'split_step' based on trade-off: 
        # Higher = More variance/quality but slower. Lower = Faster.
        self.upscaled_images = self.generate_upscaled_image_branching(
            pil_image, 
            split_step=20 
        )

        # Stack images into a numpy array for variance calculation
        upscaled_output = np.stack([np.asarray(img) for img in self.upscaled_images])

        # Convert to LAB color space for variance calculation (as in original code)
        # Note: rgb2lab expects float [0, 1] or [0, 255] depending on implementation, 
        # usually handles 0-255 inputs if uint8.
        upscaled_output_lab = rgb2lab(upscaled_output)

        # Convert to Tensor for pooling operations [N, C, H, W]
        # rgb2lab returns float64, so we cast to float32
        upscaled_tensor = (
            torch.tensor(upscaled_output_lab, dtype=torch.float32).permute(0, 3, 1, 2).cpu()
        )

        # Calculate Point-wise Variance Mask
        point_var_mask = (
            torch.mean(torch.var(upscaled_tensor, dim=0), dim=0).numpy()
        )

        # Calculate Spatial Variance Mask (Patch-based)
        # E[X^2] - (E[X])^2 formula
        var_mask = (
            nnf.avg_pool2d(upscaled_tensor**2, kernel_size=5, padding=2, stride=1)
            - nnf.avg_pool2d(upscaled_tensor, kernel_size=5, padding=2, stride=1) ** 2
        )

        # Average variance across channels
        var_mask_array = var_mask.mean(axis=(0, 1)).numpy()

        # Return the first upscaled image (as prediction), and the masks
        return upscaled_output[0], point_var_mask, var_mask_array

    def save_images(self, save_path: pathlib.Path, filename: str = ""):
        directory = save_path / f"{filename}"
        directory.mkdir(exist_ok=True)

        for i, img in enumerate(self.upscaled_images):
            img.save(directory / f"upscaled_{i}.png")

    def create_mask_image(self, mask: np.ndarray) -> Image.Image:
        img_min, img_max = mask.min(), mask.max()
        # Avoid division by zero if mask is constant
        if img_max - img_min == 0:
             return Image.fromarray(np.zeros_like(mask).astype(np.uint8))
             
        return Image.fromarray(
            np.interp(mask, (img_min, img_max), (0, 255)).astype(np.uint8)
        )


# Custom Dataset Loader for Paired Low-Res and High-Res Images
class Dataset(torch.utils.data.Dataset):
    def __init__(self, dataset_path: str, shrinkage_scale: float, transform=None):
        self.dataset_path = pathlib.Path(dataset_path)
        self.shrinkage_scale = shrinkage_scale
        # Assuming PNG files
        self.high_res_images = sorted(list(self.dataset_path.glob("*.png"))) 
        self.transform = transform

    def __len__(self):
        return len(self.high_res_images)

    def __getitem__(self, idx):
        # Load high-res image
        high_res_path = self.high_res_images[idx]

        high_res_img = imread(high_res_path)
        # Rescale high-res to 0.5 (as in original code)
        high_res_img = rescale(high_res_img, 0.5, channel_axis=2)
        
        # Center crop to 1024 or appropriate size
        # Note: If images are smaller than 1024, this might error out or pad.
        # Adjusted logic: ensure valid crop or resize
        pil_img = Image.fromarray((high_res_img * 255).astype(np.uint8))
        transform_crop = transforms.CenterCrop(min(pil_img.size)) # Safe crop
        high_res_img = np.asarray(transform_crop(pil_img))
        
        # For strict 1024 requirement from original code:
        # high_res_img = np.asarray(transforms.CenterCrop(1024)(Image.fromarray(high_res_img.astype(np.uint8))))

        # ic(high_res_img.nbytes) # Optional debug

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
        ) 


def get_dataloader(dataset_path: str, shrinkage_scale: float, batch_size: int = 1):
    dataset = Dataset(dataset_path, shrinkage_scale)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader


def make_predictions(model, dataloader, output_path, imgs_path):
    for batch in dataloader:
        low_res_images, high_res_images, filename = batch

        for low_res_img, filename in tqdm(zip(low_res_images, filename), desc="Processing Batch"):
            # ic(filename)
            # ic(low_res_img.dtype)

            # Run prediction and get upscaled image and mask
            upscaled_image, point_var_mask, var_mask_array = model.predict(
                low_res_img.numpy()
            )

            # Save the output
            np.save(output_path / f"{filename}_pred.npy", upscaled_image)
            np.save(output_path / f"{filename}_point_varmask.npy", point_var_mask)
            np.save(output_path / f"{filename}_ker5_varmask.npy", var_mask_array)

            # Cleanup to save memory on CPU/GPU
            del upscaled_image, point_var_mask, var_mask_array
            if hasattr(model, 'upscaled_images'):
                del model.upscaled_images
                
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def load_predictions(output_path):
    # return a zip of the predictions and masks
    predictions = sorted(list(output_path.glob("*_pred.npy")))
    masks = sorted(list(output_path.glob("*_mask.npy")))
    return zip(predictions, masks)


if __name__ == "__main__":
    # Adjust path according to your structure
    root_path = pathlib.Path(__file__).parent.parent

    # Dataset directory name
    dataset_name = "LIU4K_v2_train/Street"

    # Load dataset
    dataset_path = root_path / "datasets" / dataset_name
    
    # Ensure dataset exists before running
    if not dataset_path.exists():
        print(f"Dataset not found at {dataset_path}. Please check the path.")
        # You might want to exit or use a dummy path for testing
    
    # Set up paths for saving images
    output_path = root_path / "output_square_rgb" / dataset_name
    output_path.mkdir(exist_ok=True, parents=True)

    imgs_path = root_path / "generated_images_square_rgb" / dataset_name
    imgs_path.mkdir(exist_ok=True, parents=True)

    # Initialize the model
    # Note: Reduced num_outputs to 5 for CPU efficiency
    model = SuperResolutionModel(
        "CompVis/ldm-super-resolution-4x-openimages", 
        num_outputs=5,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    dataloader = get_dataloader(dataset_path, shrinkage_scale=0.25)

    make_predictions(model, dataloader, output_path, imgs_path)
