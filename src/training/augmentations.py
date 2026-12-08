"""Training-time image augmentations used by model ablations."""

import torch
import torch.nn.functional as F


def random_gaussian_blur(
    images: torch.Tensor,
    probability: float = 0.15,
    kernel_size: int = 5,
    sigma_range: tuple[float, float] = (0.5, 1.5),
) -> torch.Tensor:
    """Apply per-image Gaussian blur to a BCHW float tensor."""
    if images.ndim != 4 or images.shape[1] == 0:
        raise ValueError("images must have shape (batch, channels, height, width)")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer of at least 3")
    sigma_min, sigma_max = sigma_range
    if sigma_min <= 0.0 or sigma_max < sigma_min:
        raise ValueError("sigma_range must satisfy 0 < minimum <= maximum")

    if probability == 0.0 or images.shape[0] == 0:
        return images

    selected = torch.rand(images.shape[0], device=images.device) < probability
    if not torch.any(selected):
        return images

    selected_images = images[selected]
    batch_size, channels, height, width = selected_images.shape
    radius = kernel_size // 2
    if height <= radius or width <= radius:
        raise ValueError("image height and width must exceed the blur padding radius")

    sigmas = torch.empty(batch_size, device=images.device, dtype=torch.float32)
    sigmas.uniform_(sigma_min, sigma_max)
    coordinates = torch.arange(-radius, radius + 1, device=images.device, dtype=torch.float32)
    kernel_1d = torch.exp(-(coordinates[None, :] ** 2) / (2 * sigmas[:, None] ** 2))
    kernel_1d /= kernel_1d.sum(dim=1, keepdim=True)
    kernel_2d = kernel_1d[:, :, None] * kernel_1d[:, None, :]
    weights = kernel_2d[:, None, None].expand(batch_size, channels, 1, -1, -1)
    weights = weights.reshape(batch_size * channels, 1, kernel_size, kernel_size)

    padded = F.pad(selected_images.reshape(1, batch_size * channels, height, width),
                   (radius, radius, radius, radius), mode="reflect")
    blurred = F.conv2d(padded, weights, groups=batch_size * channels)
    blurred = blurred.reshape(batch_size, channels, height, width)

    result = images.clone()
    result[selected] = blurred.to(dtype=images.dtype)
    return result


class BlurAugmentationTrainerMixin:
    """Apply blur after the standard Ultralytics batch preprocessing."""

    blur_probability = 0.15

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        batch["img"] = random_gaussian_blur(batch["img"], probability=self.blur_probability)
        return batch
