import torch
import torchvision.transforms as transforms
from PIL import Image
from typing import Tuple, Optional, Union
import numpy as np


class ImagePreprocessor:
    def __init__(
        self,
        image_size: int = 224,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        interpolation: int = Image.BILINEAR
    ):
        self.image_size = image_size
        self.mean = mean
        self.std = std
        self.interpolation = interpolation
        
        self._build_transforms()
    
    def _build_transforms(self):
        self.basic_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size), interpolation=self.interpolation),
            transforms.ToTensor(),
        ])
        
        self.normalize_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size), interpolation=self.interpolation),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])
    
    def resize(self, image: Image.Image, size: Optional[int] = None) -> Image.Image:
        target_size = size if size else self.image_size
        return image.resize((target_size, target_size), self.interpolation)
    
    def normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        normalized = transforms.Normalize(mean=self.mean, std=self.std)(tensor)
        return normalized.squeeze(0) if normalized.shape[0] == 1 else normalized
    
    def denormalize(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        
        mean = torch.tensor(self.mean).view(1, 3, 1, 1)
        std = torch.tensor(self.std).view(1, 3, 1, 1)
        
        denormalized = tensor * std + mean
        return denormalized.clamp(0, 1).squeeze(0) if denormalized.shape[0] == 1 else denormalized.clamp(0, 1)
    
    def preprocess(self, image: Union[Image.Image, np.ndarray], normalize: bool = True) -> torch.Tensor:
        if isinstance(image, np.ndarray):
            if image.dtype == np.float32 or image.dtype == np.float64:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
            image = Image.fromarray(image)
        
        if normalize:
            return self.normalize_transform(image)
        else:
            return self.basic_transform(image)
    
    def preprocess_batch(self, images: list, normalize: bool = True) -> torch.Tensor:
        tensors = [self.preprocess(img, normalize=normalize) for img in images]
        return torch.stack(tensors, dim=0)
    
    def to_pil(self, tensor: torch.Tensor, denormalize: bool = True) -> Image.Image:
        if tensor.dim() == 4:
            tensor = tensor[0]
        
        if denormalize:
            tensor = self.denormalize(tensor)
        
        tensor = tensor.clamp(0, 1)
        return transforms.ToPILImage()(tensor)
