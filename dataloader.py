import torch
import albumentations as A
import numpy as np

from typing import Any
from torch.utils.data import Dataset

from pathlib import Path
from PIL import Image

class CarvanaTrainDataset(Dataset):
    def __init__(
        self, 
        image_dir: Path, 
        mask_dir: Path,
        transform: Any = None):
        
        self.image_files = sorted(Path(image_dir).glob("*.jpg"))
        self.mask_dir = Path(mask_dir)
        
        self.transform = transform
        
    def __len__(self):
        return len(self.image_files)

    
    def __getitem__(self, idx: int):
        image_path = self.image_files[idx]
        mask_file = self.mask_dir / f"{image_path.stem}_mask.gif"
        
        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.array(Image.open(mask_file), dtype=np.uint8)
        
        out = self.transform(image=image, mask=mask)
        mask = torch.as_tensor(out["mask"], dtype=torch.long)  # 0 / 255 from gif — oops
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask.squeeze(0)
        
        return out["image"], mask


class CarvanaTestDataset(Dataset):
    def __init__(
        self, 
        image_dir: Path, 
        transform: Any = None):
        
        self.image_files = sorted(Path(image_dir).glob("*.jpg"))
        self.transform = transform
        
    def __len__(self):
        return len(self.image_files)

    
    def __getitem__(self, idx: int):
        image_path = self.image_files[idx]
        image = np.array(Image.open(image_path).convert("RGB"))
        
        out = self.transform(image=image)
        return out["image"]