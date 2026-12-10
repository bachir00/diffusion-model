"""
Dataset pour Super-Resolution Training
Charge les images haute résolution et crée les versions basse résolution
"""

import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random


class SRDataset(Dataset):
    """
    Dataset pour super-resolution training
    Retourne:
    - high_res_image: image haute résolution (target)
    - low_res_image: image basse résolution (condition)
    
    Note: Pas de caption car SR se concentre uniquement sur l'upscaling
    """
    
    def __init__(
        self,
        data_dir,
        low_res_size=64,
        high_res_size=256,
        augment=True,
        augment_low_res=True,  # Augmentation sur low-res pour robustesse
    ):
        files = [
            os.path.join(data_dir, f) 
            for f in os.listdir(data_dir) 
            if f.lower().endswith(('png', 'jpg', 'jpeg'))
        ]
        self.files = sorted(files)
        self.low_res_size = low_res_size
        self.high_res_size = high_res_size
        self.augment = augment
        self.augment_low_res = augment_low_res
        
        # Transforms pour high-res
        self.transform_high = self._build_transform_high()
        
        # Transforms pour créer low-res depuis high-res
        self.transform_to_low = self._build_transform_to_low()
    
    def _build_transform_high(self):
        """Transform pour images haute résolution"""
        transforms = [
            T.Resize((self.high_res_size, self.high_res_size)),
            T.CenterCrop(self.high_res_size)
        ]
        
        if self.augment:
            # Augmentation légère pour éviter d'introduire des artefacts
            transforms = [T.RandomHorizontalFlip()] + transforms
        
        transforms += [
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ]
        
        return T.Compose(transforms)
    
    def _build_transform_to_low(self):
        """Transform pour créer low-res (avec dégradation réaliste)"""
        # Downsampling avec blur pour simuler une vraie basse résolution
        return T.Compose([
            T.Resize(
                self.low_res_size,
                interpolation=T.InterpolationMode.BILINEAR,
                antialias=True
            )
        ])
    
    def _apply_degradation(self, high_res_tensor):
        """
        Applique une dégradation réaliste pour créer low-res
        Optionnel: ajoute blur, noise, compression artifacts
        """
        # Convert to PIL for degradation
        high_res_pil = TF.to_pil_image((high_res_tensor + 1) / 2)  # Denormalize
        
        # Downsampling
        low_res_pil = high_res_pil.resize(
            (self.low_res_size, self.low_res_size),
            Image.BILINEAR
        )
        
        # Optionnel: ajouter du bruit Gaussian léger
        if self.augment_low_res and random.random() < 0.3:
            low_res_tensor = TF.to_tensor(low_res_pil)
            noise = torch.randn_like(low_res_tensor) * 0.02
            low_res_tensor = torch.clamp(low_res_tensor + noise, 0, 1)
            low_res_pil = TF.to_pil_image(low_res_tensor)
        
        # Convert back to tensor and normalize
        low_res_tensor = TF.to_tensor(low_res_pil)
        low_res_tensor = TF.normalize(low_res_tensor, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        
        return low_res_tensor
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        path = self.files[idx]
        
        # Load high-res image
        img = Image.open(path).convert('RGB')
        high_res = self.transform_high(img)
        
        # Create low-res version with degradation
        low_res = self._apply_degradation(high_res)
        
        # SR model ne nécessite PAS de caption (juste upscaling)
        return high_res, low_res


def denormalize(x):
    """Denormalize from [-1,1] to [0,1]"""
    return (x + 1) * 0.5


if __name__ == '__main__':
    # Test du dataset
    print("="*80)
    print("TEST SR DATASET")
    print("="*80)
    
    dataset = SRDataset(
        data_dir="../data/train/cats_cleaned/good",
        low_res_size=64,
        high_res_size=256,
        augment=True
    )
    
    print(f"\n[INFO] Dataset size: {len(dataset)}")
    
    # Test un sample
    high_res, low_res = dataset[0]
    
    print(f"\n[SAMPLE 0]")
    print(f"  High-res shape: {high_res.shape}")
    print(f"  Low-res shape: {low_res.shape}")
    
    # Vérifier les ranges
    print(f"\n[RANGES]")
    print(f"  High-res: [{high_res.min():.2f}, {high_res.max():.2f}]")
    print(f"  Low-res: [{low_res.min():.2f}, {low_res.max():.2f}]")
    
    print(f"\n✅ SR Dataset fonctionne correctement!")
