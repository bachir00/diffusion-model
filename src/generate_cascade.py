"""
Pipeline Cascade complet pour génération haute résolution
64x64 → 256x256 → 512x512 (optionnel)

Usage:
    python generate_cascade.py --prompt "a fluffy white cat" --output output.png
    python generate_cascade.py --prompt "a black cat" --resolution 512
"""

import os
import torch
import argparse
from PIL import Image
import torchvision.transforms.functional as TF
from transformers import CLIPTokenizer, CLIPTextModel
from tqdm import tqdm

# Base model (64x64)
from config import DiffusionConfig
from model import UNet
from diffusion import DDPM

# SR models
from sr_config import get_sr_config
from sr_model import SRUNet
from sr_diffusion import SRDDPM
from sr_dataset import denormalize


class CascadeGenerator:
    """
    Pipeline cascade pour génération haute résolution
    """
    
    def __init__(
        self,
        base_model_path,
        sr_64to256_path=None,
        sr_256to512_path=None,
        device='cuda'
    ):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"[DEVICE] {self.device}")
        
        # Load CLIP text encoder
        print("[CLIP] Loading text encoder...")
        clip_model = "openai/clip-vit-base-patch32"
        self.tokenizer = CLIPTokenizer.from_pretrained(clip_model)
        self.text_encoder = CLIPTextModel.from_pretrained(clip_model).to(self.device)
        self.text_encoder.eval()
        
        # Load base model (64x64)
        print(f"[BASE MODEL] Loading: {base_model_path}")
        self.base_model, self.base_ddpm = self._load_base_model(base_model_path)
        
        # Load SR 64→256
        self.sr_64to256 = None
        self.sr_ddpm_64to256 = None
        if sr_64to256_path and os.path.exists(sr_64to256_path):
            print(f"[SR 64→256] Loading: {sr_64to256_path}")
            self.sr_64to256, self.sr_ddpm_64to256 = self._load_sr_model(sr_64to256_path, "64to256")
        else:
            print("[SR 64→256] Not available - will stop at 64x64")
        
        # Load SR 256→512
        self.sr_256to512 = None
        self.sr_ddpm_256to512 = None
        if sr_256to512_path and os.path.exists(sr_256to512_path):
            print(f"[SR 256→512] Loading: {sr_256to512_path}")
            self.sr_256to512, self.sr_ddpm_256to512 = self._load_sr_model(sr_256to512_path, "256to512")
        else:
            print("[SR 256→512] Not available - will stop at 256x256")
        
        print("[READY] Cascade pipeline loaded!")
    
    def _load_base_model(self, checkpoint_path):
        """Load base diffusion model (64x64)"""
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        config = ckpt.get('config', DiffusionConfig())
        
        # Build UNet
        unet = UNet(
            in_channels=getattr(config, 'in_channels', 3),
            out_channels=getattr(config, 'out_channels', 3),
            model_channels=getattr(config, 'model_channels', 160),
            channel_mult=getattr(config, 'channel_mult', [1, 2, 3, 4]),
            num_res_blocks=getattr(config, 'num_res_blocks', 3),
            attention_resolutions=getattr(config, 'attention_resolutions', [8, 16, 32]),
            dropout=getattr(config, 'dropout', 0.1),
            image_size=getattr(config, 'image_size', 64),
            num_heads=getattr(config, 'num_heads', 8),
            use_scale_shift_norm=getattr(config, 'use_scale_shift_norm', True),
            context_dim=getattr(config, 'context_dim', 512),
            use_text_conditioning=getattr(config, 'use_text_conditioning', True),
        ).to(self.device)
        
        # Load weights
        if 'unet_state_dict' in ckpt:
            unet.load_state_dict(ckpt['unet_state_dict'])
        elif 'ema_shadow' in ckpt:
            # Load EMA weights
            for name, param in unet.named_parameters():
                if name in ckpt['ema_shadow']:
                    param.data.copy_(ckpt['ema_shadow'][name])
        
        unet.eval()
        
        # Build DDPM
        ddpm = DDPM(
            model=unet,
            timesteps=getattr(config, 'timesteps', 1000),
            beta_schedule=getattr(config, 'beta_schedule', 'cosine'),
            beta_start=getattr(config, 'beta_start', 0.0001),
            beta_end=getattr(config, 'beta_end', 0.02),
            device=self.device
        ).to(self.device)
        ddpm.eval()
        
        return unet, ddpm
    
    def _load_sr_model(self, checkpoint_path, stage):
        """Load SR model"""
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        config = ckpt.get('config', get_sr_config(stage))
        
        # Build SR UNet (no text conditioning - SR only upscales)
        sr_unet = SRUNet(
            in_channels=3,
            out_channels=3,
            low_res_channels=3,
            model_channels=config.model_channels,
            num_res_blocks=config.num_res_blocks,
            attention_resolutions=config.attention_resolutions,
            channel_mult=config.channel_mult,
            dropout=config.dropout,
            num_heads=config.num_heads,
            use_scale_shift_norm=config.use_scale_shift_norm,
            scale_factor=config.scale_factor,
        ).to(self.device)
        
        # Load weights
        if 'sr_unet_state_dict' in ckpt:
            sr_unet.load_state_dict(ckpt['sr_unet_state_dict'])
        elif 'ema_shadow' in ckpt:
            for name, param in sr_unet.named_parameters():
                if name in ckpt['ema_shadow']:
                    param.data.copy_(ckpt['ema_shadow'][name])
        
        sr_unet.eval()
        
        # Build SR DDPM
        sr_ddpm = SRDDPM(
            model=sr_unet,
            timesteps=config.timesteps,
            beta_schedule=config.beta_schedule,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            device=self.device
        ).to(self.device)
        sr_ddpm.eval()
        
        return sr_unet, sr_ddpm
    
    def encode_text(self, prompts):
        """Encode text prompts with CLIP"""
        if isinstance(prompts, str):
            prompts = [prompts]
        
        with torch.no_grad():
            text_inputs = self.tokenizer(
                prompts,
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt"
            )
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            text_embeddings = self.text_encoder(**text_inputs).last_hidden_state
        
        return text_embeddings
    
    @torch.no_grad()
    def generate(
        self,
        prompt,
        num_images=1,
        target_resolution=256,
        num_inference_steps=50,
        seed=None
    ):
        """
        Génère des images haute résolution
        
        Args:
            prompt: texte descriptif
            num_images: nombre d'images à générer
            target_resolution: 64, 256, ou 512
            num_inference_steps: nombre de steps (50-100 recommandé)
            seed: seed pour reproductibilité
        
        Returns:
            list of PIL Images
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        # Encode text
        prompts = [prompt] * num_images
        context = self.encode_text(prompts)
        
        # Stage 1: Generate 64x64
        print(f"\n[STAGE 1] Generating {num_images}x 64x64 base images...")
        images_64 = self.base_ddpm.sample(
            batch_size=num_images,
            channels=3,
            image_size=64,
            device=self.device,
            context=context
        )
        
        if target_resolution == 64:
            return self._tensors_to_pil(images_64)
        
        # Stage 2: Upscale 64→256
        if self.sr_64to256 is None or self.sr_ddpm_64to256 is None:
            print("[WARNING] SR 64→256 not available, returning 64x64")
            return self._tensors_to_pil(images_64)
        
        print(f"[STAGE 2] Upscaling to 256x256...")
        images_256 = self.sr_ddpm_64to256.sample(
            low_res_image=images_64,
            num_inference_steps=num_inference_steps,
            device=self.device
        )
        
        if target_resolution == 256:
            return self._tensors_to_pil(images_256)
        
        # Stage 3: Upscale 256→512
        if self.sr_256to512 is None or self.sr_ddpm_256to512 is None:
            print("[WARNING] SR 256→512 not available, returning 256x256")
            return self._tensors_to_pil(images_256)
        
        print(f"[STAGE 3] Upscaling to 512x512...")
        images_512 = self.sr_ddpm_256to512.sample(
            low_res_image=images_256,
            num_inference_steps=num_inference_steps,
            device=self.device
        )
        
        return self._tensors_to_pil(images_512)
    
    def _tensors_to_pil(self, tensors):
        """Convert tensors to PIL Images"""
        tensors = denormalize(tensors.cpu())
        images = []
        for tensor in tensors:
            img = TF.to_pil_image(tensor)
            images.append(img)
        return images


def main():
    parser = argparse.ArgumentParser(description='Generate images with Cascade SR')
    parser.add_argument('--prompt', type=str, required=True, help='Text prompt')
    parser.add_argument('--num_images', type=int, default=1, help='Number of images to generate')
    parser.add_argument('--resolution', type=int, default=256, choices=[64, 256, 512],
                        help='Target resolution')
    parser.add_argument('--steps', type=int, default=50, help='Number of inference steps')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--output_dir', type=str, default='generated_cascade', help='Output directory')
    
    # Model paths
    parser.add_argument('--base_model', type=str, default='checkpoints_text/best_model.pt',
                        help='Path to base model')
    parser.add_argument('--sr_64to256', type=str, default='checkpoints_sr_64to256/best_model.pt',
                        help='Path to SR 64→256 model')
    parser.add_argument('--sr_256to512', type=str, default='checkpoints_sr_256to512/best_model.pt',
                        help='Path to SR 256→512 model')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize cascade generator
    generator = CascadeGenerator(
        base_model_path=args.base_model,
        sr_64to256_path=args.sr_64to256,
        sr_256to512_path=args.sr_256to512,
        device='cuda'
    )
    
    # Generate images
    print(f"\n{'='*80}")
    print(f"GENERATING: {args.prompt}")
    print(f"{'='*80}")
    
    images = generator.generate(
        prompt=args.prompt,
        num_images=args.num_images,
        target_resolution=args.resolution,
        num_inference_steps=args.steps,
        seed=args.seed
    )
    
    # Save images
    print(f"\n[SAVING] Saving {len(images)} images to {args.output_dir}/")
    for i, img in enumerate(images):
        # Create safe filename from prompt
        safe_prompt = "".join(c if c.isalnum() or c in (' ', '_') else '_' for c in args.prompt)
        safe_prompt = safe_prompt[:50]  # Limit length
        
        filename = f"{i+1:02d}_{safe_prompt}_{args.resolution}x{args.resolution}.png"
        filepath = os.path.join(args.output_dir, filename)
        img.save(filepath)
        print(f"  → {filepath}")
    
    print(f"\n{'='*80}")
    print(f"✅ DONE! Generated {len(images)} images at {args.resolution}x{args.resolution}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
