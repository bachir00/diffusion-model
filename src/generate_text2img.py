"""
Script de génération text-to-image avec conditionnement texte
Permet de générer des images à partir de prompts textuels
"""

import torch
import os
from transformers import CLIPTokenizer, CLIPTextModel
from PIL import Image
import numpy as np

from config import DiffusionConfig
from model import UNet
from diffusion import DDPM
from dataset import denormalize


def generate_from_text(
    checkpoint_path,
    prompts,
    output_dir="generated_text2img",
    num_samples_per_prompt=4,
    device=None
):
    """
    Génère des images à partir de prompts textuels
    
    Args:
        checkpoint_path: chemin vers le checkpoint du modèle
        prompts: liste de prompts textuels
        output_dir: dossier de sortie pour les images
        num_samples_per_prompt: nombre d'images à générer par prompt
        device: device (cuda/cpu)
    """
    
    # Setup
    config = DiffusionConfig()
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"[DEVICE] {device}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Load CLIP text encoder
    print(f"[LOADING] CLIP text encoder: {config.clip_model_name}")
    tokenizer = CLIPTokenizer.from_pretrained(config.clip_model_name)
    text_encoder = CLIPTextModel.from_pretrained(config.clip_model_name).to(device)
    text_encoder.eval()
    
    # Load model
    print(f"[LOADING] Model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Build UNet
    unet_kwargs = {
        'in_channels': config.in_channels,
        'out_channels': config.out_channels,
        'model_channels': config.model_channels,
        'num_res_blocks': config.num_res_blocks,
        'attention_resolutions': config.attention_resolutions,
        'channel_mult': config.channel_mult,
        'dropout': config.dropout,
        'image_size': config.image_size,
        'num_heads': config.num_heads,
        'use_scale_shift_norm': config.use_scale_shift_norm,
        'context_dim': config.context_dim,
        'use_text_conditioning': True
    }
    
    unet = UNet(**unet_kwargs).to(device)
    
    # Load weights (handle EMA shadow if available)
    if 'ema_shadow' in checkpoint:
        print("[LOADING] Using EMA weights")
        # Apply EMA weights
        state_dict = checkpoint['unet_state_dict']
        ema_shadow = checkpoint['ema_shadow']
        for name, param in unet.named_parameters():
            if name in ema_shadow:
                param.data.copy_(ema_shadow[name])
    else:
        unet.load_state_dict(checkpoint['unet_state_dict'])
    
    unet.eval()
    
    # Create DDPM sampler
    ddpm = DDPM(
        model=unet,
        timesteps=config.timesteps,
        beta_schedule=config.beta_schedule,
        beta_start=config.beta_start,
        beta_end=config.beta_end,
        device=device
    ).to(device)
    ddpm.eval()
    
    print(f"\n{'='*80}")
    print("GÉNÉRATION D'IMAGES TEXT-TO-IMAGE")
    print(f"{'='*80}\n")
    
    # Generate images for each prompt
    for prompt_idx, prompt in enumerate(prompts):
        print(f"\n[PROMPT {prompt_idx+1}/{len(prompts)}] \"{prompt}\"")
        print(f"  Generating {num_samples_per_prompt} samples...")
        
        with torch.no_grad():
            # Encode text
            text_inputs = tokenizer(
                [prompt] * num_samples_per_prompt,
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt"
            )
            text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
            text_embeddings = text_encoder(**text_inputs).last_hidden_state
            
            # Generate images
            samples = ddpm.sample(
                batch_size=num_samples_per_prompt,
                channels=config.in_channels,
                image_size=config.image_size,
                device=device,
                context=text_embeddings
            )
        
        # Save images
        samples = denormalize(samples.cpu())
        
        for i in range(num_samples_per_prompt):
            img_array = samples[i].permute(1, 2, 0).numpy()
            img_array = (img_array * 255).astype(np.uint8)
            img = Image.fromarray(img_array)
            
            # Create safe filename from prompt
            safe_prompt = "".join(c if c.isalnum() or c in (' ', '_') else '_' for c in prompt)
            safe_prompt = safe_prompt.replace(' ', '_')[:50]  # Limit length
            
            filename = f"{prompt_idx+1:02d}_{safe_prompt}_{i+1}.png"
            filepath = os.path.join(output_dir, filename)
            img.save(filepath)
            print(f"  ✓ Saved: {filename}")
    
    print(f"\n{'='*80}")
    print(f"[DONE] Toutes les images ont été générées dans: {output_dir}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    # Configuration
    checkpoint_path = 'checkpoints_text/best_model.pt'  # Ou 'final_unet.pt'
    
    # Vos prompts personnalisés
    ######################################## PROMPTS LONGUES ##########################
    # Necessite des transformations supplémentaires(rendre plus petits) dans le tokenizer et text_encoder
    ####################################################################################
    prompts = [
        "a cat that is sitting in the grass",
        "an elegant grey cat"
    ]

    
    # Générer les images
    generate_from_text(
        checkpoint_path=checkpoint_path,
        prompts=prompts,
        output_dir="generated_text2img",
        num_samples_per_prompt=2,
        device=None  # Auto-détection cuda/cpu
    )
