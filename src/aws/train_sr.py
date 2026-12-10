"""
Training script pour Super-Resolution Model
Stage 1: 64x64 → 256x256

Usage:
    python train_sr.py --stage 64to256
    python train_sr.py --stage 256to512
"""

import os
import sys
import logging
import torch
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
import torch.backends.cudnn as cudnn
from tqdm import tqdm
import time
import argparse
from transformers import CLIPTokenizer, CLIPTextModel
import glob

from sr_config import get_sr_config
from sr_model import SRUNet
from sr_diffusion import SRDDPM
from sr_dataset import SRDataset, denormalize
from util import EMA, save_image_grid

# Setup logging
file_handler = logging.FileHandler('training_sr.log', encoding='utf-8')
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(file_handler)
logger.addHandler(console_handler)


def create_directories(config):
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.sample_dir, exist_ok=True)


def save_samples(sr_ddpm, sr_unet, ema, config, epoch, device):
    """Génère des échantillons SR pour visualisation"""
    logger.info(f"[SAMPLING] Génération d'échantillons SR epoch {epoch}...")
    sr_ddpm.eval()
    
    if ema is not None:
        ema.apply_shadow()
    
    # Préparer low-res images (synthétiques pour le test)
    batch_size = min(config.num_samples, 4)
    
    # Créer des low-res images aléatoires
    low_res_images = torch.randn(batch_size, 3, config.low_res_size, config.low_res_size, device=device)
    low_res_images = torch.tanh(low_res_images)  # Normaliser en [-1, 1]
    
    # Générer high-res (no text conditioning needed for SR)
    with torch.no_grad():
        with autocast(device_type='cpu', enabled=False):
            high_res_samples = sr_ddpm.sample(
                low_res_image=low_res_images,
                num_inference_steps=100,  # Moins de steps pour sampling rapide
                device=device
            )
    
    # Sauvegarder
    # On sauvegarde à la fois low-res (upsampled) et high-res côte à côte
    low_res_upsampled = torch.nn.functional.interpolate(
        low_res_images,
        size=(config.high_res_size, config.high_res_size),
        mode='bilinear',
        align_corners=False
    )
    
    # Combiner pour comparaison
    comparison = torch.cat([
        denormalize(low_res_upsampled.cpu()),
        denormalize(high_res_samples.cpu())
    ], dim=0)
    
    save_image_grid(
        comparison,
        os.path.join(config.sample_dir, f'samples_epoch_{epoch:04d}.png'),
        nrow=batch_size
    )
    
    logger.info(f"[SUCCESS] Échantillons SR sauvegardés")
    
    if ema is not None:
        ema.restore()
    
    sr_ddpm.train()


def setup_training_optimizations(config):
    """Configure CUDA optimizations"""
    if hasattr(config, 'cudnn_benchmark') and config.cudnn_benchmark:
        cudnn.benchmark = True
        logger.info("[OPTIMIZATION] cuDNN benchmark enabled")
    
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logger.info("[OPTIMIZATION] TF32 enabled")


def train_sr(stage="64to256", resume_from_checkpoint=None):
    """Train super-resolution model"""
    
    config = get_sr_config(stage)
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"[DEVICE] {device}")
    logger.info(f"[STAGE] Training SR: {stage}")
    
    setup_training_optimizations(config)
    create_directories(config)
    
    # Dataset
    logger.info(f"[DATASET] Loading...")
    dataset = SRDataset(
        data_dir=config.data_dir,
        low_res_size=config.low_res_size,
        high_res_size=config.high_res_size,
        augment=True,
        augment_low_res=True
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=False,                  # Toujours False sur CPU
        persistent_workers=False            # False pour économiser RAM
    )
    
    logger.info(f"[DATASET] Loaded {len(dataset)} images")
    logger.info(f"[DATASET] Low-res: {config.low_res_size}x{config.low_res_size}")
    logger.info(f"[DATASET] High-res: {config.high_res_size}x{config.high_res_size}")
    
    # SR models don't need text conditioning - only base model does
    logger.info("[INFO] SR model uses only image conditioning (no text)")
    
    # Build SR UNet
    logger.info(f"[MODEL] Building SR UNet...")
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
    ).to(device)
    
    num_params = sum(p.numel() for p in sr_unet.parameters() if p.requires_grad)
    logger.info(f"[MODEL] SR UNet parameters: {num_params:,} ({num_params/1e6:.1f}M)")
    
    # SR DDPM
    sr_ddpm = SRDDPM(
        model=sr_unet,
        timesteps=config.timesteps,
        beta_schedule=config.beta_schedule,
        beta_start=config.beta_start,
        beta_end=config.beta_end,
        device=device
    ).to(device)
    
    # Optimizer
    optimizer = torch.optim.AdamW(sr_unet.parameters(), lr=config.learning_rate, weight_decay=0.01)
    
    # Mixed precision
    use_fp16 = getattr(config, 'use_fp16', False)
    scaler = GradScaler(device='cpu', enabled=use_fp16)
    if use_fp16:
        logger.info("[OPTIMIZATION] FP16 enabled")
    
    # Gradient accumulation
    gradient_accumulation_steps = getattr(config, 'gradient_accumulation_steps', 1)
    logger.info(f"[TRAINING] Batch size: {config.batch_size}, Accumulation: {gradient_accumulation_steps}")
    
    gradient_clip = getattr(config, 'gradient_clip', 1.0)
    
    # EMA
    ema = EMA(sr_unet, decay=config.ema_decay)
    logger.info(f"[EMA] Decay: {config.ema_decay}")
    
    # Resume
    start_epoch = 0
    global_step = 0
    best_loss = float('inf')
    
    if resume_from_checkpoint:
        logger.info(f"[RESUME] Loading checkpoint: {resume_from_checkpoint}")
        ckpt = torch.load(resume_from_checkpoint, map_location=device, weights_only=False)
        sr_unet.load_state_dict(ckpt['sr_unet_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt.get('epoch', 0)
        global_step = ckpt.get('global_step', 0)
        if 'ema_shadow' in ckpt:
            ema.shadow = ckpt['ema_shadow']
        if 'scaler_state_dict' in ckpt and use_fp16:
            scaler.load_state_dict(ckpt['scaler_state_dict'])
        logger.info(f"[RESUME] Loaded from epoch {start_epoch}")
    
    # VRAM monitoring
    empty_cache_every = getattr(config, 'empty_cache_every_n_steps', 25)
    
    logger.info("="*80)
    logger.info(f"[START] SR Training: {stage}")
    logger.info("="*80)
    
    # Training loop
    for epoch in range(start_epoch, config.num_epochs):
        sr_unet.train()
        epoch_loss = 0.0
        epoch_start_time = time.time()
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.num_epochs}")
        
        for batch_idx, (high_res, low_res) in enumerate(pbar):
            high_res = high_res.to(device, non_blocking=True)
            low_res = low_res.to(device, non_blocking=True)
            
            # Forward pass (no text conditioning needed for SR)
            with autocast(device_type='cpu', enabled=use_fp16):
                loss = sr_ddpm(high_res, low_res)
                loss = loss / gradient_accumulation_steps
            
            # Backward
            scaler.scale(loss).backward()
            
            # Gradient accumulation
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(sr_unet.parameters(), gradient_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
                # EMA update
                ema.update()
                
                global_step += 1
            
            # VRAM cleanup
            if batch_idx % empty_cache_every == 0 and batch_idx > 0:
                torch.cuda.empty_cache()
            
            # Logging
            batch_loss = loss.item() * gradient_accumulation_steps
            epoch_loss += batch_loss
            
            if device.type == 'cuda':
                vram_used = torch.cuda.memory_allocated() / 1024**3
                vram_reserved = torch.cuda.memory_reserved() / 1024**3
                pbar.set_postfix({
                    'loss': f'{batch_loss:.4f}',
                    'VRAM': f'{vram_used:.1f}/{vram_reserved:.1f}GB'
                })
            else:
                pbar.set_postfix({'loss': f'{batch_loss:.4f}'})
        
        avg_epoch_loss = epoch_loss / len(dataloader)
        epoch_time = time.time() - epoch_start_time
        
        logger.info(f"[EPOCH {epoch+1}/{config.num_epochs}] Loss: {avg_epoch_loss:.4f} | Time: {epoch_time:.1f}s")
        
        if device.type == 'cuda':
            max_vram = torch.cuda.max_memory_allocated() / 1024**3
            total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            logger.info(f"[VRAM] Peak: {max_vram:.2f} GB / {total_vram:.2f} GB")
            torch.cuda.reset_peak_memory_stats()
        
        # Save best model
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            best_path = os.path.join(config.checkpoint_dir, 'best_model.pt')
            torch.save({
                'epoch': epoch + 1,
                'sr_unet_state_dict': sr_unet.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'ema_shadow': ema.shadow,
                'loss': best_loss,
                'global_step': global_step,
                'config': config,
                'stage': stage
            }, best_path)
            logger.info(f"[BEST MODEL] Saved with loss: {best_loss:.4f}")
        
        
        # Checkpoint
        if (epoch + 1) % config.save_checkpoint_every == 0:
            ckpt_path = os.path.join(config.checkpoint_dir, f'checkpoint_epoch_{epoch+1:04d}.pt')
            torch.save({
                'epoch': epoch + 1,
                'sr_unet_state_dict': sr_unet.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'ema_shadow': ema.shadow,
                'loss': avg_epoch_loss,
                'global_step': global_step,
                'scaler_state_dict': scaler.state_dict(),
                'config': config,
                'stage': stage
            }, ckpt_path)
            logger.info(f"[CHECKPOINT] Saved: {ckpt_path}")
    
        # Sampling
        if (epoch + 1) % config.sample_every_n_epochs == 0:
            save_samples(sr_ddpm, sr_unet, ema, config, epoch+1, device)
            
    # Final save
    final_path = os.path.join(config.checkpoint_dir, 'final_model.pt')
    torch.save({
        'sr_unet_state_dict': sr_unet.state_dict(),
        'ema_shadow': ema.shadow,
        'config': config,
        'final_loss': avg_epoch_loss,
        'stage': stage
    }, final_path)
    logger.info(f"[COMPLETE] Final model saved: {final_path}")
    logger.info(f"[COMPLETE] Best loss: {best_loss:.4f}")
    
    # Final samples
    save_samples(sr_ddpm, sr_unet, ema, config, 'final', device)
    
    logger.info("="*80)
    logger.info("[FINISHED] SR Training complete!")
    logger.info("="*80)




def find_latest_checkpoint(checkpoint_dir="checkpoints_sr_64to256"):
    """Trouve le dernier checkpoint disponible"""
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "checkpoint_epoch_*.pt"))
    
    if not checkpoints:
        print("❌ Aucun checkpoint trouvé!")
        return None
    
    # Trier par numéro d'epoch
    checkpoints.sort()
    latest = checkpoints[-1]
    
    print(f"📌 Dernier checkpoint trouvé: {latest}")
    return latest


if __name__ == '__main__':
    # Trouver le dernier checkpoint
    latest_checkpoint = find_latest_checkpoint()
    parser = argparse.ArgumentParser(description='Train Super-Resolution Model')
    parser.add_argument('--stage', type=str, default='64to256', choices=['64to256', '256to512'],
                        help='SR stage: 64to256 or 256to512')
    
    if latest_checkpoint:
        print(f"\n🔄 Reprise de l'entraînement depuis: {latest_checkpoint}\n")
        parser.add_argument('--resume', type=str, 
                            default=latest_checkpoint,
                            help='Path to checkpoint to resume from')
        
        args = parser.parse_args()
        
        train_sr(stage=args.stage, resume_from_checkpoint=args.resume)
    else:
        print("\n🆕 Aucun checkpoint trouvé, démarrage d'un nouvel entraînement...\n")
        train_sr()
