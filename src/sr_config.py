"""
Configuration pour Super-Resolution Training
Stage 1: 64x64 → 256x256
"""

class SRConfig_64to256:
    """Configuration pour SR Model: 64 → 256"""
    
    # DATA
    data_dir = "../data/train/cats_cleaned/good"
    
    # RESOLUTION
    low_res_size = 64       # Images d'entrée (depuis base model)
    high_res_size = 256     # Images cibles
    scale_factor = 4        # 64 → 256 = 4x
    
    # SR UNET
    model_channels = 128
    channel_mult = [1, 2, 3, 4]
    num_res_blocks = 2
    attention_resolutions = [16, 32, 64]  # Plus d'attention pour SR
    dropout = 0.1
    num_heads = 8
    use_scale_shift_norm = True
    
    # DIFFUSION
    timesteps = 1000
    beta_schedule = "linear"  # Linear fonctionne bien pour SR
    beta_start = 0.0001
    beta_end = 0.02
    
    # TRAINING (optimisé pour RTX 4070 8GB)
    batch_size = 1                    # 256x256 nécessite plus de VRAM
    gradient_accumulation_steps = 16   # Simule batch_size=16
    num_epochs = 100                  # SR converge plus vite
    learning_rate = 5e-5              # Plus petit pour stabilité
    warmup_steps = 500
    num_workers = 4
    pin_memory = True
    
    # MIXED PRECISION
    use_fp16 = True
    gradient_clip = 1.0
    
    # EMA
    ema_decay = 0.9999
    
    # CHECKPOINTS
    checkpoint_dir = "checkpoints_sr_64to256"
    sample_dir = "samples_sr_64to256"
    num_samples = 8                   # Moins de samples (plus lourd)


    
    sample_every_n_epochs = 30
    save_checkpoint_every = 1
    resume_from_checkpoint = None
    
    # BASE MODEL (pour générer low-res images)
    base_model_checkpoint = "checkpoints_text/best_model.pt"
    
    # OPTIMIZATIONS
    empty_cache_every_n_steps = 25    # Plus fréquent pour SR
    cudnn_benchmark = True
    
    device = "cuda"


class SRConfig_256to512:
    """Configuration pour SR Model: 256 → 512"""
    
    # DATA
    data_dir = "../data/train/cats_cleaned/good"
    
    # RESOLUTION
    low_res_size = 256
    high_res_size = 512
    scale_factor = 2        # 256 → 512 = 2x
    
    # SR UNET (plus léger car résolution plus haute)
    model_channels = 96     # Réduit pour fit en VRAM
    channel_mult = [1, 2, 3, 4]
    num_res_blocks = 2
    attention_resolutions = [32, 64]  # Moins d'attention (VRAM)
    dropout = 0.1
    num_heads = 6
    use_scale_shift_norm = True
    
    # DIFFUSION
    timesteps = 1000
    beta_schedule = "linear"
    beta_start = 0.0001
    beta_end = 0.02
    
    # TRAINING (très optimisé pour 512x512)
    batch_size = 1                    # 512x512 = beaucoup de VRAM
    gradient_accumulation_steps = 16  # Simule batch_size=16
    num_epochs = 150
    learning_rate = 3e-5
    warmup_steps = 300
    num_workers = 2                   # Réduit pour économiser RAM
    pin_memory = True
    
    # MIXED PRECISION
    use_fp16 = True
    gradient_clip = 1.0
    
    # EMA
    ema_decay = 0.9999
    
    # CHECKPOINTS
    checkpoint_dir = "checkpoints_sr_256to512"
    sample_dir = "samples_sr_256to512"
    num_samples = 4
    sample_every_n_epochs = 15
    save_checkpoint_every = 30
    resume_from_checkpoint = None
    
    # PREVIOUS SR MODEL
    sr_64to256_checkpoint = "checkpoints_sr_64to256/best_model.pt"
    base_model_checkpoint = "checkpoints_text/best_model.pt"
    
    # OPTIMIZATIONS
    empty_cache_every_n_steps = 10    # Très fréquent pour 512
    cudnn_benchmark = True
    
    device = "cuda"


# Pour faciliter l'import
def get_sr_config(stage="64to256"):
    """
    Retourne la config appropriée
    stage: "64to256" ou "256to512"
    """
    if stage == "64to256":
        return SRConfig_64to256()
    elif stage == "256to512":
        return SRConfig_256to512()
    else:
        raise ValueError(f"Stage inconnu: {stage}. Utilisez '64to256' ou '256to512'")
