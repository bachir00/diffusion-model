

class DiffusionConfig:
    """Configuration PRO pour RTX 4070 Laptop 8GB - Qualité Midjourney-like avec conditionnement texte"""
    
    # DATA
    data_dir = "../data/train/cats_cleaned/good"
    data_captions_dir = "../data/train/cats_cleaned/good_captions"  # utilisez ce dossier si vous avez des captions
    
    image_size = 64                  # gardez 128 pour commencer
    in_channels = 3
    out_channels = 3
    
    # TEXT CONDITIONING (Text-to-Image)
    use_text_conditioning = True      # Active le conditionnement texte
    clip_model_name = "openai/clip-vit-base-patch32"  # Modèle CLIP pour encoder le texte
    context_dim = 512                 # Dimension des embeddings CLIP (512 pour base, 768 pour large)
    sample_prompts = [
        "a cute cat",
        "a fluffy kitten", 
        "a cat sleeping",
        "a cat playing",
        "a persian cat",
        "a siamese cat",
        "a grey cat",
        "a black cat"
    ]  # Prompts utilisés pour la génération d'échantillons

    # UNet Puissant - ~120M params
    model_channels = 160              # capacité élevée
    channel_mult = [1, 2, 3, 4]      # hiérarchie complète
    num_res_blocks = 3                # CRUCIAL pour qualité
    attention_resolutions = [8, 16, 32]  # multi-scale attention
    dropout = 0.1
    num_heads = 8                     # attention multi-têtes
    use_scale_shift_norm = True       # améliore stabilité
    
    # Diffusion - Configuration optimale
    timesteps = 1000
    beta_schedule = "cosine"          # meilleur pour images naturelles
    beta_start = 0.0001
    beta_end = 0.02
    
    # Training OPTIMISÉ pour 8GB VRAM
    batch_size = 4                    # ⚠️ CRITIQUE : 4 au lieu de 6
    gradient_accumulation_steps = 4   # simule batch_size=16
    num_epochs = 400                  # 5000 images = besoin de + d'epochs
    learning_rate = 1e-4              # conservateur = stable
    warmup_steps = 1000               # stabilise début training
    num_workers = 4
    pin_memory = True                 # accélère transfert CPU->GPU
    
    # Mixed Precision (OBLIGATOIRE pour 8GB)
    use_fp16 = True                   # divise VRAM par ~2 !
    gradient_clip = 1.0               # évite explosions de gradient
    
    # EMA (crucial pour qualité finale)
    ema_decay = 0.9999                # très élevé = images plus propres
    
    # Checkpoints & Monitoring
    checkpoint_dir = "checkpoints_text"
    sample_dir = "samples_text"
    num_samples = 16
    sample_every_n_epochs = 50        # moins fréquent (gain de temps)
    save_checkpoint_every = 20
    resume_from_checkpoint = None     # chemin si vous reprenez training
    
    # Optimisations VRAM
    empty_cache_every_n_steps = 50    # nettoie VRAM régulièrement
    cudnn_benchmark = True            # accélère convolutions
    
    device = "cuda"
