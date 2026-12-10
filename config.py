"""
Configuration AMÉLIORÉE pour meilleurs résultats
- Timesteps réduits à 500 (plus facile à apprendre)
- Plus d'epochs (150)
- Modèle plus grand
"""

class DiffusionConfig:
    """Configuration OPTIMISÉE pour générer de meilleurs chats"""
    
    # Architecture du modèle (AUGMENTÉE)
    image_size = 64  # Taille des images
    # image_size = 128  # Taille des images
    in_channels = 3  # RGB
    model_channels = 192  # Augmenté de 128 à 192 pour plus de capacité
    out_channels = 3  # RGB
    num_res_blocks = 2  # Blocs résiduels
    attention_resolutions = [16, 8]  # Attention
    channel_mult = [1, 2, 3, 4]  # Augmenté le dernier niveau
    dropout = 0.1
    
    # Paramètres de diffusion (OPTIMISÉS)
    timesteps = 500  # Réduit de 1000 à 500 - PLUS FACILE !
    beta_start = 0.0001  # β_1
    beta_end = 0.02  # β_T
    beta_schedule = "cosine"  # Cosine = plus stable
    
    # Entraînement (AMÉLIORÉ)
    batch_size = 8
    num_epochs = 300  
    learning_rate = 1e-4  
    num_workers = 4
    
    # Chemins
    data_dir = "data/train/cats"
    checkpoint_dir = "checkpoints"
    sample_dir = "samples"
    
    # Génération d'échantillons
    num_samples = 16
    sample_every_n_epochs = 5
    save_checkpoint_every = 20
    
    # Device
    device = "cuda"
