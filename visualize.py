"""
Script pour visualiser les images du dataset et des exemples de bruit
"""

import os
import torch

# Forcer matplotlib à utiliser un backend non-interactif pour éviter les erreurs tkinter
import matplotlib
matplotlib.use('Agg')  # Doit être appelé AVANT d'importer pyplot
import matplotlib.pyplot as plt

from torchvision.utils import make_grid
from dataset import CatDataset, denormalize
from diffusion import get_beta_schedule
import numpy as np


def visualize_dataset(data_dir="data/train/cats", num_images=16, save_path="dataset_preview.png"):
    """Visualise quelques images du dataset"""
    print(f"📸 Visualisation du dataset...")
    
    # Charger le dataset
    dataset = CatDataset(data_dir, image_size=64, augment=False)
    
    # Sélectionner des images aléatoires
    indices = np.random.choice(len(dataset), min(num_images, len(dataset)), replace=False)
    images = torch.stack([dataset[i] for i in indices])
    
    # Dénormaliser
    images = denormalize(images)
    
    # Créer une grille
    grid = make_grid(images, nrow=4, padding=2)
    
    # Afficher
    plt.figure(figsize=(12, 12))
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
    plt.axis('off')
    plt.title(f'Dataset Preview - {len(dataset)} images au total')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Aperçu sauvegardé: {save_path}")
    plt.close()


def visualize_noise_schedule(timesteps=1000, save_path="noise_schedule.png"):
    """Visualise les différents schedules de beta"""
    print(f"📊 Visualisation des schedules de bruit...")
    
    # Créer les schedules
    betas_linear = get_beta_schedule("linear", timesteps).numpy()
    betas_cosine = get_beta_schedule("cosine", timesteps).numpy()
    betas_quad = get_beta_schedule("quadratic", timesteps).numpy()
    
    # Calculer les alphas cumulatifs
    alphas_linear = 1 - betas_linear
    alphas_cosine = 1 - betas_cosine
    alphas_quad = 1 - betas_quad
    
    alphas_cumprod_linear = np.cumprod(alphas_linear)
    alphas_cumprod_cosine = np.cumprod(alphas_cosine)
    alphas_cumprod_quad = np.cumprod(alphas_quad)
    
    # Créer la figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Beta schedule
    axes[0, 0].plot(betas_linear, label='Linear', alpha=0.7)
    axes[0, 0].plot(betas_cosine, label='Cosine', alpha=0.7)
    axes[0, 0].plot(betas_quad, label='Quadratic', alpha=0.7)
    axes[0, 0].set_xlabel('Timestep t')
    axes[0, 0].set_ylabel('β_t')
    axes[0, 0].set_title('Beta Schedule')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Alpha schedule
    axes[0, 1].plot(alphas_linear, label='Linear', alpha=0.7)
    axes[0, 1].plot(alphas_cosine, label='Cosine', alpha=0.7)
    axes[0, 1].plot(alphas_quad, label='Quadratic', alpha=0.7)
    axes[0, 1].set_xlabel('Timestep t')
    axes[0, 1].set_ylabel('α_t = 1 - β_t')
    axes[0, 1].set_title('Alpha Schedule')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Cumulative alpha (signal preservation)
    axes[1, 0].plot(alphas_cumprod_linear, label='Linear', alpha=0.7)
    axes[1, 0].plot(alphas_cumprod_cosine, label='Cosine', alpha=0.7)
    axes[1, 0].plot(alphas_cumprod_quad, label='Quadratic', alpha=0.7)
    axes[1, 0].set_xlabel('Timestep t')
    axes[1, 0].set_ylabel('ᾱ_t = ∏α_t')
    axes[1, 0].set_title('Cumulative Alpha (Signal Preservation)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Noise level
    noise_linear = np.sqrt(1 - alphas_cumprod_linear)
    noise_cosine = np.sqrt(1 - alphas_cumprod_cosine)
    noise_quad = np.sqrt(1 - alphas_cumprod_quad)
    
    axes[1, 1].plot(noise_linear, label='Linear', alpha=0.7)
    axes[1, 1].plot(noise_cosine, label='Cosine', alpha=0.7)
    axes[1, 1].plot(noise_quad, label='Quadratic', alpha=0.7)
    axes[1, 1].set_xlabel('Timestep t')
    axes[1, 1].set_ylabel('√(1 - ᾱ_t)')
    axes[1, 1].set_title('Noise Level')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Schedules sauvegardés: {save_path}")
    plt.close()


def visualize_forward_process(data_dir="data/train/cats", save_path="forward_process.png"):
    """Visualise le processus forward (ajout progressif de bruit)"""
    print(f"🔄 Visualisation du processus forward...")
    
    from diffusion import DDPM, UNet
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Charger une image
    dataset = CatDataset(data_dir, image_size=64, augment=False)
    if len(dataset) == 0:
        print("❌ Aucune image dans le dataset")
        return
    
    image = dataset[0].unsqueeze(0).to(device)
    
    # Créer un modèle minimal (pas besoin du vrai modèle)
    timesteps = 1000
    betas = get_beta_schedule("linear", timesteps)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0).to(device)
    
    # Sélectionner des timesteps à visualiser
    t_steps = [0, 50, 100, 200, 300, 400, 500, 700, 999]
    
    images = [denormalize(image.cpu())]
    
    for t in t_steps[1:]:
        t_tensor = torch.tensor([t], device=device)
        
        # Forward diffusion manuelle
        sqrt_alphas_cumprod_t = torch.sqrt(alphas_cumprod[t])
        sqrt_one_minus_alphas_cumprod_t = torch.sqrt(1.0 - alphas_cumprod[t])
        
        noise = torch.randn_like(image)
        noisy_image = sqrt_alphas_cumprod_t * image + sqrt_one_minus_alphas_cumprod_t * noise
        
        images.append(denormalize(noisy_image.cpu()))
    
    # Créer la figure
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    
    for idx, (ax, img, t) in enumerate(zip(axes.flat, images, [0] + t_steps[1:])):
        ax.imshow(img[0].permute(1, 2, 0).numpy())
        ax.axis('off')
        ax.set_title(f't = {t}')
    
    plt.suptitle('Forward Diffusion Process: ajout progressif de bruit', fontsize=14, y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Processus forward sauvegardé: {save_path}")
    plt.close()


def main():
    """Génère toutes les visualisations"""
    print("=" * 60)
    print("🎨 Génération des visualisations")
    print("=" * 60 + "\n")
    
    # Créer le répertoire de sortie
    os.makedirs("visualizations", exist_ok=True)
    
    # 1. Dataset preview
    try:
        visualize_dataset(
            save_path="visualizations/dataset_preview.png"
        )
    except Exception as e:
        print(f"⚠️  Erreur lors de la visualisation du dataset: {e}")
    
    # 2. Noise schedules
    try:
        visualize_noise_schedule(
            save_path="visualizations/noise_schedule.png"
        )
    except Exception as e:
        print(f"⚠️  Erreur lors de la visualisation des schedules: {e}")
    
    # 3. Forward process
    try:
        visualize_forward_process(
            save_path="visualizations/forward_process.png"
        )
    except Exception as e:
        print(f"⚠️  Erreur lors de la visualisation du forward process: {e}")
    
    print("\n" + "=" * 60)
    print("✅ Visualisations terminées!")
    print("📁 Fichiers sauvegardés dans: visualizations/")
    print("=" * 60)


if __name__ == '__main__':
    main()
