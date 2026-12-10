"""
Surveillance du processus d'apprentissage du modèle DDPM
Visualise le forward process et les prédictions du modèle
"""

import os
import torch
import torch.nn.functional as F
from torchvision.utils import save_image, make_grid

# Forcer matplotlib à utiliser un backend non-interactif pour éviter les erreurs tkinter
import matplotlib
matplotlib.use('Agg')  # Doit être appelé AVANT d'importer pyplot
import matplotlib.pyplot as plt

from dataset import denormalize


def save_surveillance_samples(ddpm, dataloader, config, epoch, device):
    """
    Sauvegarde des échantillons de surveillance pour visualiser l'apprentissage
    
    Crée une grille montrant :
    - Colonne 1 : Images originales
    - Colonne 2 : Images bruitées (forward process)
    - Colonne 3 : Bruit prédit par le modèle
    - Colonne 4 : Tentative de débruitage
    
    Args:
        ddpm: Modèle DDPM
        dataloader: DataLoader pour obtenir des images réelles
        config: Configuration
        epoch: Numéro de l'epoch
        device: Device (cuda/cpu)
    """
    print(f"\n🔍 Génération des échantillons de surveillance (epoch {epoch})...")
    
    # Créer le dossier surveillance
    surveillance_dir = os.path.join("surveillance", f"epoch_{epoch:04d}")
    os.makedirs(surveillance_dir, exist_ok=True)
    
    # Prendre un batch d'images réelles
    ddpm.eval()
    with torch.no_grad():
        # Obtenir des images réelles
        real_images = next(iter(dataloader)).to(device)
        batch_size = min(4, real_images.shape[0])  # Limiter à 4 images
        real_images = real_images[:batch_size]
        
        # Tester à différents timesteps (adaptés au nombre total de timesteps)
        max_t = config.timesteps - 1
        timesteps_to_test = [
            max_t // 10,      # ~10% (50 si 500 timesteps)
            max_t // 4,       # ~25% (125 si 500 timesteps)
            max_t // 2,       # ~50% (250 si 500 timesteps)
            int(max_t * 0.7), # ~70% (350 si 500 timesteps)
            int(max_t * 0.9)  # ~90% (450 si 500 timesteps)
        ]
        
        for t_val in timesteps_to_test:
            # Créer le timestep
            t = torch.full((batch_size,), t_val, device=device, dtype=torch.long)
            
            # 1. Forward process : ajouter du bruit
            noise = torch.randn_like(real_images)
            noisy_images = ddpm.q_sample(real_images, t, noise)
            
            # 2. Prédire le bruit avec le modèle
            predicted_noise = ddpm.model(noisy_images, t)
            
            # 3. Reconstruire l'image (approximation de x_0)
            # Formule : x_0 ≈ (x_t - √(1-ᾱ_t) * ε_θ) / √ᾱ_t
            sqrt_alphas_cumprod_t = ddpm._extract(
                ddpm.sqrt_alphas_cumprod, t, real_images.shape
            )
            sqrt_one_minus_alphas_cumprod_t = ddpm._extract(
                ddpm.sqrt_one_minus_alphas_cumprod, t, real_images.shape
            )
            
            reconstructed = (noisy_images - sqrt_one_minus_alphas_cumprod_t * predicted_noise) / sqrt_alphas_cumprod_t
            
            # Créer la grille de visualisation
            # Format : [Original | Bruitée | Bruit Réel | Bruit Prédit | Reconstruite]
            comparison = []
            
            for i in range(batch_size):
                row = [
                    denormalize(real_images[i:i+1]),           # Original
                    denormalize(noisy_images[i:i+1]),          # Bruitée
                    denormalize(noise[i:i+1]),                 # Bruit réel (visualisé)
                    denormalize(predicted_noise[i:i+1]),       # Bruit prédit
                    denormalize(reconstructed[i:i+1])          # Reconstruite
                ]
                comparison.extend(row)
            
            # Empiler et clipper
            comparison = torch.cat(comparison, dim=0)
            comparison = torch.clamp(comparison, 0.0, 1.0)
            
            # Sauvegarder
            save_path = os.path.join(surveillance_dir, f"timestep_{t_val:04d}.png")
            save_image(comparison, save_path, nrow=5)
        
        # Créer aussi une comparaison de tous les timesteps
        create_timeline_visualization(
            ddpm, real_images[0:1], device, surveillance_dir
        )
    
    print(f"✅ Surveillance sauvegardée dans: {surveillance_dir}")


def create_timeline_visualization(ddpm, image, device, output_dir):
    """
    Crée une visualisation "timeline" montrant l'évolution du bruit
    et des prédictions à différents timesteps
    """
    with torch.no_grad():
        # Adapter au nombre total de timesteps
        max_t = ddpm.timesteps - 1
        timesteps = [
            0,
            max_t // 10,
            max_t // 5,
            int(max_t * 0.3),
            int(max_t * 0.4),
            int(max_t * 0.5),
            int(max_t * 0.6),
            int(max_t * 0.7),
            int(max_t * 0.8),
            int(max_t * 0.9),
            max_t
        ]
        
        rows = []
        
        for t_val in timesteps:
            t = torch.tensor([t_val], device=device, dtype=torch.long)
            
            # Forward : ajouter du bruit
            noise = torch.randn_like(image)
            noisy_image = ddpm.q_sample(image, t, noise)
            
            # Prédire le bruit
            predicted_noise = ddpm.model(noisy_image, t)
            
            # Reconstruire
            sqrt_alphas_cumprod_t = ddpm._extract(
                ddpm.sqrt_alphas_cumprod, t, image.shape
            )
            sqrt_one_minus_alphas_cumprod_t = ddpm._extract(
                ddpm.sqrt_one_minus_alphas_cumprod, t, image.shape
            )
            
            reconstructed = (noisy_image - sqrt_one_minus_alphas_cumprod_t * predicted_noise) / sqrt_alphas_cumprod_t
            
            # Ajouter la ligne [Original, Bruitée, Reconstruite]
            row = torch.cat([
                denormalize(image),
                denormalize(noisy_image),
                denormalize(reconstructed)
            ], dim=0)
            
            rows.append(row)
        
        # Empiler toutes les lignes
        timeline = torch.cat(rows, dim=0)
        timeline = torch.clamp(timeline, 0.0, 1.0)
        
        # Sauvegarder
        save_path = os.path.join(output_dir, "timeline.png")
        save_image(timeline, save_path, nrow=3)
        
        # Créer aussi une version avec labels
        create_labeled_timeline(timeline, timesteps, output_dir)


def create_labeled_timeline(timeline_tensor, timesteps, output_dir):
    """
    Crée une version avec labels des timesteps
    """
    # Temporairement désactivé - la timeline.png suffit  
    print("  ℹ️  Timeline avec labels skippée (timeline.png disponible)")
    return



def create_surveillance_summary(surveillance_base_dir, output_path="surveillance/summary.png"):
    """
    Crée un résumé de l'évolution de l'apprentissage au fil des epochs
    """
    import glob
    
    epoch_dirs = sorted(glob.glob(os.path.join(surveillance_base_dir, "epoch_*")))
    
    if len(epoch_dirs) < 2:
        return
    
    # Prendre les timelines de chaque epoch
    timelines = []
    epoch_numbers = []
    
    for epoch_dir in epoch_dirs:
        timeline_path = os.path.join(epoch_dir, "timeline.png")
        if os.path.exists(timeline_path):
            from PIL import Image
            img = Image.open(timeline_path)
            timelines.append(img)
            
            # Extraire le numéro d'epoch
            epoch_num = int(epoch_dir.split("epoch_")[-1])
            epoch_numbers.append(epoch_num)
    
    if not timelines:
        return
    
    # Créer une grille combinant plusieurs epochs
    fig, axes = plt.subplots(1, len(timelines), figsize=(5*len(timelines), 10))
    
    if len(timelines) == 1:
        axes = [axes]
    
    for i, (img, epoch_num) in enumerate(zip(timelines, epoch_numbers)):
        axes[i].imshow(img)
        axes[i].axis('off')
        axes[i].set_title(f'Epoch {epoch_num}', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Résumé de surveillance créé: {output_path}")


