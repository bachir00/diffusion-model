"""
Script d'entraînement du modèle DDPM
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

# Forcer matplotlib à utiliser un backend non-interactif pour éviter les erreurs tkinter
import matplotlib
matplotlib.use('Agg')  # Doit être appelé AVANT d'importer pyplot
import matplotlib.pyplot as plt

from config import DiffusionConfig
from diffusion import DDPM, UNet
from dataset import CatDataset, denormalize
from surveillance_utils import save_surveillance_samples, create_surveillance_summary



def create_directories(config):
    """Crée les répertoires nécessaires"""
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.sample_dir, exist_ok=True)
    os.makedirs("surveillance", exist_ok=True)
    print(f"✅ Répertoires créés: {config.checkpoint_dir}, {config.sample_dir}, surveillance")


def save_samples(ddpm, config, epoch, device):
    """Génère et sauvegarde des échantillons"""
    print(f"\n📸 Génération d'échantillons pour l'epoch {epoch}...")
    
    ddpm.eval()
    samples = ddpm.sample(
        batch_size=config.num_samples,
        channels=config.in_channels,
        image_size=config.image_size
    )
    
    # Dénormaliser les images (de [-1, 1] vers [0, 1])
    samples = denormalize(samples)
    
    # IMPORTANT: Clipper les valeurs pour éviter les artefacts
    samples = torch.clamp(samples, 0.0, 1.0)
    
    # Sauvegarder en grille
    # Gérer le cas où epoch est 'final' (string) ou un nombre
    if isinstance(epoch, str):
        save_path = os.path.join(config.sample_dir, f'samples_epoch_{epoch}.png')
    else:
        save_path = os.path.join(config.sample_dir, f'samples_epoch_{epoch:04d}.png')
    save_image(samples, save_path, nrow=4)
    print(f"✅ Échantillons sauvegardés: {save_path}")


def plot_losses(losses, save_path):
    """Trace et sauvegarde le graphique des losses"""
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.title('Training Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()


def train(resume_from_checkpoint=None):
    """Fonction principale d'entraînement
    
    Args:
        resume_from_checkpoint: Chemin vers un checkpoint pour reprendre l'entraînement
    """
    
    # Configuration
    config = DiffusionConfig()
    
    # Device
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")
    
    # Créer les répertoires
    create_directories(config)
    
    # Dataset et DataLoader
    print("\n📂 Chargement du dataset...")
    dataset = CatDataset(
        data_dir=config.data_dir,
        image_size=config.image_size,
        augment=True
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    print(f"✅ Dataset chargé: {len(dataset)} images")
    print(f"✅ Batch size: {config.batch_size}")
    print(f"✅ Nombre de batches par epoch: {len(dataloader)}")
    
    # Modèle U-Net
    print("\n🏗️  Construction du modèle...")
    unet = UNet(
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        model_channels=config.model_channels,
        num_res_blocks=config.num_res_blocks,
        attention_resolutions=config.attention_resolutions,
        channel_mult=config.channel_mult,
        dropout=config.dropout,
        image_size=config.image_size
    ).to(device)
    
    # Compter les paramètres
    num_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    print(f"✅ Modèle U-Net créé avec {num_params:,} paramètres")
    
    # DDPM
    ddpm = DDPM(
        model=unet,
        timesteps=config.timesteps,
        beta_start=config.beta_start,
        beta_end=config.beta_end,
        beta_schedule=config.beta_schedule,
        device=device
    ).to(device)
    
    print(f"✅ DDPM créé avec {config.timesteps} timesteps")
    
    # Optimiseur
    optimizer = torch.optim.AdamW(ddpm.parameters(), lr=config.learning_rate)
    
    # Scheduler (optionnel)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.num_epochs
    )
    
    print(f"✅ Optimiseur: AdamW (lr={config.learning_rate})")
    
    # Variables pour la reprise
    start_epoch = 0
    losses = []
    
    # Charger un checkpoint si spécifié
    if resume_from_checkpoint:
        if os.path.exists(resume_from_checkpoint):
            print(f"\n📥 Chargement du checkpoint: {resume_from_checkpoint}")
            checkpoint = torch.load(resume_from_checkpoint, map_location=device, weights_only=False)
            
            ddpm.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch']
            
            print(f"✅ Checkpoint chargé! Reprise depuis l'epoch {start_epoch}")
            print(f"   Loss du checkpoint: {checkpoint['loss']:.4f}")
        else:
            print(f"⚠️  Checkpoint non trouvé: {resume_from_checkpoint}")
            print("   Démarrage d'un nouvel entraînement...")
    
    # Entraînement
    print(f"\n🚀 Début de l'entraînement de l'epoch {start_epoch+1} à {config.num_epochs}...\n")
    
    global_step = 0
    
    for epoch in range(start_epoch, config.num_epochs):
        ddpm.train()
        epoch_loss = 0.0
        
        pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{config.num_epochs}')
        
        for batch_idx, images in enumerate(pbar):
            images = images.to(device)
            
            # Forward pass
            loss = ddpm(images)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping (optionnel mais recommandé)
            torch.nn.utils.clip_grad_norm_(ddpm.parameters(), 1.0)
            
            optimizer.step()
            
            # Tracking
            batch_loss = loss.item()
            epoch_loss += batch_loss
            losses.append(batch_loss)
            global_step += 1
            
            # Mise à jour de la progress bar
            pbar.set_postfix({
                'loss': f'{batch_loss:.4f}',
                'avg_loss': f'{epoch_loss/(batch_idx+1):.4f}'
            })
        
        # Learning rate scheduling
        scheduler.step()
        
        # Moyenne de la loss pour l'epoch
        avg_epoch_loss = epoch_loss / len(dataloader)
        print(f"\n📊 Epoch {epoch+1} - Average Loss: {avg_epoch_loss:.4f}")
        
        # Générer des échantillons
        if (epoch + 1) % config.sample_every_n_epochs == 0:
            save_samples(ddpm, config, epoch + 1, device)
            
            # Sauvegarder aussi la surveillance tous les 5 epochs
            if (epoch + 1) % 5 == 0:
                save_surveillance_samples(ddpm, dataloader, config, epoch + 1, device)
                # Créer un résumé de l'évolution
                create_surveillance_summary("surveillance")
        
        # Sauvegarder le checkpoint
        if (epoch + 1) % config.save_checkpoint_every == 0:
            checkpoint_path = os.path.join(
                config.checkpoint_dir, f'checkpoint_epoch_{epoch+1:04d}.pt'
            )
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': ddpm.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_epoch_loss,
                'config': config
            }, checkpoint_path)
            print(f"💾 Checkpoint sauvegardé: {checkpoint_path}")
        
        # Sauvegarder le graphique des losses
        plot_losses(losses, os.path.join(config.checkpoint_dir, 'training_loss.png'))
    
    # Sauvegarder le modèle final
    final_path = os.path.join(config.checkpoint_dir, 'final_model.pt')
    torch.save({
        'model_state_dict': ddpm.state_dict(),
        'config': config
    }, final_path)
    print(f"\n✅ Entraînement terminé! Modèle final sauvegardé: {final_path}")
    
    # Générer des échantillons finaux
    print("\n📸 Génération d'échantillons finaux...")
    save_samples(ddpm, config, 'final', device)


if __name__ == '__main__':
    train()
