"""
Script pour afficher les informations d'un checkpoint
"""

import torch
import sys

def inspect_checkpoint(checkpoint_path):
    """Affiche les informations d'un checkpoint"""
    
    print(f"\n📋 Inspection du checkpoint: {checkpoint_path}\n")
    print("=" * 60)
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        print(f"✅ Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"✅ Loss: {checkpoint.get('loss', 'N/A'):.6f}")
        
        if 'config' in checkpoint:
            config = checkpoint['config']
            print(f"\n📊 Configuration:")
            print(f"   - Image size: {config.image_size}")
            print(f"   - Batch size: {config.batch_size}")
            print(f"   - Learning rate: {config.learning_rate}")
            print(f"   - Timesteps: {config.timesteps}")
            print(f"   - Total epochs: {config.num_epochs}")
        
        print(f"\n📦 Contenu du checkpoint:")
        for key in checkpoint.keys():
            if key not in ['model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict']:
                print(f"   - {key}: {type(checkpoint[key])}")
            else:
                print(f"   - {key}: <state_dict>")
        
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ Erreur lors de la lecture du checkpoint: {e}")

if __name__ == '__main__':
    if len(sys.argv) > 1:
        checkpoint_path = sys.argv[1]
    else:
        # Par défaut, inspecter le dernier checkpoint
        import glob
        checkpoints = glob.glob("checkpoints/checkpoint_epoch_*.pt")
        if checkpoints:
            checkpoints.sort()
            checkpoint_path = checkpoints[-1]
        else:
            print("❌ Aucun checkpoint trouvé!")
            sys.exit(1)
    
    inspect_checkpoint(checkpoint_path)
