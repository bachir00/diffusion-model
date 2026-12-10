"""
Script de test pour vérifier l'implémentation du modèle DDPM
"""

import torch
import sys

def test_imports():
    """Test que tous les modules peuvent être importés"""
    print("🧪 Test 1: Importation des modules...")
    try:
        from config import DiffusionConfig
        from diffusion import DDPM, UNet, get_beta_schedule
        from dataset import CatDataset, denormalize
        print("✅ Tous les modules importés avec succès")
        return True
    except Exception as e:
        print(f"❌ Erreur d'importation: {e}")
        return False


def test_beta_schedules():
    """Test les différents schedules de beta"""
    print("\n🧪 Test 2: Beta schedules...")
    try:
        from diffusion import get_beta_schedule
        
        timesteps = 1000
        
        # Test linear
        betas_linear = get_beta_schedule("linear", timesteps)
        assert betas_linear.shape == (timesteps,), "Mauvaise shape pour linear"
        assert torch.all(betas_linear > 0), "Betas négatifs"
        
        # Test cosine
        betas_cosine = get_beta_schedule("cosine", timesteps)
        assert betas_cosine.shape == (timesteps,), "Mauvaise shape pour cosine"
        
        # Test quadratic
        betas_quad = get_beta_schedule("quadratic", timesteps)
        assert betas_quad.shape == (timesteps,), "Mauvaise shape pour quadratic"
        
        print(f"✅ Beta schedules OK")
        print(f"   Linear: min={betas_linear.min():.6f}, max={betas_linear.max():.6f}")
        print(f"   Cosine: min={betas_cosine.min():.6f}, max={betas_cosine.max():.6f}")
        print(f"   Quadratic: min={betas_quad.min():.6f}, max={betas_quad.max():.6f}")
        return True
    except Exception as e:
        print(f"❌ Erreur dans beta schedules: {e}")
        return False


def test_unet():
    """Test l'architecture U-Net"""
    print("\n🧪 Test 3: Architecture U-Net...")
    try:
        from diffusion import UNet
        
        # Créer le modèle
        unet = UNet(
            in_channels=3,
            out_channels=3,
            model_channels=64,  # Réduit pour le test
            num_res_blocks=1,
            attention_resolutions=[16],
            channel_mult=[1, 2, 2],
            dropout=0.1,
            image_size=32  # Réduit pour le test
        )
        
        # Compter les paramètres
        num_params = sum(p.numel() for p in unet.parameters())
        print(f"✅ U-Net créé avec {num_params:,} paramètres")
        
        # Test forward pass
        batch_size = 2
        x = torch.randn(batch_size, 3, 32, 32)
        t = torch.randint(0, 1000, (batch_size,))
        
        output = unet(x, t)
        
        assert output.shape == x.shape, f"Mauvaise shape: {output.shape} vs {x.shape}"
        print(f"✅ Forward pass OK: {x.shape} → {output.shape}")
        
        return True
    except Exception as e:
        print(f"❌ Erreur dans U-Net: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_ddpm():
    """Test le modèle DDPM complet"""
    print("\n🧪 Test 4: DDPM...")
    try:
        from diffusion import DDPM, UNet
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"   Device: {device}")
        
        # Créer un petit modèle pour le test
        unet = UNet(
            in_channels=3,
            out_channels=3,
            model_channels=32,
            num_res_blocks=1,
            attention_resolutions=[],
            channel_mult=[1, 2],
            dropout=0.0,
            image_size=32
        ).to(device)
        
        ddpm = DDPM(
            model=unet,
            timesteps=100,  # Réduit pour le test
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="linear",
            device=device
        ).to(device)
        
        print("✅ DDPM créé")
        
        # Test forward diffusion
        batch_size = 2
        x = torch.randn(batch_size, 3, 32, 32).to(device)
        t = torch.randint(0, 100, (batch_size,)).to(device)
        
        x_noisy = ddpm.q_sample(x, t)
        assert x_noisy.shape == x.shape, "Mauvaise shape pour q_sample"
        print(f"✅ Forward diffusion OK")
        
        # Test loss
        loss = ddpm.p_losses(x, t)
        assert loss.item() >= 0, "Loss négative"
        print(f"✅ Loss computation OK: {loss.item():.4f}")
        
        # Test sampling (juste quelques steps)
        print("   Test sampling (cela peut prendre quelques secondes)...")
        with torch.no_grad():
            samples = ddpm.sample(
                batch_size=1,
                channels=3,
                image_size=32
            )
        assert samples.shape == (1, 3, 32, 32), "Mauvaise shape pour sampling"
        print(f"✅ Sampling OK")
        
        return True
    except Exception as e:
        print(f"❌ Erreur dans DDPM: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dataset():
    """Test le dataset"""
    print("\n🧪 Test 5: Dataset...")
    try:
        from dataset import CatDataset
        import os
        
        data_dir = "data/train/cats"
        
        if not os.path.exists(data_dir):
            print(f"⚠️  Répertoire {data_dir} non trouvé, test skipped")
            return True
        
        dataset = CatDataset(
            data_dir=data_dir,
            image_size=64,
            augment=False
        )
        
        print(f"✅ Dataset créé avec {len(dataset)} images")
        
        # Charger une image
        if len(dataset) > 0:
            img = dataset[0]
            assert img.shape == (3, 64, 64), f"Mauvaise shape: {img.shape}"
            assert img.min() >= -1.1 and img.max() <= 1.1, "Normalisation incorrecte"
            print(f"✅ Chargement d'image OK: shape={img.shape}, range=[{img.min():.2f}, {img.max():.2f}]")
        
        return True
    except Exception as e:
        print(f"❌ Erreur dans Dataset: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_training_step():
    """Test une itération complète d'entraînement"""
    print("\n🧪 Test 6: Itération d'entraînement complète...")
    try:
        from diffusion import DDPM, UNet
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Créer le modèle
        unet = UNet(
            in_channels=3,
            out_channels=3,
            model_channels=32,
            num_res_blocks=1,
            attention_resolutions=[],
            channel_mult=[1, 2],
            dropout=0.0,
            image_size=32
        ).to(device)
        
        ddpm = DDPM(
            model=unet,
            timesteps=100,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="linear",
            device=device
        ).to(device)
        
        # Optimiseur
        optimizer = torch.optim.AdamW(ddpm.parameters(), lr=1e-4)
        
        # Batch simulé
        batch = torch.randn(4, 3, 32, 32).to(device)
        
        # Forward
        loss = ddpm(batch)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"✅ Itération d'entraînement OK, loss={loss.item():.4f}")
        return True
    except Exception as e:
        print(f"❌ Erreur dans l'entraînement: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Exécute tous les tests"""
    print("=" * 60)
    print("🚀 Tests du modèle DDPM")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_beta_schedules,
        test_unet,
        test_ddpm,
        test_dataset,
        test_full_training_step
    ]
    
    results = []
    for test in tests:
        result = test()
        results.append(result)
    
    print("\n" + "=" * 60)
    print("📊 Résumé des tests")
    print("=" * 60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"✅ Tests réussis: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 Tous les tests sont passés! Le modèle est prêt pour l'entraînement.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) échoué(s). Veuillez corriger les erreurs.")
        return 1


if __name__ == '__main__':
    exit_code = run_all_tests()
    sys.exit(exit_code)
