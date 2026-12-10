# 🚀 Quick Start - Cascade SR 256x256

## Objectif

Passer de **64x64** (flou) à **256x256** (qualité pro) avec Super-Resolution !

## 📋 Étapes

### 1. Vérifier les prérequis

```bash
# Vérifier que le modèle 64x64 existe
ls src/checkpoints_text/best_model.pt

# Vérifier les données
ls data/train/cats_cleaned/good/
```

### 2. Entraîner le SR Model 64→256

**Option A : Windows**
```bash
.\train_sr_64to256.bat
```

**Option B : Manuel**
```bash
cd src
python train_sr.py --stage 64to256
```

### 3. Surveiller l'entraînement

```bash
# Voir les logs
tail -f src/training_sr.log

# Voir les samples
ls src/samples_sr_64to256/
```

**Samples :**
- Ligne du haut = Low-res 64x64 upsamplé
- Ligne du bas = High-res 256x256 généré

**Qualité attendue :**
- Epoch 50 : Formes nettes apparaissent
- Epoch 100 : Détails fins visibles
- Epoch 200 : Qualité professionnelle

### 4. Générer des images 256x256

**Option A : Windows**
```bash
.\generate_sr.bat
```

**Option B : Manuel**
```bash
cd src
python generate_cascade.py \
    --prompt "a fluffy white cat" \
    --resolution 256 \
    --num_images 4
```

## ⏱️ Temps estimé

- **Entraînement** : 10-15 heures (200 epochs)
- **Génération** : ~30 secondes par image

## 💾 VRAM

- **Training** : ~6 GB
- **Inference** : ~2 GB

## 📊 Résultats

| Avant (64x64) | Après (256x256) |
|---------------|-----------------|
| Flou          | Net             |
| Peu de détails| Détails fins    |
| ⭐⭐          | ⭐⭐⭐⭐        |

## 🔧 Configuration

Si problème de VRAM, dans `src/sr_config.py` :

```python
class SRConfig_64to256:
    batch_size = 1                   # Réduire
    gradient_accumulation_steps = 16 # Augmenter
    model_channels = 96              # Réduire
```

## 📚 Documentation complète

Voir [CASCADE_SR_GUIDE.md](CASCADE_SR_GUIDE.md) pour tous les détails !

## ✅ Checklist

- [ ] Modèle 64x64 entraîné
- [ ] Dataset disponible
- [ ] Lancer `train_sr_64to256.bat`
- [ ] Attendre 200 epochs
- [ ] Tester avec `generate_sr.bat`

---

**C'est parti pour la qualité pro ! 🎨**
