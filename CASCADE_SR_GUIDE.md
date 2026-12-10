# 🚀 Cascade Super-Resolution - Guide Complet

## 📋 Vue d'ensemble

Ce système implémente une **architecture cascade** pour générer des images haute résolution (jusqu'à 512x512) à partir de prompts textuels.

### Architecture

```
Text Prompt "a fluffy cat"
    ↓
[Base Model] → 64x64
    ↓
[SR Model 1] → 256x256  (4x upscale)
    ↓
[SR Model 2] → 512x512  (2x upscale) [Optionnel]
```

### Pourquoi cette approche ?

✅ **Efficace en VRAM** : Chaque modèle traite une résolution spécifique
✅ **Qualité professionnelle** : Utilisée par DALL-E 2, Imagen (Google)
✅ **Modulaire** : Entraîner les modèles indépendamment
✅ **Évolutif** : Facile d'ajouter 512→1024 plus tard

---

## 📁 Structure des fichiers

```
src/
├── sr_model.py           # Architecture SR UNet
├── sr_config.py          # Configurations 64→256 et 256→512
├── sr_dataset.py         # Dataset pour SR training
├── sr_diffusion.py       # DDPM wrapper pour SR
├── train_sr.py           # Script d'entraînement SR
├── generate_cascade.py   # Pipeline génération complet
└── checkpoints_sr_64to256/   # Checkpoints SR 64→256
    └── checkpoints_sr_256to512/ # Checkpoints SR 256→512
```

---

## 🎯 Plan d'Action

### Phase 1 : Entraîner SR 64→256 (PRIORITAIRE)

C'est la phase actuelle. On va d'abord maîtriser 256x256.

#### Étape 1 : Vérifier les prérequis

```bash
# Vérifier que le modèle base 64x64 existe
ls checkpoints_text/best_model.pt

# Vérifier les données
ls data/train/cats_cleaned/good/
ls data/train/cats_cleaned/good_captions/
```

#### Étape 2 : Lancer l'entraînement SR 64→256

```bash
cd src
python train_sr.py --stage 64to256
```

**Paramètres importants** (dans `sr_config.py`) :
```python
batch_size = 2                    # 256x256 = lourd
gradient_accumulation_steps = 8   # Simule batch=16
num_epochs = 200                  # SR converge vite
learning_rate = 5e-5              # Stable
```

**Durée estimée** : 
- ~2-3 secondes par batch
- ~200 epochs = 10-15 heures sur RTX 4070

#### Étape 3 : Surveiller l'entraînement

```bash
# Logs en temps réel
tail -f training_sr.log

# Voir les samples générés
ls samples_sr_64to256/
```

Les samples montrent :
- Ligne du haut : Low-res upsampled (64→256 bilinéaire)
- Ligne du bas : High-res généré par SR model

**Qualité attendue** : Après 50-100 epochs, vous verrez :
- Réduction du flou
- Détails plus nets
- Meilleure cohérence avec le texte

#### Étape 4 : Tester la génération 256x256

```bash
# Générer une image 256x256
python generate_cascade.py \
    --prompt "a fluffy white cat with blue eyes" \
    --resolution 256 \
    --num_images 4 \
    --steps 50
```

---

### Phase 2 : Entraîner SR 256→512 (OPTIONNEL)

Une fois que 256x256 fonctionne bien :

```bash
cd src
python train_sr.py --stage 256to512
```

**⚠️ Attention VRAM** : 512x512 est très gourmand
```python
batch_size = 1                    # Réduit au minimum
gradient_accumulation_steps = 16  # Compense
model_channels = 96               # Plus léger
```

**Durée estimée** : 15-20 heures

---

## 🎨 Utilisation

### Génération simple

```bash
python generate_cascade.py \
    --prompt "a cute kitten playing" \
    --resolution 256
```

### Génération avancée

```bash
python generate_cascade.py \
    --prompt "a fluffy persian cat with blue eyes sitting on a red cushion" \
    --num_images 4 \
    --resolution 256 \
    --steps 100 \
    --seed 42 \
    --output_dir my_cats
```

### Génération en Python

```python
from generate_cascade import CascadeGenerator

# Charger les modèles
generator = CascadeGenerator(
    base_model_path='checkpoints_text/best_model.pt',
    sr_64to256_path='checkpoints_sr_64to256/best_model.pt',
    device='cuda'
)

# Générer
images = generator.generate(
    prompt="a black cat sitting on a windowsill",
    num_images=4,
    target_resolution=256,
    num_inference_steps=50
)

# Sauvegarder
for i, img in enumerate(images):
    img.save(f'cat_{i}.png')
```

---

## ⚙️ Configuration détaillée

### SR 64→256 (sr_config.py)

```python
class SRConfig_64to256:
    # Résolutions
    low_res_size = 64
    high_res_size = 256
    scale_factor = 4
    
    # Modèle
    model_channels = 128           # Capacité du modèle
    channel_mult = [1, 2, 3, 4]
    num_res_blocks = 2
    attention_resolutions = [16, 32, 64]  # Multi-scale attention
    num_heads = 8
    
    # Training
    batch_size = 2
    gradient_accumulation_steps = 8
    num_epochs = 200
    learning_rate = 5e-5
    
    # Checkpoints
    checkpoint_dir = "checkpoints_sr_64to256"
    sample_every_n_epochs = 10
    save_checkpoint_every = 25
```

### SR 256→512 (sr_config.py)

```python
class SRConfig_256to512:
    # Résolutions
    low_res_size = 256
    high_res_size = 512
    scale_factor = 2
    
    # Modèle (PLUS LÉGER pour fit en VRAM)
    model_channels = 96            # Réduit
    attention_resolutions = [32, 64]  # Moins d'attention
    num_heads = 6
    
    # Training (TRÈS OPTIMISÉ)
    batch_size = 1                 # Minimum
    gradient_accumulation_steps = 16
    num_epochs = 150
```

---

## 📊 Comparaison des résolutions

| Résolution | VRAM Training | VRAM Inference | Qualité | Temps/Epoch |
|------------|---------------|----------------|---------|-------------|
| 64x64      | ~3 GB        | ~1 GB          | ⭐⭐    | 2 min       |
| 256x256    | ~6 GB        | ~2 GB          | ⭐⭐⭐⭐ | 15 min      |
| 512x512    | ~7.5 GB      | ~4 GB          | ⭐⭐⭐⭐⭐ | 40 min      |

---

## 🔧 Troubleshooting

### Erreur : CUDA out of memory (256x256)

**Solution 1** : Réduire batch size
```python
# Dans sr_config.py SRConfig_64to256
batch_size = 1
gradient_accumulation_steps = 16
```

**Solution 2** : Réduire la taille du modèle
```python
model_channels = 96  # Au lieu de 128
attention_resolutions = [32]  # Moins d'attention
```

### Erreur : CUDA out of memory (512x512)

512x512 est **très gourmand**. Options :
1. Utiliser la config déjà optimisée
2. Réduire `model_channels` à 80
3. Augmenter `empty_cache_every_n_steps` à 5

### Le SR model génère du bruit

**Normal au début !** Le SR apprend progressivement :
- 0-25 epochs : Noise → Formes grossières
- 25-75 epochs : Formes → Détails
- 75-150 epochs : Détails → Haute qualité

**Si après 100 epochs c'est toujours mauvais :**
- Vérifiez que le base model (64x64) fonctionne bien
- Réduisez le learning rate à `3e-5`
- Augmentez `num_epochs` à 300

### Les images SR sont floues

Possible causes :
1. **Pas assez d'epochs** : Continuez l'entraînement
2. **Learning rate trop élevé** : Réduisez à `3e-5`
3. **Dataset trop petit** : Augmentez vos données
4. **Inference steps trop peu** : Utilisez `--steps 100`

### Le modèle ignore le texte

Le SR model doit apprendre à :
1. D'abord upscaler correctement
2. Puis tenir compte du texte

Soyez patient, ça vient après 50-75 epochs.

---

## 📈 Monitoring

### Pendant l'entraînement

```bash
# Voir la loss en temps réel
tail -f training_sr.log | grep "EPOCH"

# VRAM usage
nvidia-smi -l 1
```

### Indicateurs de bonne qualité

**Loss :**
- Epoch 10 : ~0.08-0.10
- Epoch 50 : ~0.04-0.06
- Epoch 100 : ~0.02-0.04
- Epoch 200 : ~0.01-0.02

**Samples visuels :**
- Epoch 10 : Formes visibles
- Epoch 50 : Détails apparaissent
- Epoch 100 : Texture fine
- Epoch 200 : Haute qualité

---

## 🎓 Comprendre l'architecture

### SR Model vs Base Model

**Base Model (64x64)** :
```python
Input: Noise [b, 3, 64, 64]
Conditioning: Text embeddings
Output: Image [b, 3, 64, 64]
```

**SR Model (64→256)** :
```python
Input: Noisy high-res [b, 3, 256, 256]
Conditioning:
    - Low-res image [b, 3, 64, 64] → upsampled → [b, 3, 256, 256]
    - Text embeddings [b, 77, 512]
Output: Denoised high-res [b, 3, 256, 256]
```

### Flux de données

```
Low-res image [64x64]
    ↓
Bilinear upsample → [256x256]
    ↓
Conv → Features [256x256, C]
    ↓
Concatenate with noisy high-res
    ↓
SR UNet (avec cross-attention sur texte)
    ↓
Denoised high-res [256x256]
```

### Pourquoi ça marche ?

1. **Low-res guidance** : Le SR voit la structure globale
2. **Text conditioning** : Affine les détails selon le prompt
3. **Diffusion** : Ajoute progressivement les détails fins

---

## 💡 Conseils Pro

### Pour de meilleurs résultats

1. **Entraîner longtemps** : 200 epochs minimum
2. **Surveiller les samples** : La qualité doit progresser régulièrement
3. **Learning rate** : Commencez à `5e-5`, réduisez si instable
4. **Inference steps** : 50-100 steps pour génération finale

### Optimisations avancées

**Augmentation de données** :
```python
# Dans sr_dataset.py, activé par défaut
augment=True              # Flip horizontal
augment_low_res=True      # Ajout noise léger sur low-res
```

**Dégradation réaliste** :
Le dataset ajoute automatiquement :
- Blur lors du downsampling
- Noise Gaussian léger (30% des images)

Cela rend le SR plus robuste !

---

## 🚀 Prochaines étapes

### Après SR 64→256

1. **Tester sur vos propres prompts**
2. **Comparer 64 vs 256** (qualité)
3. **Fine-tuner** si nécessaire

### Pour aller plus loin

1. **SR 256→512** : Si 256 fonctionne bien
2. **SR 512→1024** : Architecture similaire
3. **Classifier-Free Guidance** : Améliore qualité
4. **Latent Diffusion** : Encore plus efficace

---

## 📚 Ressources

- **DALL-E 2 Paper** : Hierarchical Text-Conditional Image Generation
- **Imagen Paper** : Photorealistic Text-to-Image Diffusion Models
- **Cascade Diffusion** : Architecture multi-résolution

---

## ✅ Checklist

### Avant de commencer
- [ ] Base model 64x64 entraîné et fonctionne
- [ ] Dataset d'images haute résolution disponible
- [ ] Captions pour toutes les images
- [ ] ~20 GB espace disque libre (checkpoints + samples)

### Phase 1 : SR 64→256
- [ ] Lancer `python train_sr.py --stage 64to256`
- [ ] Surveiller la loss (doit descendre)
- [ ] Vérifier les samples tous les 10 epochs
- [ ] Entraîner au moins 150-200 epochs
- [ ] Tester avec `generate_cascade.py`

### Phase 2 : SR 256→512 (optionnel)
- [ ] SR 64→256 fonctionne bien
- [ ] Lancer `python train_sr.py --stage 256to512`
- [ ] Monitoring VRAM (doit rester < 8 GB)
- [ ] Entraîner 150 epochs
- [ ] Tester génération 512x512

---

## 🎉 Résultat Final

Après un entraînement complet, vous pourrez :

```bash
python generate_cascade.py \
    --prompt "a majestic fluffy persian cat with piercing blue eyes" \
    --resolution 256 \
    --num_images 4
```

→ **4 images 256x256 de haute qualité, correspondant au prompt !** ✨

---

**Bon entraînement ! Inch'Allah ça va marcher ! 🚀**
