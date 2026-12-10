# 🚀 Quick Start - Text-to-Image Diffusion Model

## Installation rapide

```bash
# 1. Installer les nouvelles dépendances
pip install transformers

# Ou installer tout d'un coup
pip install -r requirements_text.txt
```

## 📝 Étape 1 : Préparer les captions

### Option A : Générer automatiquement avec BLIP (recommandé)

```bash
cd src
python create_captions.py
# Choisir l'option 1
```

Cela va :
- Analyser toutes vos images
- Générer des descriptions automatiques
- Créer un fichier `.txt` pour chaque image

### Option B : Créer manuellement

Créez un fichier `.txt` pour chaque image avec le même nom :

```
data/train/cats_cleaned/
├── good/
│   ├── cat001.jpg
│   └── cat002.jpg
└── good_captions/
    ├── cat001.txt  → "a fluffy white cat"
    └── cat002.txt  → "a black cat sitting"
```

### Option C : Captions simples pour tester

```bash
cd src
python create_captions.py
# Choisir l'option 2
# Entrer "a cat"
```

## 🎯 Étape 2 : Entraîner le modèle

### Nouvel entraînement

```bash
cd src
python train.py
```

### Reprendre depuis un checkpoint existant

⚠️ **IMPORTANT** : Si vous avez un ancien modèle SANS conditionnement texte, vous devez recommencer l'entraînement car l'architecture a changé.

Si vous avez déjà un modèle AVEC conditionnement texte :

```python
# Dans train.py, modifier la dernière ligne :
if __name__ == '__main__':
    train(resume_from_checkpoint='checkpoints128_pro/checkpoint_epoch_0100.pt')
```

## 🎨 Étape 3 : Générer des images

```bash
cd src
python generate_text2img.py
```

Ou personnaliser vos prompts :

```python
from generate_text2img import generate_from_text

prompts = [
    "a fluffy white persian cat with blue eyes",
    "a black cat sitting on a windowsill at sunset",
    "an orange tabby cat playing with a red ball",
]

generate_from_text(
    checkpoint_path='checkpoints128_pro/best_model.pt',
    prompts=prompts,
    output_dir="my_generated_images",
    num_samples_per_prompt=4
)
```

## ⚙️ Configuration (optionnel)

Dans `config.py`, ajustez selon vos besoins :

```python
# Taille des images
image_size = 64  # ou 128 si vous avez assez de VRAM

# Conditionnement texte
use_text_conditioning = True

# Modèle CLIP
clip_model_name = "openai/clip-vit-base-patch32"  # Léger
# clip_model_name = "openai/clip-vit-large-patch14"  # Plus puissant

# Batch size (si OOM, réduisez)
batch_size = 4
gradient_accumulation_steps = 4
```

## 📊 Monitoring

Pendant l'entraînement :
- Les **samples** sont générés tous les 30 epochs dans `samples128_pro/`
- Les **checkpoints** sont sauvegardés tous les 50 epochs dans `checkpoints128_pro/`
- Le **meilleur modèle** est sauvegardé automatiquement dans `best_model.pt`

## 🎓 Conseils

### Pour de meilleurs résultats :

1. **Captions de qualité** : 
   - Vérifiez et corrigez les captions générées automatiquement
   - Soyez descriptif mais concis
   - Exemple : "a fluffy orange tabby cat with green eyes"

2. **Diversité** :
   - Variez les descriptions pour la même race de chat
   - Incluez différents angles, positions, couleurs

3. **Patience** :
   - Le modèle commence par apprendre à générer des images
   - Puis il apprend à suivre les prompts (après 50-100 epochs)
   - Attendez au moins 150-200 epochs pour voir des résultats satisfaisants

4. **VRAM** :
   - Si "CUDA out of memory" → réduisez `batch_size` à 2
   - Augmentez `gradient_accumulation_steps` pour compenser

## 🐛 Troubleshooting

### Erreur : ModuleNotFoundError: No module named 'transformers'
```bash
pip install transformers
```

### Erreur : CUDA out of memory
```python
# Dans config.py
batch_size = 2
gradient_accumulation_steps = 8
```

### Les captions ne sont pas trouvées
Vérifiez :
```python
# Dans config.py
data_captions_dir = "../data/train/cats_cleaned/good_captions"
```

Et que les fichiers `.txt` existent avec les bons noms.

### Le modèle ignore le texte
C'est **normal** au début ! Le conditionnement texte prend du temps :
- 0-50 epochs : Apprend à générer des images
- 50-100 epochs : Commence à tenir compte du texte
- 100+ epochs : Suit de mieux en mieux les prompts

Soyez patient ! 🕐

## 📚 Documentation complète

Voir [TEXT_CONDITIONING_README.md](../TEXT_CONDITIONING_README.md) pour tous les détails.

## ✅ Checklist

- [ ] `transformers` installé
- [ ] Captions créées pour toutes les images
- [ ] `config.py` configuré (surtout `data_captions_dir`)
- [ ] Entraînement lancé
- [ ] Génération testée

## 🎉 Résultat attendu

Après un entraînement complet, vous pourrez :

```python
prompt = "a fluffy white persian cat with blue eyes sitting on a red cushion"
generate_from_text(checkpoint, [prompt], ...)
```

→ **Le modèle génère une image correspondant au prompt !** 🎨✨

---

**Bon entraînement !**
