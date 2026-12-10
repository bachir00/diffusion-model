# Diffusion Model avec Conditionnement Texte (Text-to-Image)

## 🎯 Nouveautés

Votre modèle de diffusion supporte maintenant le **conditionnement texte** ! Vous pouvez désormais :
- ✅ Entraîner le modèle avec des paires (image, caption)
- ✅ Générer des images à partir de prompts textuels
- ✅ Contrôler précisément ce qui est généré via du texte

## 🏗️ Architecture

Le système utilise :
1. **CLIP** (OpenAI) pour encoder les prompts textuels en embeddings
2. **Cross-Attention** dans le UNet pour fusionner texte et image
3. **DDPM** modifié pour accepter le contexte texte

### Modifications apportées

#### 1. `model.py` - Cross-Attention
- Ajout de la classe `CrossAttentionBlock` pour le conditionnement texte
- Intégration des cross-attention après chaque self-attention
- Le UNet accepte maintenant `context` (embeddings texte) en plus de l'image

#### 2. `diffusion.py` - Propagation du contexte
- `forward()` accepte le paramètre `context`
- `sample()` accepte le paramètre `context`
- `p_mean_variance()` accepte le paramètre `context`

#### 3. `dataset.py` - Chargement des captions
- Le `CatDataset` charge maintenant les captions depuis `captions_dir`
- Format attendu : `image.jpg` → `image.txt` (même nom, extension .txt)
- Retourne `(image, caption)` au lieu de juste `image`

#### 4. `train.py` - Encodage du texte
- Import de `transformers` pour CLIP
- Chargement automatique du text encoder CLIP
- Encodage des captions à chaque batch
- Passage du contexte texte au modèle

#### 5. `config.py` - Paramètres texte
```python
use_text_conditioning = True      # Active le conditionnement
clip_model_name = "openai/clip-vit-base-patch32"
context_dim = 512                 # Dimension CLIP
sample_prompts = [...]            # Prompts pour sampling
```

## 📦 Dépendances supplémentaires

Vous devez installer `transformers` pour CLIP :

```bash
pip install transformers
```

## 🚀 Utilisation

### 1. Préparer vos données

Structure requise :
```
data/train/cats_cleaned/
├── good/                    # Images
│   ├── cat_001.jpg
│   ├── cat_002.jpg
│   └── ...
└── good_captions/           # Captions (même nom + .txt)
    ├── cat_001.txt
    ├── cat_002.txt
    └── ...
```

Exemple de caption (`cat_001.txt`) :
```
a fluffy white cat with blue eyes
```

### 2. Entraînement

**Option A : Nouvel entraînement**
```python
# Dans train.py, à la fin :
if __name__ == '__main__':
    train()
```

**Option B : Reprendre un checkpoint existant**
```python
# Le modèle chargera les anciens poids mais ajoutera les couches cross-attention
if __name__ == '__main__':
    train(resume_from_checkpoint='checkpoints128_pro/checkpoint_epoch_0233.pt')
```

⚠️ **Important** : Les anciens checkpoints sans cross-attention ne sont pas directement compatibles. Vous devez recommencer l'entraînement ou faire du fine-tuning.

Lancer l'entraînement :
```bash
python src/train.py
```

### 3. Génération d'images (Text-to-Image)

Utilisez le nouveau script `generate_text2img.py` :

```python
from generate_text2img import generate_from_text

prompts = [
    "a fluffy white cat with blue eyes",
    "a black cat sitting on a windowsill",
    "an orange tabby cat playing with a toy"
]

generate_from_text(
    checkpoint_path='checkpoints128_pro/best_model.pt',
    prompts=prompts,
    output_dir="generated_text2img",
    num_samples_per_prompt=4
)
```

Ou en ligne de commande :
```bash
python src/generate_text2img.py
```

## ⚙️ Configuration

Dans `config.py`, vous pouvez ajuster :

```python
# Activer/désactiver le conditionnement texte
use_text_conditioning = True

# Modèle CLIP (options)
clip_model_name = "openai/clip-vit-base-patch32"  # Plus léger, rapide
# clip_model_name = "openai/clip-vit-large-patch14"  # Plus puissant, mais plus lourd

# Dimension des embeddings
context_dim = 512  # 512 pour base, 768 pour large

# Prompts pour les échantillons pendant l'entraînement
sample_prompts = [
    "a cute cat",
    "a fluffy kitten",
    # ... ajoutez vos propres prompts
]
```

## 🧪 Mode sans conditionnement (rétrocompatibilité)

Si vous voulez désactiver le conditionnement texte et revenir au modèle non-conditionnel :

```python
# Dans config.py
use_text_conditioning = False
```

Le modèle fonctionnera alors comme avant, sans utiliser les captions.

## 📊 Architecture du modèle

```
Input Image [b, 3, H, W]
    ↓
Conv Input
    ↓
[Downsampling Blocks]
    ResBlock → Self-Attention → Cross-Attention (TEXTE)
    ↓
[Middle Blocks]
    ResBlock → Self-Attention → Cross-Attention (TEXTE) → ResBlock
    ↓
[Upsampling Blocks]
    ResBlock → Self-Attention → Cross-Attention (TEXTE)
    ↓
Output [b, 3, H, W]
```

### Flux du conditionnement texte

```
Text Prompt: "a fluffy cat"
    ↓
CLIP Tokenizer → [tokens]
    ↓
CLIP Text Encoder → [b, 77, 512] embeddings
    ↓
Cross-Attention Blocks
    Q (from image) attends to K,V (from text)
    ↓
Conditioned features
```

## 🎨 Exemples de prompts

Voici des exemples de prompts efficaces :

**Descriptifs simples :**
- "a cat"
- "a fluffy kitten"
- "a black cat"

**Avec attributs :**
- "a white cat with blue eyes"
- "a tabby cat with orange stripes"
- "a persian cat with long fur"

**Avec actions :**
- "a cat playing with a toy"
- "a cat sleeping peacefully"
- "a cat sitting on a windowsill"

**Avec style :**
- "a cute kitten"
- "an elegant cat"
- "a playful calico cat"

## 🔧 Troubleshooting

### Erreur "CUDA out of memory"
Si vous avez des problèmes de VRAM :
```python
# Dans config.py
batch_size = 2  # Réduire le batch size
gradient_accumulation_steps = 8  # Augmenter pour compenser
```

### Captions non trouvées
Vérifiez que :
- Le dossier `data_captions_dir` existe
- Les fichiers `.txt` ont exactement le même nom que les images
- L'encodage est UTF-8

### Le modèle ignore le texte
C'est normal au début ! Le modèle apprend progressivement à :
1. D'abord générer des images cohérentes (comme avant)
2. Puis à tenir compte du texte (après ~50-100 epochs)

Soyez patient, le conditionnement texte nécessite plus d'entraînement.

## 📈 Monitoring

Pendant l'entraînement, surveillez :
- **Loss** : doit descendre progressivement
- **Samples** : les images doivent progressivement correspondre aux prompts
- **VRAM** : doit rester sous votre limite (8GB pour RTX 4070)

## 🎓 Comprendre le code

### Cross-Attention expliqué

```python
# Self-Attention (avant)
Q, K, V = all from image
attention = softmax(Q @ K^T) @ V

# Cross-Attention (nouveau)
Q = from image features
K, V = from text embeddings
attention = softmax(Q @ K^T) @ V
# → Les features image "regardent" le texte
```

### CLIP Text Encoder

```python
# Encode text to embeddings
tokenizer = CLIPTokenizer.from_pretrained(...)
text_encoder = CLIPTextModel.from_pretrained(...)

tokens = tokenizer(prompt, ...)
embeddings = text_encoder(**tokens).last_hidden_state
# → [batch, 77, 512] embeddings
```

## 🚀 Prochaines étapes

Pour améliorer encore le modèle :

1. **Classifier-Free Guidance** : améliore la qualité des générations
2. **Plus de données** : ajoutez plus de paires (image, caption)
3. **Fine-tuning** : ajustez les prompts selon vos besoins
4. **Augmentation** : variez les captions pour la même image

## 📚 Références

- [CLIP Paper](https://arxiv.org/abs/2103.00020) - OpenAI
- [Stable Diffusion](https://stability.ai/stable-diffusion) - Architecture similaire
- [Attention is All You Need](https://arxiv.org/abs/1706.03762) - Transformers

---

**Bon entraînement ! 🎉**

Si vous avez des questions, consultez les commentaires dans le code ou créez une issue.
