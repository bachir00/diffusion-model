"""
Script pour générer automatiquement des captions pour vos images
Utilise CLIP Interrogator ou BLIP pour créer des descriptions
"""

import os
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch
from tqdm import tqdm


def generate_captions_with_blip(
    images_dir,
    captions_dir,
    model_name="Salesforce/blip-image-captioning-base",
    device=None
):
    """
    Génère automatiquement des captions pour toutes les images d'un dossier
    
    Args:
        images_dir: dossier contenant les images
        captions_dir: dossier où sauvegarder les captions (.txt)
        model_name: modèle BLIP à utiliser
        device: cuda ou cpu
    """
    
    # Setup
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"[DEVICE] {device}")
    print(f"[LOADING] BLIP model: {model_name}")
    
    # Load BLIP
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name).to(device)
    model.eval()
    
    # Create output directory
    os.makedirs(captions_dir, exist_ok=True)
    
    # Get all images
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    image_files = [
        f for f in os.listdir(images_dir) 
        if f.lower().endswith(image_extensions)
    ]
    
    print(f"\n[INFO] Trouvé {len(image_files)} images")
    print(f"[INFO] Génération des captions...\n")
    
    # Generate captions
    for img_filename in tqdm(image_files, desc="Generating captions"):
        img_path = os.path.join(images_dir, img_filename)
        
        try:
            # Load image
            image = Image.open(img_path).convert('RGB')
            
            # Generate caption
            with torch.no_grad():
                inputs = processor(image, return_tensors="pt").to(device)
                outputs = model.generate(**inputs, max_length=50)
                caption = processor.decode(outputs[0], skip_special_tokens=True)
            
            # Save caption
            caption_filename = os.path.splitext(img_filename)[0] + '.txt'
            caption_path = os.path.join(captions_dir, caption_filename)
            
            with open(caption_path, 'w', encoding='utf-8') as f:
                f.write(caption)
            
        except Exception as e:
            print(f"\n[ERROR] Erreur pour {img_filename}: {e}")
            continue
    
    print(f"\n[DONE] Captions générées dans: {captions_dir}")
    print(f"[INFO] Vérifiez les captions et modifiez-les si nécessaire !")


def enhance_captions_with_prefix(captions_dir, prefix="a cat, "):
    """
    Ajoute un préfixe à toutes les captions (ex: "a cat, fluffy white fur")
    Utile pour spécialiser le modèle sur un type d'objet
    
    Args:
        captions_dir: dossier contenant les captions
        prefix: texte à ajouter au début de chaque caption
    """
    
    caption_files = [f for f in os.listdir(captions_dir) if f.endswith('.txt')]
    
    print(f"\n[INFO] Ajout du préfixe '{prefix}' à {len(caption_files)} captions")
    
    for caption_file in tqdm(caption_files, desc="Enhancing captions"):
        caption_path = os.path.join(captions_dir, caption_file)
        
        try:
            # Read original caption
            with open(caption_path, 'r', encoding='utf-8') as f:
                original_caption = f.read().strip()
            
            # Add prefix if not already present
            if not original_caption.startswith(prefix):
                enhanced_caption = prefix + original_caption
                
                # Save enhanced caption
                with open(caption_path, 'w', encoding='utf-8') as f:
                    f.write(enhanced_caption)
        
        except Exception as e:
            print(f"\n[ERROR] Erreur pour {caption_file}: {e}")
            continue
    
    print(f"[DONE] Captions enrichies !")


def create_simple_captions(images_dir, captions_dir, template="a cat"):
    """
    Crée des captions simples identiques pour toutes les images
    Utile pour tester rapidement
    
    Args:
        images_dir: dossier contenant les images
        captions_dir: dossier où sauvegarder les captions
        template: texte de la caption
    """
    
    # Create output directory
    os.makedirs(captions_dir, exist_ok=True)
    
    # Get all images
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    image_files = [
        f for f in os.listdir(images_dir) 
        if f.lower().endswith(image_extensions)
    ]
    
    print(f"\n[INFO] Création de {len(image_files)} captions simples")
    
    for img_filename in tqdm(image_files, desc="Creating captions"):
        caption_filename = os.path.splitext(img_filename)[0] + '.txt'
        caption_path = os.path.join(captions_dir, caption_filename)
        
        with open(caption_path, 'w', encoding='utf-8') as f:
            f.write(template)
    
    print(f"[DONE] Captions créées dans: {captions_dir}")


if __name__ == '__main__':
    # Configuration
    images_dir = "../data/train/cats_cleaned/good"
    captions_dir = "../data/train/cats_cleaned/good_captions"
    
    print("="*80)
    print("GÉNÉRATION DE CAPTIONS")
    print("="*80)
    print("\nChoisissez une option:")
    print("1. Générer des captions automatiques avec BLIP (recommandé)")
    print("2. Créer des captions simples identiques (pour tester)")
    print("3. Enrichir des captions existantes avec un préfixe")
    
    choice = input("\nVotre choix (1/2/3): ").strip()
    
    if choice == "1":
        print("\n[INFO] Génération avec BLIP...")
        print("[INFO] Installation requise: pip install transformers")
        generate_captions_with_blip(
            images_dir=images_dir,
            captions_dir=captions_dir
        )
        
        # Optionnel : enrichir avec un préfixe
        add_prefix = input("\nVoulez-vous ajouter un préfixe 'a cat, ' ? (y/n): ").strip().lower()
        if add_prefix == 'y':
            enhance_captions_with_prefix(captions_dir, prefix="a cat, ")
    
    elif choice == "2":
        template = input("\nTexte de la caption (ex: 'a cat'): ").strip()
        if not template:
            template = "a cat"
        create_simple_captions(
            images_dir=images_dir,
            captions_dir=captions_dir,
            template=template
        )
    
    elif choice == "3":
        if not os.path.exists(captions_dir):
            print(f"\n[ERROR] Le dossier {captions_dir} n'existe pas !")
        else:
            prefix = input("\nPréfixe à ajouter (ex: 'a cat, '): ").strip()
            if prefix:
                enhance_captions_with_prefix(captions_dir, prefix=prefix)
    
    else:
        print("\n[ERROR] Choix invalide !")
    
    print("\n" + "="*80)
    print("TERMINÉ")
    print("="*80)
    print("\nProchaines étapes:")
    print("1. Vérifiez les captions générées")
    print("2. Modifiez manuellement celles qui sont incorrectes")
    print("3. Lancez l'entraînement avec: python src/train.py")
