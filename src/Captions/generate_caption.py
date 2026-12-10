from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import os
from tqdm import tqdm

# Ca télecharger le modèle et le processeur BLIP

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large").to("cuda")

image_folder = "D:\\diffusion_model\\data\\train\\cats_cleaned\\good"
caption_folder = "D:\\diffusion_model\\data\\train\\cats_cleaned\\good_captions"
os.makedirs(caption_folder, exist_ok=True)

for img_name in tqdm(os.listdir(image_folder)):
    if not img_name.lower().endswith(("jpg", "jpeg", "png")):
        continue

    image_path = os.path.join(image_folder, img_name)
    image = Image.open(image_path).convert("RGB")

    inputs = processor(image, return_tensors="pt").to("cuda")
    out = model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)

    # save caption
    base = os.path.splitext(img_name)[0]
    with open(os.path.join(caption_folder, f"{base}.txt"), "w", encoding="utf-8") as f:
        f.write(caption)
