import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from transformers import CLIPTokenizer


class BlindDataset(Dataset):
    def __init__(self, root_dir, transform=None, tokenizer_name="openai/clip-vit-base-patch32", max_length=77):
        self.root_dir = root_dir
        self.transform = transform
        self.max_length = max_length
        
        self.tokenizer = CLIPTokenizer.from_pretrained(tokenizer_name)

        imgs_path = []
        captions_path = []

        images_dir = os.path.join(root_dir, 'images')
        text_dir = os.path.join(root_dir, 'text', 'celeba-caption') 

        if not os.path.exists(images_dir) or not os.path.exists(text_dir):
            raise RuntimeError(f"Diretórios não encontrados: {images_dir} ou {text_dir}")

        image_files = sorted(os.listdir(images_dir))

        for img_name in image_files:
            if not img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                continue

            full_img_path = os.path.join(images_dir, img_name)
            
            base_name = os.path.splitext(img_name)[0]
            txt_name = base_name + '.txt'
            full_txt_path = os.path.join(text_dir, txt_name)

            if os.path.exists(full_txt_path):
                imgs_path.append(full_img_path)
                captions_path.append(full_txt_path)
        
        self.dataframe = pd.DataFrame({
            'img_path': imgs_path,
            'caption_path': captions_path
        })
        
        print(f"Total de pares encontrados: {len(self.dataframe)}")

    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        
        try:
            image = Image.open(row['img_path']).convert('RGB')
        except Exception as e:
            print(f"Erro ao carregar imagem: {row['img_path']}")
            image = Image.new('RGB', (224, 224))

        if self.transform:
            image = self.transform(image)

        with open(row['caption_path'], 'r', encoding='utf-8') as f:
            description_text = f.read().strip()

        encoded = self.tokenizer(
            description_text,
            padding='max_length',
            max_length=self.max_length,
            truncation=True,
            return_tensors='pt'
        )

        input_ids = encoded['input_ids'].squeeze(0)
        attention_mask = encoded['attention_mask'].squeeze(0)

        return {
            'image': image,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'raw_text': description_text
        }