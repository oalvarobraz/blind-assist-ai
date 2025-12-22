import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import os

from dataset import BlindDataset
from model import CaptionModel
from transformers import CLIPTokenizer
from torchvision import transforms


BATCH_SIZE = 16
LEARNING_RATE = 1e-4
EPOCHS = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    loop = tqdm(dataloader, total=len(dataloader), leave=True)
    
    for batch in loop:
        images = batch['image'].to(device)
        captions = batch['input_ids'].to(device)
        
        captions_input = captions[:, :-1] 
        captions_target = captions[:, 1:] 
        
        optimizer.zero_grad()
        
        outputs = model(images, captions_input) 
        loss = criterion(
            outputs.reshape(-1, outputs.shape[-1]), 
            captions_target.reshape(-1)
        )
        
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        loop.set_description(f"Loss: {loss.item():.4f}")
        
    return total_loss / len(dataloader)

def main():
    parser = argparse.ArgumentParser(description='Treinamento Blind Assist AI')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', 
                        help='Diretório para salvar os checkpoints')
    parser.add_argument('--epochs', type=int, default=10, help='Número de épocas')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Iniciando treinamento no dispositivo: {DEVICE}")
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = BlindDataset(root_dir='./data/raw/MM-CELEBA-HQ/', transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    
    pad_token_id = dataset.tokenizer.pad_token_id
    vocab_size = dataset.tokenizer.vocab_size
    
    print(f"Vocabulário: {vocab_size} palavras | PAD ID: {pad_token_id}")
    model = CaptionModel(vocab_size=vocab_size).to(DEVICE)
    
    criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        avg_loss = train_one_epoch(model, dataloader, criterion, optimizer, DEVICE)
        print(f"Média da Loss na Época {epoch+1}: {avg_loss:.4f}")
        
        # Salvar checkpoint a cada época
        save_path = os.path.join(args.save_dir, f"model_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), save_path)
        print("Checkpoint salvo!")

if __name__ == "__main__":
    main()