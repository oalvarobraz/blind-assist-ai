import torch
from torchvision import transforms
from PIL import Image
import argparse
import matplotlib.pyplot as plt

from model import CaptionModel
from transformers import CLIPTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_checkpoint(checkpoint_path, vocab_size, device):
    print(f"Carregando modelo de: {checkpoint_path}")
    model = CaptionModel(vocab_size=vocab_size)
    
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    
    model.to(device)
    model.eval()
    return model

def generate_caption(model, image_path, tokenizer, max_length=50):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        return f"Erro ao abrir imagem: {e}"

    img_tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    start_token = tokenizer.bos_token_id
    end_token = tokenizer.eos_token_id
    
    generated_ids = [start_token]
    
    with torch.no_grad():

        for _ in range(max_length):
            caption_input = torch.tensor([generated_ids]).to(DEVICE)
            
            output = model(img_tensor, caption_input)
            
            last_token_logits = output[0, -1, :] 
            
            predicted_id = torch.argmax(last_token_logits).item()
            
            if predicted_id == end_token:
                break
                
            generated_ids.append(predicted_id)
            
    caption = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return caption, image

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True, help='Caminho da imagem para teste')
    parser.add_argument('--model_path', type=str, required=True, help='Caminho do .pth')
    args = parser.parse_args()

    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    
    model = load_checkpoint(args.model_path, tokenizer.vocab_size, DEVICE)
    
    # Gera
    print("Analisando imagem...")
    caption, img = generate_caption(model, args.image, tokenizer)
    
    print("-" * 30)
    print(f"IMAGEM: {args.image}")
    print(f"DESCRIÇÃO: {caption}")
    print("-" * 30)
    
    plt.imshow(img)
    plt.title(caption)
    plt.show()

if __name__ == "__main__":
    main()