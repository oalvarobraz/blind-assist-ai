import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import argparse
from gtts import gTTS
import os

from model import CaptionModel
from transformers import CLIPTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_checkpoint(checkpoint_path, vocab_size, device):
    model = CaptionModel(vocab_size=vocab_size)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

def beam_search(model, image_path, tokenizer, beam_width=3, max_length=50):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        return f"Erro: {e}"
        
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    start_token = tokenizer.bos_token_id
    end_token = tokenizer.eos_token_id
    
    k_candidates = [(0.0, [start_token])]
    
    for _ in range(max_length):
        all_candidates = []
        
        for score, seq in k_candidates:
            if seq[-1] == end_token:
                all_candidates.append((score, seq))
                continue
            
            caption_input = torch.tensor([seq]).to(DEVICE)
            
            with torch.no_grad():
                output = model(img_tensor, caption_input)
                logits = output[0, -1, :]
                probs = F.log_softmax(logits, dim=0)
            
            topk_probs, topk_ids = torch.topk(probs, beam_width)
            
            for i in range(beam_width):
                token = topk_ids[i].item()
                prob = topk_probs[i].item()
                
                repetition_penalty = 0
                if token in seq:
                    repetition_penalty = -2.0
                
                new_score = score + prob + repetition_penalty
                new_seq = seq + [token]
                all_candidates.append((new_score, new_seq))
        
        ordered = sorted(all_candidates, key=lambda x: x[0], reverse=True)
        k_candidates = ordered[:beam_width]
        
        if k_candidates[0][1][-1] == end_token:
            break

    best_seq = k_candidates[0][1]
    
    caption = tokenizer.decode(best_seq, skip_special_tokens=True)
    return caption, image

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--beam_width', type=int, default=3, help='Largura do feixe (3-5 é ideal)')
    args = parser.parse_args()

    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    model = load_checkpoint(args.model_path, tokenizer.vocab_size, DEVICE)
    
    print(f"Analisando com Beam Search (k={args.beam_width})...")
    caption, _ = beam_search(model, args.image, tokenizer, beam_width=args.beam_width)
    
    print("-" * 30)
    print(f"DESCRIÇÃO: {caption}")
    print("-" * 30)

    tts = gTTS(text=caption, lang='en')
    tts.save("descricao_audio.mp3")
    print("🔊 Áudio salvo em: descricao_audio.mp3")

if __name__ == "__main__":
    main()