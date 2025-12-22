import torch
import torch.nn as nn
import timm


class CaptionModel(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, num_layers=4, vocab_size=49408, max_len=77):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.max_len = max_len

        self.encoder = timm.create_model('resnet50', pretrained=True, num_classes=0, global_pool='')
        
        self.visual_projection = nn.Conv2d(2048, embed_dim, kernel_size=1)

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        self.pos_encoding = nn.Parameter(torch.randn(max_len, embed_dim))
        
        decoder_layer = nn.TransformerDecoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        self.fc_out = nn.Linear(embed_dim, vocab_size)
        
        self.dropout = nn.Dropout(0.1)

    def generate_square_subsequent_mask(self, sz, device):
        mask = (torch.triu(torch.ones((sz, sz), device=device)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, images, captions):
        features = self.encoder(images)  # Shape: [Batch, 2048, 7, 7]
        
        # Projetar para dimensão do Transformer (2048 -> 512)
        features = self.visual_projection(features) # Shape: [Batch, 512, 7, 7]
        
        features = features.flatten(2) # Shape: [Batch, 512, 49]
        
        memory = features.permute(0, 2, 1) # Shape: [Batch, 49, 512]
        
        batch_size, seq_len = captions.size()
        
        # Embeddings de Palavras
        embeddings = self.embedding(captions)
        embeddings = embeddings + self.pos_encoding[:seq_len, :]
        
        tgt = self.dropout(embeddings)
        
        tgt_mask = self.generate_square_subsequent_mask(seq_len, images.device)
        
        output = self.decoder(tgt=tgt, memory=memory, tgt_mask=tgt_mask) 
        
        output = self.fc_out(output)

        return output


if __name__ == "__main__":
    model = CaptionModel()
    
    dummy_img = torch.randn(2, 3, 224, 224) # Batch de 2 imagens
    dummy_cap = torch.randint(0, 1000, (2, 77)) # Batch de 2 legendas (indices)
    
    output = model(dummy_img, dummy_cap)
    
    print("Shape de Entrada Imagem:", dummy_img.shape)
    print("Shape de Saída:", output.shape) 
    # Esperado: [2, 77, 49408] -> [Batch, Seq_Len, Vocab_Size]