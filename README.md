# 👁️ Blind Assist AI: Neural Image Captioning & Text-to-Speech

> **Status:** Completed ✅  
> **Architecture:** CNN (ResNet50) + Transformer Decoder  
> **Inference:** Beam Search (k=5) + Text-to-Speech  
> **Application:** Assistive Technology for the Visually Impaired

**Blind Assist AI** is a Machine Learning Engineering solution focused on **accessibility**. The system uses Deep Learning to "see" the world through images and convert them into **descriptive audio** for people with visual impairments.

Unlike basic implementations, this project implements an **Encoder-Decoder architecture from scratch**, connecting a ResNet (Vision) to a Transformer (Language) through **Cross-Attention** mechanisms, and finishing with a robust inference pipeline that avoids repetition and synthesizes speech.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-Native-yellow?style=for-the-badge)
![Accessibility](https://img.shields.io/badge/Accessibility-AI-green?style=for-the-badge)

---

## 🗂️ Project Structure

```text
blind-assist-ai/
│
├── checkpoints/         # Trained model weights (.pth)
│
├── data/
│   └── raw/             # Datasets
│
├── src/
│   ├── dataset.py       # Custom Dataset (CLIP Tokenization + Padding)
│   ├── model.py         # CaptionModel (ResNet + Transformer)
│   ├── train.py         # Training loop
│   └── predict.py       # Inference (Beam Search + TTS)
│
├── requirements.txt     # Dependencies
│
└── README.md           # This file
```

---

## 🛠️ Technologies Used

### 🔹 Deep Learning

- **PyTorch:** Main Deep Learning framework
- **Torchvision:** Pre-trained ResNet50
- **Transformers (Native):** Native implementation of the Transformer Decoder

### 🔹 Language Processing

- **CLIP Tokenizer:** Vocabulary of ~49k tokens
- **Beam Search:** Beam search algorithm
- **Repetition Penalty:** Custom penalty

### 🔹 Text-to-Speech

- **gTTS (Google Text-to-Speech):** Speech synthesis
- **pydub:** Audio manipulation

### 🔹 Visualization & Analysis

- **Matplotlib:** Visualizations
- **Pillow:** Image processing
- **NumPy:** Numerical operations

---

## 🧠 About the Project

### 🔹 Motivation

Visual impairment affects millions of people worldwide. This project demonstrates how **Deep Learning** can create assistive technologies that provide greater **autonomy and independence**, allowing people with visual impairments to "see" through audio descriptions.

### 🔹 Social Application

**Use Cases:**
- 🏠 **Home navigation:** Identifying objects and people
- 📸 **Social media:** Describing photos of friends and family
- 🛒 **Shopping:** Identifying products and packaging
- 🚶 **Mobility:** Describing environments and obstacles
- 📚 **Education:** Making visual content accessible

**Impact:**
- ✅ Increases autonomy and independence
- ✅ Reduces accessibility barriers
- ✅ Promotes digital inclusion
- ✅ Improves quality of life

---

## 🏗️ Model Architecture

The system follows the **Encoder-Decoder with Cross-Attention** paradigm:

```
┌─────────────────────────────────────────────────────────────┐
│                     INPUT IMAGE (224x224x3)                 │
└───────────────────────────┬─────────────────────────────────┘
                            │
                ┌───────────▼───────────┐
                │   VISUAL ENCODER      │
                │   (ResNet50)          │
                │   Pretrained ImageNet │
                └───────────┬───────────┘
                            │
                  [2048 x 7 x 7 features]
                            │
                ┌───────────▼───────────┐
                │   Feature Projection  │
                │   2048 → 512          │
                └───────────┬───────────┘
                            │
                     [49 x 512 tokens]
                            │
                            ├─────────────┐
                            │             │
                ┌───────────▼─────┐   ┌──▼──────────────┐
                │  TRANSFORMER    │   │  Cross-Attention│
                │  DECODER        │◄──┤  Mechanism      │
                │  (Autoregressive)│   └─────────────────┘
                └───────────┬─────┘
                            │
                   [Generated Caption]
                            │
                ┌───────────▼───────────┐
                │   BEAM SEARCH         │
                │   (k=5 paths)         │
                └───────────┬───────────┘
                            │
                ┌───────────▼───────────┐
                │   TEXT-TO-SPEECH      │
                │   (gTTS)              │
                └───────────┬───────────┘
                            │
                      🔊 Audio Output
```

---

## 🔍 Detailed Components

### 🔹 1. Visual Encoder (The Eye)

**Backbone: ResNet50**
- Pre-trained on ImageNet (1.4M images)
- Feature extraction without the final linear layer
- Output: `(Batch, 2048, 7, 7)` feature maps

**Feature Projection:**
```python
# Flatten spatial features: (B, 2048, 7, 7) → (B, 49, 2048)
features = features.flatten(2).permute(0, 2, 1)

# Project to the Transformer dimension
features = linear_projection(features)  # (B, 49, 512)
```

**Why preserve spatial information?**
- Each of the 49 tokens represents a 32x32 region of the original image
- The Transformer can "focus" on specific regions via attention

---

### 🔹 2. Textual Decoder (The Brain)

**Tokenization:**
- **Tokenizer:** CLIP (Contrastive Language-Image Pre-training)
- **Vocabulary:** ~49,000 tokens
- **Special tokens:** `<SOS>` (Start), `<EOS>` (End), `<PAD>`

**Native Transformer:**
```python
decoder_layer = nn.TransformerDecoderLayer(
    d_model=512,
    nhead=8,
    dim_feedforward=2048,
    dropout=0.1
)
decoder = nn.TransformerDecoder(decoder_layer, num_layers=6)
```

**Cross-Attention Mechanism:**
- For each generated word, the decoder "looks" at specific regions of the image
- Attention weights indicate which region was relevant for each word
- Example: "blond" → focuses on the hair region

---

### 🔹 3. Advanced Inference Pipeline

**Beam Search (k=5):**

Instead of choosing only the most likely next word (Greedy Decoding), Beam Search explores **5 paths simultaneously**:

```
Iteration 1:  <SOS> → [this, a, the, woman, man]

Iteration 2:  this → [person, man, woman, girl, boy]
             a → [woman, man, person, girl, boy]
             ... (keeps the 5 best)

Iteration N:  Final score of each complete sequence
             Selects the best one
```

**Advantages:**
- ✅ Globally more coherent sentences
- ✅ Avoids the "short-sighted" choices of greedy decoding
- ✅ Better text quality

**Text-to-Speech (TTS):**

```python
from gtts import gTTS

tts = gTTS(text=caption, lang='en', slow=False)
tts.save('descricao_audio.mp3')
```

---

## 📊 Dataset

**CelebA (Celebrity Faces)**
- 200k images of celebrity faces
- Facial attributes as labels
- Adapted for description generation

### 🔹 Pre-processing

**Images:**
```python
transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```

**Text:**
- Tokenization with the CLIP Tokenizer
- Dynamic padding up to max_length
- Target shifting (teacher forcing during training)

---

## 🎯 Training

### 🔹 Loss Function

**Cross-Entropy Loss** with padding masking:

```python
loss = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)
```

### 🔹 Optimization

**Implemented Techniques:**
- ✅ **Adam Optimizer:** lr=1e-4
- ✅ **Gradient Clipping:** Prevents exploding gradients (max_norm=5)
- ✅ **Teacher Forcing:** During training, uses the ground truth as input
- ✅ **Learning Rate Scheduling:** ReduceLROnPlateau
- ✅ **Early Stopping:** Patience of 5 epochs

---

## 📈 Results

### 🔹 Prediction Examples

<table>
<tr>
<th>Input Image</th>
<th>Generated Description (Beam Search k=5)</th>
<th>Audio Output</th>
</tr>
<tr>
<td><img src="./assets/example1.jpeg" width="200"></td>
<td><code>"this person has arched eyebrows... she has blond hair, pointy nose... she is young and smiling."</code></td>
<td>🔊 <code>descricao_audio.mp3</code> generated automatically</td>
</tr>
<tr>
<td><img src="./assets/example2.jpeg" width="200"></td>
<td><code>"this woman has high cheekbones , and wavy hair . she wears lipstick . she is smiling . the person has big nose , bangs , brown hair..."</code></td>
<td>🔊 <code>descricao_audio.mp3</code> generated automatically</td>
</tr>
</table>

### 🔹 Model Capabilities

The model is able to capture:

- ✅ **Physical details:** Hair color, nose shape, eyebrows
- ✅ **Expressions:** Smiling, serious, thoughtful
- ✅ **Accessories:** Glasses, hats, earrings
- ✅ **Makeup:** Lipstick, eyeshadow, eyeliner
- ✅ **Age and gender:** Young, adult, man, woman

---

## ⚙️ How to Run

### 1️⃣ Clone the repository

```bash
git clone https://github.com/oalvarobraz/blind-assist-ai.git
cd blind-assist-ai
```

### 2️⃣ Install the dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Download the dataset (optional)

To train from scratch:

```bash
https://www.kaggle.com/datasets/kashyapkvh/mm-celeba-hq-dataset
```

### 4️⃣ Train the model (optional)

```bash
python src/train.py --epochs 10 --save_dir ./checkpoints
```

**Training arguments:**
```bash
python src/train.py \
  --epochs 20 \
  --save_dir ./checkpoints
```

### 5️⃣ Run inference (Generate description + audio)

```bash
python src/predict.py \
  --image "caminho/para/imagem.jpg" \
  --model_path "checkpoints/model_epoch_10.pth" \
  --beam_width 5
```

**The script will:**
1. ✅ Process the image
2. ✅ Print the caption in the terminal
3. ✅ Save `descricao_audio.mp3` in the project root

---

## 🎛️ Command-Line Arguments

### Train Script

| Argument | Description | Default |
|-----------|-----------|--------|
| `--epochs` | Number of epochs | `10` |
| `--save_dir` | Directory to save checkpoints | `./checkpoints` |

### Predict Script

| Argument | Description | Default |
|-----------|-----------|--------|
| `--image` | Path to the image | - |
| `--model_path` | Path to the checkpoint | `checkpoints/best.pth` |
| `--beam_width` | Beam search width | `5` |

---

## 📦 Main Dependencies

```text
# Deep Learning
torch>=2.0.0
torchvision>=0.15.0

# NLP
transformers>=4.30.0
clip>=1.0

# Text-to-Speech
gtts>=2.3.0
pydub>=0.25.0

# Image Processing
pillow>=10.0.0
opencv-python>=4.8.0

# Utilities
numpy>=1.24.0
tqdm>=4.66.0

# Visualization
matplotlib>=3.7.0
```

---

## 🚀 Roadmap: Next Steps

### 🔹 1. Mobile App (React Native)

- Interface for real-time photo capture
- Accessibility button to trigger the description
- Integration with the smartphone camera
- Offline mode with an optimized model

### 🔹 2. Attention Maps Visualization

- Visualize where the model "focused" to generate each word
- Heatmaps overlaid on the original image
- Model interpretability analysis

### 🔹 3. Multilingual Support

- Automatic translation of the description into PT-BR
- Speech synthesis in Portuguese
- Multilingual tokenizer (mBERT)

### 🔹 4. Object Detection + Captioning

- Hybrid pipeline: YOLO → Detect objects → Describe the scene
- More structured descriptions (list of objects + spatial relationships)
- Example: "On the left there is a chair, in the center a table..."

### 🔹 5. Fine-Tuning with RLHF

- Reinforcement Learning from Human Feedback
- Users rate the quality of the descriptions
- The model learns human preferences

---

## ✅ Key Takeaways

- **Encoder-Decoder Architecture:** Complete multimodal implementation (vision + language)
- **Cross-Attention:** Mechanism that lets the decoder "focus" on image regions
- **Beam Search:** More sophisticated inference than greedy decoding
- **Teacher Forcing:** Essential technique for training autoregressive models
- **Gradient Clipping:** Crucial for stability in Transformers
- **Assistive Technology:** Practical application of AI for positive social impact

---

## 🎯 Conclusion

**Blind Assist AI** successfully demonstrates the application of **multimodal Deep Learning** to build **assistive technology**, bridging computer vision and natural language processing.

**Achievements:**
- ✅ Complete Encoder-Decoder architecture implemented from scratch
- ✅ Beam Search for high-quality text generation
- ✅ End-to-end pipeline: Image → Text → Audio
- ✅ Attention mechanisms for interpretability

**Social Impact:**
- 🌍 Potential to improve the lives of millions of people with visual impairments
- 🤝 Accessible and scalable assistive technology
- 📱 Foundation for mobile accessibility apps

This project demonstrates how **Deep Learning** can be used to solve real **accessibility and inclusion** problems, with the potential for significant social impact.

---

## 📌 Author

**Álvaro Braz**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alvaro-braz-cunha)

Project developed for **study, research and professional portfolio purposes in Deep Learning, Multimodality and Assistive Technology**.

---

## 🙏 Acknowledgments

- **OpenAI CLIP:** For the tokenizer and multimodal embeddings
- **PyTorch Team:** An exceptional framework
- **gTTS:** Accessible speech synthesis
- **Accessibility Community:** For feedback on real needs
- **Vaswani et al. (2017):** Original paper "Attention is All You Need"

---

## 📚 References

1. Vaswani, A., et al. (2017). Attention is All You Need. NeurIPS.
2. Xu, K., et al. (2015). Show, Attend and Tell: Neural Image Caption Generation with Visual Attention. ICML.
3. Anderson, P., et al. (2018). Bottom-Up and Top-Down Attention for Image Captioning. CVPR.
4. Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. ICML.

---

## ⚠️ Important Notice

This project was developed for **educational and research** purposes. For production use as real assistive technology, the following would be required:

- ✅ Extensive validation with visually impaired users
- ✅ Accessibility certification
- ✅ Robustness testing under different conditions
- ✅ Privacy and security considerations
- ✅ Optimization for mobile devices
