# PaliGemma: Vision-Language Model Built from Scratch

A complete from-scratch implementation of **PaliGemma**, a state-of-the-art multimodal vision-language model that combines a **Vision Transformer (SigLIP)** for image understanding with a **Gemma language model** for text generation. 

## Overview

This project is a **implementation** of the PaliGemma architecture without relying on high-level model libraries. Every component—from patch embeddings to rotary position encodings—has been built from the ground up using PyTorch primitives.

### What is PaliGemma?

PaliGemma is a multimodal model that:
- Processes images using a Vision Transformer (SigLIP encoder)
- Converts visual features into a language model's embedding space
- Generates natural language descriptions, answers questions, or performs segmentation tasks
- Supports advanced capabilities like object detection and semantic segmentation

## Architecture

The implementation consists of three major components:

### 1. Vision Encoder: SigLIP Vision Transformer

**Built from scratch** in [modeling_siglip.py](paligemma/modeling_siglip.py)

The vision encoder processes images through a transformer architecture:

```
Input Image (224×224×3)
    ↓
Patch Embedding (Conv2d: 16×16 patches → 196 tokens of dim 768)
    ↓
Position Embeddings (Learnable)
    ↓
12× Transformer Encoder Layers
    ├─ Multi-Head Self-Attention (12 heads)
    ├─ Layer Normalization
    ├─ MLP (768 → 3072 → 768)
    └─ Residual Connections
    ↓
Post-Layer Normalization
    ↓
Image Embeddings [Batch, 196, 768]
```

**Key Components:**
- **SiglipVisionEmbeddings**: Converts images to patch embeddings using Conv2d with 16×16 kernel
- **SiglipAttention**: Multi-head self-attention with scaled dot-product attention
- **SiglipMLP**: Feed-forward network with GELU activation
- **SiglipLayerEncoder**: Complete encoder block with pre-normalization and residual connections

### 2. Language Decoder: Gemma

**Built from scratch** in [modelling_gemma.py](paligemma/modelling_gemma.py)

A decoder-only transformer with advanced features:

```
Input Tokens
    ↓
Token Embeddings
    ↓
Normalized Embeddings (×√hidden_size)
    ↓
N× Decoder Layers
    ├─ RMS Normalization
    ├─ Grouped Query Attention (GQA)
    │   ├─ Rotary Position Embeddings (RoPE)
    │   └─ KV-Cache for efficient generation
    ├─ RMS Normalization
    └─ Gated MLP (SwiGLU)
    ↓
Final RMS Normalization
    ↓
Language Model Head → Logits [Batch, Seq, Vocab]
```

**Key Components:**
- **GemmaAttention**: Implements Grouped Query Attention (GQA) for efficient inference
- **GemmaRotaryEmbedding**: Rotary Position Embeddings (RoPE) for better position encoding
- **GemmaRMSNorm**: Root Mean Square Layer Normalization for training stability
- **GemmaMLP**: Gated MLP with SwiGLU activation (gate_proj × up_proj)
- **KVCache**: Efficient key-value caching for autoregressive generation

### 3. Multimodal Fusion: PaliGemma

**Built from scratch** in [modelling_gemma.py](paligemma/modelling_gemma.py)

The fusion layer connects vision and language:

```
Image → Vision Encoder → [Batch, 196, 768]
                              ↓
                    Multimodal Projector
                              ↓
                    [Batch, 196, 2048]
                              ↓
Text Tokens → Token Embeddings ──→ Merge with Image Features
                              ↓
                    [<img> × 196][BOS][text tokens][\\n]
                              ↓
                    Gemma Language Model
                              ↓
                    Generated Text Output
```

**Key Features:**
- **PaliGemmaMultiModalProjector**: Linear projection from vision (768) to language space (2048)
- **Embedding Merging**: Sophisticated token merging that handles image placeholders, text, and padding
- **Attention Mask Generation**: Custom causal masking for prefill and generation phases
- **Position ID Management**: Dynamic position tracking for KV-cache during autoregressive decoding

## File Structure

```
visionTransformer/
└── paligemma/
    ├── modeling_siglip.py          # Vision Transformer (SigLIP) implementation
    ├── modelling_gemma.py          # Gemma language model + PaliGemma fusion
    ├── processing_paligemma.py     # Image preprocessing and tokenization
    ├── inference.py                # Inference engine with top-p sampling
    ├── utils.py                    # Model loading utilities (SafeTensors)
    ├── VAEdecoder.py              # VAE decoder for segmentation masks
    ├── mask.py                     # Segmentation mask utilities
    └── paligemma3bmodel/          # Model weights directory
        ├── config.json
        ├── model.safetensors.*
        └── tokenizer files
```

## Usage

### Installation

```bash
pip install torch transformers safetensors pillow fire
```

### Running Inference

```bash
python paligemma/inference.py \
  --model_path="paligemma/paligemma3bmodel" \
  --prompt="Describe this image" \
  --image_file_path="path/to/image.jpg" \
  --max_tokens_to_generate=100 \
  --temperature=0.8 \
  --top_p=0.9 \
  --do_sample=False
```

### Programmatic Usage

```python
from PIL import Image
from processing_paligemma import PaliGemmaProcessor
from modelling_gemma import PaliGemmaForCondtionalGeneration, KVCache
from utils import load_hf_model

# Load model
model, tokenizer = load_hf_model("paligemma/paligemma3bmodel", device="cuda")
processor = PaliGemmaProcessor(tokenizer, num_image_tokens=196, image_size=224)

# Prepare inputs
image = Image.open("image.jpg")
inputs = processor(text=["What is in this image?"], images=[image])

# Generate
with torch.no_grad():
    outputs = model(
        input_ids=inputs["input_ids"].to("cuda"),
        pixel_values=inputs["pixel_values"].to("cuda"),
        attention_mask=inputs["attention_mask"].to("cuda"),
        kv_cache=KVCache()
    )
    logits = outputs["logits"]
```
## Model Specifications

### Vision Encoder (SigLIP)
- **Architecture**: Vision Transformer
- **Layers**: 12 encoder blocks
- **Hidden size**: 768
- **Attention heads**: 12
- **Intermediate size**: 3072
- **Image size**: 224×224
- **Patch size**: 16×16
- **Number of patches**: 196

### Language Model (Gemma)
- **Architecture**: Decoder-only Transformer
- **Layers**: Configurable (typically 18-28)
- **Hidden size**: 2048
- **Attention heads**: 8 (query) + 1 (key-value) via GQA
- **Head dimension**: 256
- **Intermediate size**: 16384
- **Vocabulary size**: 257,152 (includes special tokens)
- **Max position embeddings**: 8192

### Special Tokens
- `<image>`: Placeholder for image patches (256000)
- `<loc0000>`-`<loc1023>`: Bounding box coordinates (1024 tokens)
- `<seg000>`-`<seg127>`: Segmentation indices (128 tokens)


## Acknowledgments

This implementation is inspired by the original PaliGemma paper and the Hugging Face Transformers library, but **every component has been reimplemented from scratch** to demonstrate a comprehensive understanding of:
- Vision Transformer architectures
- Modern language model techniques (RoPE, GQA, RMSNorm)
- Multimodal fusion strategies
- Efficient inference optimization

## References

- **PaliGemma**: [Hugging Face Model Card](https://huggingface.co/google/paligemma-3b-pt-224)
- **SigLIP**: Sigmoid Loss for Language Image Pre-training
- **Gemma**: Google's open language model family
- **RoPE**: Rotary Position Embeddings (Su et al., 2021)
- **GQA**: Grouped Query Attention (Ainslie et al., 2023)

## License

This is an educational implementation. Please refer to the original model licenses for commercial use.

---
**Built with**: PyTorch, NumPy, Pillow, Transformers (tokenizer only), SafeTensors
