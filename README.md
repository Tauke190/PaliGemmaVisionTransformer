# PaliGemma: Vision-Language Model Built from Scratch

A complete from-scratch implementation of **PaliGemma**, a state-of-the-art multimodal vision-language model that combines a **Vision Transformer (SigLIP)** for image understanding with a **Gemma language model** for text generation. This implementation demonstrates deep understanding of transformer architectures, attention mechanisms, and multimodal fusion.

## Overview

This project is a **fully hand-crafted implementation** of the PaliGemma architecture without relying on high-level model libraries. Every component—from patch embeddings to rotary position encodings—has been built from the ground up using PyTorch primitives.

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

## Implementation Highlights

### Custom Components Built from Scratch

1. **Patch Embedding via Convolution**
   - Uses Conv2d with kernel_size=patch_size and stride=patch_size
   - Efficiently extracts non-overlapping patches
   - Located in [modeling_siglip.py:48-54](paligemma/modeling_siglip.py#L48-L54)

2. **Rotary Position Embeddings (RoPE)**
   - Implements rotation-based position encoding
   - Better extrapolation for longer sequences
   - Located in [modelling_gemma.py:11-23](paligemma/modelling_gemma.py#L11-L23)

3. **Grouped Query Attention (GQA)**
   - Reduces KV-cache size by sharing key-value heads
   - `repeat_kv` function handles head expansion
   - Located in [modelling_gemma.py:25-45](paligemma/modelling_gemma.py#L25-L45)

4. **KV-Cache Management**
   - Efficient autoregressive generation
   - Layer-wise caching with dynamic updates
   - Located in [modelling_gemma.py:47-76](paligemma/modelling_gemma.py#L47-L76)

5. **RMS Normalization**
   - More stable than LayerNorm for large models
   - Gemma-specific scaling: `(x * w).to(dtype)` instead of `x.to(dtype) * w`
   - Located in [modelling_gemma.py:203-217](paligemma/modelling_gemma.py#L203-L217)

6. **SwiGLU Activation**
   - Gated linear unit: `down(GELU(gate(x)) * up(x))`
   - Better than standard FFN for language modeling
   - Located in [modelling_gemma.py:183-200](paligemma/modelling_gemma.py#L183-L200)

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

## Key Features

### 1. Image Processing Pipeline

[processing_paligemma.py](paligemma/processing_paligemma.py) implements:
- Image resizing (224×224)
- Rescaling to [0, 1]
- Normalization (mean=0.5, std=0.5)
- Channel reordering (HWC → CHW)
- Special token handling (image tokens, loc tokens for bbox, seg tokens for masks)

### 2. Inference Engine

[inference.py](paligemma/inference.py) implements:
- **Top-p (nucleus) sampling**: Sample from top cumulative probability p
- **Temperature control**: Adjusts output randomness
- **Greedy decoding**: Argmax selection for deterministic output
- **KV-cache optimization**: Reuses past key-values for faster generation

### 3. Segmentation Support

[VAEdecoder.py](paligemma/VAEdecoder.py) implements:
- VQ-VAE decoder for segmentation masks
- Converts segmentation tokens (seg001-seg128) to pixel masks
- Bounding box parsing from location tokens (loc0000-loc1023)
- Full-resolution mask reconstruction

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

## Technical Deep Dive

### Attention Mechanism

**Vision (Standard Multi-Head Attention)**:
```python
Q, K, V = x @ W_q, x @ W_k, x @ W_v  # [B, 196, 768]
scores = (Q @ K.T) / √d_k              # [B, 12, 196, 196]
attn = softmax(scores) @ V             # [B, 12, 196, 64]
```

**Language (Grouped Query Attention)**:
```python
Q = x @ W_q  # [B, Seq, 8×256]
K, V = x @ W_k, x @ W_v  # [B, Seq, 1×256]
K, V = repeat_kv(K, 8), repeat_kv(V, 8)  # Expand to 8 heads
Q, K = apply_rotary_emb(Q, K)  # Apply RoPE
scores = (Q @ K.T) / √256 + causal_mask
```

### Embedding Fusion Strategy

The model merges embeddings in this order:
1. Create zero tensor of shape [Batch, Seq, Hidden]
2. Fill text token positions with text embeddings
3. Scatter image embeddings at image token positions
4. Zero out padding positions

This preserves the autoregressive structure while integrating visual information.

## Advanced Features

### 1. Weight Tying
The input embedding matrix and output projection share weights:
```python
model.language_model.lm_head.weight = model.language_model.model.embed_tokens.weight
```
This reduces parameters and improves training.

### 2. Embedding Normalization
Gemma applies a scaling factor to embeddings:
```python
hidden_states = embeddings * √hidden_size
```
This stabilizes training for large vocabularies.

### 3. Efficient Generation
The KV-cache stores past computations:
- **Prefill phase**: Process all tokens, cache all keys/values
- **Generation phase**: Process one token at a time, reuse cache

## Performance Considerations

- **Memory**: Uses float32 by default, can be quantized to float16/bfloat16
- **Speed**: KV-caching reduces generation from O(n²) to O(n)
- **Scalability**: GQA reduces KV-cache size by 8× (1 KV head vs 8 Q heads)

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

**Author**: Vision Transformer from Scratch Implementation
