from modelling_gemma import PaliGemmaForCondtionalGeneration, PaliGemmaConfig
from transformers import AutoTokenizer, BitsAndBytesConfig
from safetensors import safe_open
from typing import Tuple
import torch
import json
import glob
import os

def load_hf_model(model_path: str, device: str) -> Tuple[PaliGemmaForCondtionalGeneration, AutoTokenizer]:
    print(f"Loading model from: {model_path}")
    print(f"Target device: {device}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="right")
    assert tokenizer.padding_side == "right", "Tokenizer must pad on the right."

    # Find all safetensors files
    safetensors_files = glob.glob(os.path.join(model_path, "*.safetensors"))
    print(f"Found {len(safetensors_files)} safetensors file(s):")
    for file in safetensors_files:
        print(f" - {file}")

    if not safetensors_files:
        raise FileNotFoundError("No .safetensors files found in the model directory.")
    
 
    # Load weights from safetensors
    tensors = {}
    for safetensors_file in safetensors_files:
        with safe_open(safetensors_file, framework="pt", device=device) as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)

    # Load model config
    config_path = os.path.join(model_path, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"config.json not found in {model_path}")

    with open(config_path, "r") as f:
        config_data = json.load(f)
        config = PaliGemmaConfig(**config_data)

    # Create model and load weights
    model = PaliGemmaForCondtionalGeneration(config)
    missing_keys, unexpected_keys = model.load_state_dict(tensors, strict=False)

    print(f"Missing keys: {missing_keys}")
    print(f"Unexpected keys: {unexpected_keys}")

    # Tie weights if needed
    model.tie_weights()

    # Move to target device
    model = model.to(device)

    print("Model successfully loaded.")
    return model, tokenizer
