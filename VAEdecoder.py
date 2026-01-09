import functools
import jax
import jax.numpy as jnp
import numpy as np
import flax.linen as nn
from PIL import Image
import re
import os

# --- Configuration ---
_MODEL_PATH = 'vae-oid.npz'
IMAGE_SIZE = (406, 612) # The dimensions of your original image

# --- The exact token string you provided ---
text_output = "<loc0086><loc0279><loc1023><loc0957> <seg037><seg009><seg074><seg028><seg123><seg005><seg098><seg090><seg072><seg122><seg029><seg042><seg083><seg055><seg098><seg061>"
# --- VQ-VAE Decoder Implementation (Adapted from paligemma-hf) ---
# (This part remains the same as before)
def _get_params(checkpoint):
    def transp(kernel):
        return np.transpose(kernel, (2, 3, 1, 0))
    def conv(name):
        return {'bias': checkpoint[name + '.bias'], 'kernel': transp(checkpoint[name + '.weight'])}
    def resblock(name):
        return {'Conv_0': conv(name + '.0'), 'Conv_1': conv(name + '.2'), 'Conv_2': conv(name + '.4')}
    return {
        '_embeddings': checkpoint['_vq_vae._embedding'], 'Conv_0': conv('decoder.0'),
        'ResBlock_0': resblock('decoder.2.net'), 'ResBlock_1': resblock('decoder.3.net'),
        'ConvTranspose_0': conv('decoder.4'), 'ConvTranspose_1': conv('decoder.6'),
        'ConvTranspose_2': conv('decoder.8'), 'ConvTranspose_3': conv('decoder.10'),
        'Conv_1': conv('decoder.12'),
    }

def _quantized_values_from_codebook_indices(codebook_indices, embeddings):
    batch_size, num_tokens = codebook_indices.shape
    assert num_tokens == 16
    encodings = jnp.take(embeddings, codebook_indices.reshape((-1)), axis=0)
    embedding_dim = embeddings.shape[1]
    encodings = encodings.reshape((batch_size, 4, 4, embedding_dim))
    return encodings

@functools.cache
def get_mask_reconstructor():
    class ResBlock(nn.Module):
        features: int
        @nn.compact
        def __call__(self, x):
            original_x = x
            x = nn.Conv(features=self.features, kernel_size=(3, 3), padding=1)(x)
            x = nn.relu(x)
            x = nn.Conv(features=self.features, kernel_size=(3, 3), padding=1)(x)
            x = nn.relu(x)
            x = nn.Conv(features=self.features, kernel_size=(1, 1), padding=0)(x)
            return x + original_x

    class Decoder(nn.Module):
        @nn.compact
        def __call__(self, x):
            num_res_blocks, dim, num_upsample_layers = 2, 128, 4
            x = nn.Conv(features=dim, kernel_size=(1, 1), padding=0)(x)
            x = nn.relu(x)
            for _ in range(num_res_blocks):
                x = ResBlock(features=dim)(x)
            for _ in range(num_upsample_layers):
                x = nn.ConvTranspose(
                    features=dim, kernel_size=(4, 4), strides=(2, 2), padding=2, transpose_kernel=True
                )(x)
                x = nn.relu(x)
                dim //= 2
            x = nn.Conv(features=1, kernel_size=(1, 1), padding=0)(x)
            return x

    if not os.path.exists(_MODEL_PATH):
        raise FileNotFoundError(f"Error: The VAE weights file '{_MODEL_PATH}' was not found.")

    with open(_MODEL_PATH, 'rb') as f:
        params = _get_params(dict(np.load(f)))

    def reconstruct_masks(codebook_indices):
        quantized = _quantized_values_from_codebook_indices(codebook_indices, params['_embeddings'])
        return Decoder().apply({'params': params}, quantized)

    return jax.jit(reconstruct_masks, backend='cpu')


# --- Main Execution ---
if __name__ == '__main__':
    # 1. Parse BOTH location and segmentation tokens
    loc_tokens = re.findall(r'<loc(\d{4})>', text_output)
    seg_tokens = re.findall(r'<seg(\d{3})>', text_output)

    if len(loc_tokens) != 4 or len(seg_tokens) != 16:
        raise ValueError("Invalid token string format.")

    # Convert segmentation tokens to indices
    segmentation_indices = np.array([int(t) for t in seg_tokens], dtype=np.int32).reshape(1, -1)

    # 2. Get the reconstruction function and decode the 64x64 mask
    reconstruct_fn = get_mask_reconstructor()
    generated_mask_64x64_jax = reconstruct_fn(segmentation_indices)

    # 3. Post-process the 64x64 mask
    mask_64x64 = np.array(generated_mask_64x64_jax.squeeze())
    mask_64x64_rescaled = np.clip(mask_64x64 * 0.5 + 0.5, 0, 1)

    # 4. Calculate bounding box coordinates for the 224x224 image
    height, width = IMAGE_SIZE
    y_min, x_min, y_max, x_max = [int(val) / 1024 for val in loc_tokens]
    
    # Convert normalized coordinates to absolute pixel values
    abs_y_min, abs_x_min, abs_y_max, abs_x_max = map(
        round, (y_min * height, x_min * width, y_max * height, x_max * width)
    )
    
    print("--- Bounding Box Calculation ---")
    print(f"Target Image Size: {IMAGE_SIZE}")
    print(f"Pixel Coordinates (Ymin, Xmin, Ymax, Xmax): ({abs_y_min}, {abs_x_min}, {abs_y_max}, {abs_x_max})\n")

    # 5. Create the final full-resolution mask
    print("--- Final Mask Assembly ---")
    # Create a blank (black) canvas of the original image size
    final_mask_array = np.zeros(IMAGE_SIZE, dtype=np.uint8)

    # Convert the 64x64 numpy mask to a PIL Image to resize it
    mask_image_64x64 = Image.fromarray((mask_64x64_rescaled * 255).astype('uint8'))

    # Calculate the size of the bounding box
    box_width = abs_x_max - abs_x_min
    box_height = abs_y_max - abs_y_min

    if box_width > 0 and box_height > 0:
        # Resize the 64x64 mask to fit the bounding box
        resized_mask = mask_image_64x64.resize((box_width, box_height))
        print(f"Resized 64x64 mask to ({box_width}, {box_height})")
        
        # Paste the resized mask onto the blank canvas at the correct location
        final_mask_image = Image.fromarray(final_mask_array)
        final_mask_image.paste(resized_mask, (abs_x_min, abs_y_min))
        print(f"Pasted resized mask at top-left corner: ({abs_x_min}, {abs_y_min})")

        # Convert back to numpy array for final result
        final_mask_array = np.array(final_mask_image)
    else:
        print("Warning: Bounding box has zero width or height. Returning empty mask.")
        final_mask_image = Image.fromarray(final_mask_array)
        
    # 6. Save and show the final image
    output_filename = "final_224x224_segmentation_mask.png"
    final_mask_image.save(output_filename)
    
    print(f"\n✅ Success! The final {final_mask_image.size} mask has been saved as '{output_filename}'")
    final_mask_image.show()