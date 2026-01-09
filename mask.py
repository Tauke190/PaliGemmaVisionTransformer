import numpy as np

# Example: segmentation_map from PaliGemma (output from the model)
# Shape: (224, 224), values: 0-255
segmentation_map = ...  # this must come from the model output

# Target segments you want to include in the mask
target_segments = [
    60, 78, 112, 109, 75, 48, 15, 62, 49,
    125, 14, 55, 97, 2, 41, 69
]

# Create binary mask
binary_mask = np.isin(segmentation_map, target_segments).astype(np.uint8)

# (Optional) Visualize
import matplotlib.pyplot as plt
plt.imshow(binary_mask, cmap='gray')
plt.title("Binary Mask from PaliGemma Segments")
plt.axis('off')
plt.show()
