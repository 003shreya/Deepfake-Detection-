import numpy as np
import os

# Create blazeface folder if it doesn't exist
if not os.path.exists('blazeface'):
    os.makedirs('blazeface')

# Create simple dummy anchors
anchors = np.array([
    [0.5, 0.5, 1.0, 1.0],
    [0.3, 0.3, 0.8, 0.8],
    [0.7, 0.7, 0.9, 0.9],
    [0.2, 0.8, 0.7, 0.7],
    [0.8, 0.2, 0.7, 0.7]
], dtype=np.float32)

# Save to file
np.save('blazeface/anchors.npy', anchors)
print("Anchors file created successfully!")