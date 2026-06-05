import os
from PIL import Image
from torchvision import transforms
import torch
import pdb
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from deeplab import DeeplabV3

deeplab = DeeplabV3()

input_dir = "./TE-deepcrack"
output_dir = "./epbest-out"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Define a transform to normalize the image
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

for img_name in os.listdir(input_dir):
    if img_name.lower().endswith(('.bmp', '.dib', '.png', '.jpg', '.jpeg', '.pbm', '.pgm', '.ppm', '.tif', '.tiff')):
        image_path = os.path.join(input_dir, img_name)
        image = Image.open(image_path)

        # Apply the transform to the image
        input_tensor = transform(image).unsqueeze(0)

        # Forward pass to get the feature maps
        with torch.no_grad():
            features = deeplab.backbone[0](input_tensor)

        # Assuming features is a list of feature maps, you can choose the one you want to visualize
        heatmap = features[0][0].cpu().numpy()

        # Visualize the heatmap
        plt.figure(figsize=(6, 6))
        sns.heatmap(heatmap, cmap="viridis", cbar=False)
        plt.title("Feature Map Heatmap")
        plt.show()
