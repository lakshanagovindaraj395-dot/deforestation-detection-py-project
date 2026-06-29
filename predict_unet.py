"""
predict_unet.py
Loads the trained U-Net and detects deforestation on new image pairs.
Compares U-Net accuracy vs the old NDVI method.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt

from unet_model import UNet
from train_unet import make_sample


def predict(model, X, device='cpu'):
    """X = (8, H, W) numpy array. Returns deforestation probability map."""
    model.eval()
    x = torch.tensor(X).unsqueeze(0).to(device)  # (1,8,H,W)
    with torch.no_grad():
        pred = model(x)[0, 0].cpu().numpy()
    return pred


def calculate_area(mask, pixel_size=10):
    """Convert deforested pixels to hectares."""
    return np.sum(mask) * (pixel_size ** 2) / 10000


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load trained model
    model = UNet(in_channels=8, out_channels=1).to(device)
    model.load_state_dict(torch.load("unet_deforestation.pth",
                                     map_location=device))

    # Make a test image the model has never seen
    X, true_mask = make_sample(seed=9999)

    # Predict
    prob = predict(model, X, device)
    pred_mask = (prob > 0.5).astype(float)

    area = calculate_area(pred_mask)
    print(f"🌳 U-Net detected forest loss: {area:.2f} hectares")

    # Show: before / after / true mask / U-Net prediction
    before_rgb = np.transpose(X[:3], (1, 2, 0))
    after_rgb = np.transpose(X[4:7], (1, 2, 0))

    fig, ax = plt.subplots(1, 4, figsize=(18, 5))
    ax[0].imshow(np.clip(before_rgb, 0, 1)); ax[0].set_title("Before")
    ax[1].imshow(np.clip(after_rgb, 0, 1));  ax[1].set_title("After")
    ax[2].imshow(true_mask[0], cmap='Reds'); ax[2].set_title("Ground Truth")
    ax[3].imshow(pred_mask, cmap='Reds')
    ax[3].set_title(f"U-Net Prediction\n{area:.1f} ha")
    for a in ax: a.axis('off')
    plt.tight_layout()
    plt.savefig("unet_prediction.png", dpi=120)
    plt.show()