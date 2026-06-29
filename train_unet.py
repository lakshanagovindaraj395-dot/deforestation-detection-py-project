"""
train_unet.py
Trains the U-Net on (before, after) image pairs to detect deforestation.
Uses SIMULATED data so you can run it immediately with no dataset.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from unet_model import UNet


# ---------- Fake training data generator ----------
def make_sample(size=128, seed=None):
    """
    Make one training example:
      X = 8 channels (4 'before' bands + 4 'after' bands)
      Y = 1 channel ground-truth deforestation mask
    """
    rng = np.random.default_rng(seed)

    # 'Before' = healthy forest (4 bands)
    before = rng.uniform(0.5, 0.8, (4, size, size)).astype(np.float32)
    after = before.copy()
    mask = np.zeros((1, size, size), dtype=np.float32)

    # Randomly cut down 1-3 forest patches
    for _ in range(rng.integers(1, 4)):
        h = rng.integers(15, 40); w = rng.integers(15, 40)
        y = rng.integers(0, size - h); x = rng.integers(0, size - w)
        after[:, y:y+h, x:x+w] = rng.uniform(0.1, 0.3, (4, h, w))
        mask[0, y:y+h, x:x+w] = 1.0   # mark as deforested

    X = np.concatenate([before, after], axis=0)  # (8, H, W)
    return X, mask


class ForestDataset(Dataset):
    def __init__(self, n_samples=200):
        self.n = n_samples

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        X, Y = make_sample(seed=idx)
        return torch.tensor(X), torch.tensor(Y)


def train(epochs=5, batch_size=8, lr=1e-3):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Training on: {device}")

    model = UNet(in_channels=8, out_channels=1).to(device)
    loader = DataLoader(ForestDataset(200), batch_size=batch_size, shuffle=True)

    loss_fn = nn.BCELoss()  # binary: deforested vs not
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total = 0
        for X, Y in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}"):
            X, Y = X.to(device), Y.to(device)
            pred = model(X)
            loss = loss_fn(pred, Y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"  Avg loss: {total/len(loader):.4f}")

    torch.save(model.state_dict(), "unet_deforestation.pth")
    print("✅ Model saved to unet_deforestation.pth")
    return model


if __name__ == "__main__":
    train(epochs=5)