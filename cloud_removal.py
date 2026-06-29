"""
cloud_removal.py
Three levels of cloud removal:
  1. detect_clouds()       -> find cloud pixels
  2. cloud_free_composite()-> merge many images into one clear image
  3. CloudInpaintNet       -> deep learning to 'paint over' clouds
"""

import numpy as np
import torch
import torch.nn as nn


# ---------- LEVEL 1: Simple cloud detection ----------
def detect_clouds(blue, red, green, brightness_thresh=0.45):
    """
    Clouds are bright and white (high in all visible bands).
    Returns a mask: True = cloud pixel.
    """
    brightness = (blue + red + green) / 3.0
    # Clouds are bright AND not very colorful (white-ish)
    whiteness = 1 - (np.abs(red - green) + np.abs(green - blue))
    clouds = (brightness > brightness_thresh) & (whiteness > 0.7)
    return clouds


# ---------- LEVEL 2: Cloud-free composite ----------
def cloud_free_composite(image_stack, cloud_masks):
    """
    Given several images of the SAME place taken on different days,
    build ONE clear image by picking only cloud-free pixels.

    image_stack : list of arrays, shape (H, W, bands)
    cloud_masks : list of bool arrays (True = cloud)
    """
    stack = np.array(image_stack, dtype=float)        # (N, H, W, B)
    masks = np.array(cloud_masks)                     # (N, H, W)

    # Hide cloudy pixels by setting them to NaN
    masks_b = np.repeat(masks[..., None], stack.shape[-1], axis=-1)
    stack[masks_b] = np.nan

    # Take the median of all clear views (ignores NaN clouds)
    composite = np.nanmedian(stack, axis=0)
    # If a pixel was cloudy in ALL images, fill with overall median
    composite = np.where(np.isnan(composite),
                         np.nanmedian(stack), composite)
    return composite


# ---------- LEVEL 3: Deep learning cloud inpainting ----------
class CloudInpaintNet(nn.Module):
    """
    A small U-Net style network that fills in cloud-covered areas.
    Input : cloudy image + cloud mask
    Output: reconstructed clear image
    """
    def __init__(self, in_channels=4, out_channels=3):
        super().__init__()
        # in_channels = 3 image bands + 1 cloud mask = 4
        self.enc1 = self._block(in_channels, 32)
        self.enc2 = self._block(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = self._block(64, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = self._block(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = self._block(64, 32)
        self.final = nn.Conv2d(32, out_channels, 1)

    def _block(self, i, o):
        return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.final(d1))   # output 0..1 image


def remove_clouds_dl(model, cloudy_image, cloud_mask, device='cpu'):
    """
    Use the trained inpainting network to fill clouds.
    cloudy_image: (H, W, 3), cloud_mask: (H, W)
    """
    model.eval()
    img = torch.tensor(cloudy_image, dtype=torch.float32).permute(2, 0, 1)
    mask = torch.tensor(cloud_mask, dtype=torch.float32).unsqueeze(0)
    x = torch.cat([img, mask], dim=0).unsqueeze(0).to(device)  # (1,4,H,W)
    with torch.no_grad():
        out = model(x)[0].permute(1, 2, 0).cpu().numpy()
    # Keep original clear pixels, only replace cloudy ones
    result = cloudy_image.copy()
    result[cloud_mask > 0.5] = out[cloud_mask > 0.5]
    return result


if __name__ == "__main__":
    # Quick demo of cloud detection + composite
    rng = np.random.default_rng(0)
    imgs, masks = [], []
    for _ in range(5):
        img = rng.uniform(0.2, 0.5, (64, 64, 3))
        cloud = rng.random((64, 64)) > 0.8       # random clouds
        img[cloud] = 0.9                          # make clouds bright
        imgs.append(img)
        masks.append(detect_clouds(img[..., 0], img[..., 1], img[..., 2]))
    clear = cloud_free_composite(imgs, masks)
    print("✅ Built cloud-free composite, shape:", clear.shape)