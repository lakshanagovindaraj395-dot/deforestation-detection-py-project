"""
unet_model.py
A full U-Net for deforestation segmentation.
Input : satellite image bands (before + after stacked)
Output: probability map (1 = deforested, 0 = forest)
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two conv layers + ReLU — the basic building block of U-Net."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """
    Classic U-Net.
    in_channels = number of input bands.
      Example: 4 bands 'before' + 4 bands 'after' = 8 channels.
    out_channels = 1 (deforestation probability).
    """
    def __init__(self, in_channels=8, out_channels=1, features=(32, 64, 128, 256)):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)

        # Encoder (downsampling path - left side of U)
        c = in_channels
        for f in features:
            self.downs.append(DoubleConv(c, f))
            c = f

        # Bottleneck (bottom of U)
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder (upsampling path - right side of U)
        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f * 2, f, 2, stride=2))
            self.ups.append(DoubleConv(f * 2, f))

        self.final = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skips = []
        # Go down
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]  # reverse for matching

        # Go up (with skip connections - the bridges of the U)
        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x)                  # upsample
            skip = skips[i // 2]
            # Handle size mismatch
            if x.shape != skip.shape:
                x = nn.functional.interpolate(x, size=skip.shape[2:])
            x = torch.cat([skip, x], dim=1)     # skip connection
            x = self.ups[i + 1](x)              # double conv

        return torch.sigmoid(self.final(x))     # 0..1 probability


if __name__ == "__main__":
    model = UNet(in_channels=8, out_channels=1)
    dummy = torch.randn(1, 8, 128, 128)   # batch=1, 8 bands, 128x128
    out = model(dummy)
    print("✅ U-Net output shape:", out.shape)  # should be (1,1,128,128)
    params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {params:,}")