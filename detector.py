"""
detector.py
Core deforestation detection using NDVI change analysis.
Works with simulated data OR real satellite bands.
"""

import numpy as np
import matplotlib.pyplot as plt


def calculate_ndvi(nir_band, red_band):
    """
    Calculate NDVI (vegetation health index).
    NDVI = (NIR - RED) / (NIR + RED)
    Returns values from -1 (no vegetation) to +1 (dense forest).
    """
    nir = nir_band.astype(float)
    red = red_band.astype(float)
    # Add tiny number to avoid dividing by zero
    ndvi = (nir - red) / (nir + red + 1e-10)
    return ndvi


def detect_deforestation(ndvi_old, ndvi_new, threshold=0.3):
    """
    Compare two NDVI maps and find where forest was lost.

    threshold = how much NDVI must drop to count as deforestation.
    Returns a boolean mask: True = deforested pixel.
    """
    ndvi_change = ndvi_old - ndvi_new  # positive = lost greenery

    # Forest loss = was green before (high NDVI) AND dropped a lot
    deforested = (ndvi_old > 0.4) & (ndvi_change > threshold)
    return deforested, ndvi_change


def calculate_area_lost(deforested_mask, pixel_size_meters=10):
    """
    Count deforested pixels and convert to hectares.
    Sentinel-2 = 10m per pixel. 1 hectare = 10,000 m².
    """
    num_pixels = np.sum(deforested_mask)
    area_m2 = num_pixels * (pixel_size_meters ** 2)
    area_hectares = area_m2 / 10000
    return area_hectares


# ---------- SIMULATED DATA (so you can test without satellites) ----------
def generate_fake_forest(size=200, deforest=False, seed=42):
    """
    Create a fake satellite image (RED and NIR bands) of a forest.
    If deforest=True, it removes trees in some patches.
    """
    rng = np.random.default_rng(seed)

    # Healthy forest: high NIR, low RED
    nir = rng.uniform(0.6, 0.9, (size, size))
    red = rng.uniform(0.1, 0.3, (size, size))

    if deforest:
        # Cut down trees in a few rectangular patches
        nir[40:90, 50:120] = rng.uniform(0.2, 0.35, (50, 70))   # cleared land
        red[40:90, 50:120] = rng.uniform(0.4, 0.6, (50, 70))

        nir[130:170, 30:80] = rng.uniform(0.2, 0.35, (40, 50))
        red[130:170, 30:80] = rng.uniform(0.4, 0.6, (40, 50))

    return red, nir


def run_demo():
    """Full pipeline on simulated data."""
    # Year 1 - healthy forest
    red_old, nir_old = generate_fake_forest(deforest=False, seed=1)
    # Year 2 - some trees cut
    red_new, nir_new = generate_fake_forest(deforest=True, seed=1)

    ndvi_old = calculate_ndvi(nir_old, red_old)
    ndvi_new = calculate_ndvi(nir_new, red_new)

    deforested, change = detect_deforestation(ndvi_old, ndvi_new)
    area = calculate_area_lost(deforested)

    print(f"🌳 Area of forest lost: {area:.2f} hectares")

    # Visualize results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(ndvi_old, cmap='Greens', vmin=-1, vmax=1)
    axes[0].set_title("NDVI - Year 1 (Before)")
    axes[1].imshow(ndvi_new, cmap='Greens', vmin=-1, vmax=1)
    axes[1].set_title("NDVI - Year 2 (After)")
    axes[2].imshow(deforested, cmap='Reds')
    axes[2].set_title(f"Deforestation Detected\n{area:.1f} hectares lost")
    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig("deforestation_result.png", dpi=120)
    plt.show()
    return deforested


if __name__ == "__main__":
    run_demo()