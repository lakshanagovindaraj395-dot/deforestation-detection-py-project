"""
risk_zones.py
Predicts high-risk future deforestation zones using machine learning.
Logic: cutting usually happens near roads, rivers, and past damage.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt


def build_features(deforested_mask, road_mask, river_mask):
    """
    Create features for each pixel:
    - distance to nearest road
    - distance to nearest river
    - distance to past deforestation
    """
    dist_road = distance_transform_edt(~road_mask)
    dist_river = distance_transform_edt(~river_mask)
    dist_past = distance_transform_edt(~deforested_mask)

    features = np.stack([
        dist_road.ravel(),
        dist_river.ravel(),
        dist_past.ravel()
    ], axis=1)
    return features, (dist_road, dist_river, dist_past)


def predict_risk(deforested_mask, road_mask, river_mask):
    """
    Train a simple model and produce a risk heatmap (0=low, 1=high).
    """
    features, _ = build_features(deforested_mask, road_mask, river_mask)

    # Labels: pixels that WERE deforested = high-risk examples
    labels = deforested_mask.ravel().astype(int)

    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(features, labels)

    # Probability of being a "risk" pixel
    risk = model.predict_proba(features)[:, 1]
    risk_map = risk.reshape(deforested_mask.shape)
    return risk_map


def make_fake_infrastructure(size=200):
    """Create fake roads and rivers for the demo."""
    road = np.zeros((size, size), dtype=bool)
    road[:, 100] = True          # vertical road
    road[100, :] = True          # horizontal road

    river = np.zeros((size, size), dtype=bool)
    for i in range(size):
        river[i, min(size - 1, 20 + i // 3)] = True  # diagonal river
    return road, river


if __name__ == "__main__":
    from detector import (generate_fake_forest, calculate_ndvi,
                          detect_deforestation)

    red_old, nir_old = generate_fake_forest(deforest=False, seed=1)
    red_new, nir_new = generate_fake_forest(deforest=True, seed=1)
    deforested, _ = detect_deforestation(
        calculate_ndvi(nir_old, red_old),
        calculate_ndvi(nir_new, red_new)
    )

    road, river = make_fake_infrastructure()
    risk_map = predict_risk(deforested, road, river)

    plt.figure(figsize=(7, 6))
    plt.imshow(risk_map, cmap='RdYlGn_r')  # red=high risk, green=safe
    plt.colorbar(label="Deforestation Risk")
    plt.title("Predicted Risk Zones")
    plt.axis('off')
    plt.savefig("risk_zones.png", dpi=120)
    plt.show()