"""A portable illustration of normal-only anomaly scoring, using synthetic embeddings."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import roc_auc_score
from competitive.scoring import native_family, normal_location_scale, normalize


def main():
    rng = np.random.default_rng(42)
    # Separate synthetic populations for fitting, calibration and evaluation.
    fit = rng.normal(size=(180, 12))
    calibration = rng.normal(size=(80, 12))
    normal = rng.normal(size=(80, 12))
    anomalous = rng.normal(loc=1.3, size=(80, 12))
    evaluation = np.vstack([normal, anomalous])
    labels = np.r_[np.zeros(len(normal)), np.ones(len(anomalous))]
    key = "native_diag_mahalanobis"
    center, scale = normal_location_scale(native_family(fit, calibration)[key], "normal_calibration")
    scores = normalize(native_family(fit, evaluation)[key], center, scale)
    print("Illustration only: generated embeddings, not DCASE recordings.")
    print(f"Normal reference: {len(fit)}; separate calibration: {len(calibration)}")
    print(f"Evaluation: {len(labels)} synthetic observations")
    print(f"Median normal score: {np.median(scores[:len(normal)]):.3f}")
    print(f"Median anomaly score: {np.median(scores[len(normal):]):.3f}")
    print(f"Synthetic ROC-AUC: {roc_auc_score(labels, scores):.4f}")
    assert np.isfinite(scores).all()
    assert np.median(scores[len(normal):]) > np.median(scores[:len(normal)])


if __name__ == "__main__":
    main()
