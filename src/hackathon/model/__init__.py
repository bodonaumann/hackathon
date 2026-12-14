"""Dataset-adaptive feature weighting, 6-segment classification, and 3-axis diagnostics."""

from hackathon.model.classifier import (
    CUSTOMER_SEGMENTS,
    PAYMENT_CLASSES,
    SPEND_PERSONAS,
    TRAJECTORY_CLASSES,
    AdaptiveWeights,
    ClassificationResult,
    ClusterQuality,
    CustomerClassifier,
    compute_adaptive_weights,
)

__all__ = [
    "CUSTOMER_SEGMENTS",
    "PAYMENT_CLASSES",
    "SPEND_PERSONAS",
    "TRAJECTORY_CLASSES",
    "AdaptiveWeights",
    "ClassificationResult",
    "ClusterQuality",
    "CustomerClassifier",
    "compute_adaptive_weights",
]
