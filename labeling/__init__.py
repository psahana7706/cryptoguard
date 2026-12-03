"""
CryptoGuard Labeling, Synthetic Event Generation, and Chronological Splitting Package.
"""

from enum import Enum


class LabelProvenance(str, Enum):
    """Provenance tracking for ground-truth and evaluation labels."""
    VERIFIED = "verified"          # Independently audited historical pump events
    WEAK_RULE = "weak_rule"        # Retrospective rule-based heuristic labels
    SYNTHETIC = "synthetic"        # Parametrically generated/injected test scenarios
    UNLABELED = "unlabeled"        # Live unclassified observations
