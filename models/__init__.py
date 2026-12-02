"""Neural network components for the ArcFace reproduction.

Stage 2.1 ships the feature-extraction backbone; stage 2.2 adds the three
classification heads (Softmax / Norm-Softmax / ArcFace) and their factory.
"""

from .backbone import ResNet18Backbone
from .factory import HEAD_TYPES, build_classification_head
from .heads import ArcFaceHead, NormSoftmaxHead, SoftmaxHead

__all__ = [
    "ResNet18Backbone",
    "SoftmaxHead",
    "NormSoftmaxHead",
    "ArcFaceHead",
    "HEAD_TYPES",
    "build_classification_head",
]
