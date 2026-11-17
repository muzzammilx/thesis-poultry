"""
Phase 2 · model factory.

Builds any of the four baseline architectures as an ImageNet-pretrained backbone
with a fresh classification head sized to the number of disease classes. Uses
timm so all four share one construction path and one training protocol — which
is what lets later comparisons attribute differences to architecture, not setup.
"""
from __future__ import annotations


def build_model(timm_name: str, num_classes: int, pretrained: bool = True):
    import timm
    model = timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes)
    return model


def freeze_backbone(model, freeze: bool = True) -> None:
    """Freeze/unfreeze everything except the classifier head (timm: get_classifier)."""
    head = model.get_classifier()
    head_params = set(id(p) for p in head.parameters())
    for p in model.parameters():
        if id(p) not in head_params:
            p.requires_grad = not freeze
