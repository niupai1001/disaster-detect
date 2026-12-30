"""Stage73C unified prediction variants."""

LEGACY = "eo_unified_prediction_v1"
NAME = "eo_unified_prediction_v2"
VARIANTS = (LEGACY, NAME)


def build(name=NAME, pretrained=False, *, self_loss=None, cross_loss=None):
    if name not in VARIANTS:
        raise KeyError(name)
    from .model import Model

    return Model(pretrained, name, self_loss, cross_loss)
