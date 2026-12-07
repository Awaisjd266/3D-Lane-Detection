from torch.nn.functional import binary_cross_entropy_with_logits


def visibility_loss(logits, targets):
    """BCE on the annotation-defined resampled visibility mask."""
    return binary_cross_entropy_with_logits(logits.float(), targets.float())
