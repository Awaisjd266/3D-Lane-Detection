import math
from torch.optim.lr_scheduler import LambdaLR


def make_scheduler(optimizer, total_updates, warmup_updates):
    """Update-based linear warmup followed by cosine decay."""
    warmup_updates = min(warmup_updates, max(0, total_updates - 1))
    def multiplier(update):
        if update < warmup_updates:
            return (update + 1) / max(1, warmup_updates)
        progress = min(1., (update - warmup_updates) / max(1, total_updates - warmup_updates))
        return .5 * (1 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, multiplier)
