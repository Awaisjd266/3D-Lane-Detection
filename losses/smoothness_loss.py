"""Second finite differences on consecutive valid resampled points only."""
def smoothness_loss(mu, valid):
    mask = valid[..., 2:] & valid[..., 1:-1] & valid[..., :-2]
    difference = mu[..., 2:, :] - 2*mu[..., 1:-1, :] + mu[..., :-2, :]
    return difference[mask].abs().mean() if mask.any() else mu.sum() * 0
