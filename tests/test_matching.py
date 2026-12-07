import torch
from losses.matching import match_lanes


def test_hungarian_permutation(target):
    target['points'] = target['points'].expand(2, -1, -1).clone()
    target['points'][1, :, 0] = 10
    target['valid'] = target['valid'].expand(2, -1)
    target['visibility'] = target['visibility'].expand(2, -1)
    prediction = {'mu_normalized': target['points'].flip(0), 'existence_logits': torch.ones(2), 'visibility_logits': torch.ones(2, 5)}
    rows, cols = match_lanes(prediction, target, torch.ones(3), torch.zeros(3))
    assert rows.tolist() == [0, 1] and cols.tolist() == [1, 0]
    rows, cols = match_lanes(prediction, target, torch.ones(3), torch.zeros(3), candidates=torch.tensor([], dtype=torch.long))
    assert len(rows) == 0
