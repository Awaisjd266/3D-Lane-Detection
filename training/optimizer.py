from torch.optim import AdamW


def make_optimizer(model, cfg):
    return AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
