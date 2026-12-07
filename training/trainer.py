"""Single-device trainer; sample-weighted accumulation handles final partial groups."""
import copy
import importlib.metadata
import json
import logging
import math
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader
from common import device_for, digest, write_json
from datasets import build_dataset, collate
from datasets.split_sequences import assert_disjoint
from models import LaneModel
from losses import LaneLoss
from .optimizer import make_optimizer
from .scheduler import make_scheduler
from .checkpoint import save_checkpoint, load_checkpoint
from .seed import seed_everything, seed_worker
from .logger import log_json, gpu_status


@torch.inference_mode()
def validate(model, loader, criterion, device):
    model.eval()
    sums, count = {}, 0
    for images, targets in loader:
        out = model(images.to(device)); loss, terms = criterion(out, targets)
        for key, value in {'total': loss, **terms}.items():
            sums[key] = sums.get(key, 0.) + float(value) * len(images)
        count += len(images)
    if not count:
        raise ValueError('Empty validation dataset')
    return {key: value / count for key, value in sums.items()}


def fit(config, seed=42, resume=None, init_backbone=None):
    cfg = copy.deepcopy(config)
    tc = cfg['training']; output = Path(tc['output'])
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f'Nonempty run directory {output}; choose --output or --resume')
    seed_everything(seed)
    output.mkdir(parents=True, exist_ok=True)
    folder = Path(cfg['dataset']['manifests'])
    assert_disjoint([folder / f'{p}.json' for p in ('train', 'validation', 'calibration', 'evaluation')])
    train_set, val_set = build_dataset(cfg, 'train'), build_dataset(cfg, 'validation')
    micro, effective = tc['micro_batch'], tc['effective_batch']
    if effective < micro or effective % micro:
        raise ValueError('effective_batch must be a positive integer multiple of micro_batch')
    accumulation = effective // micro
    device = device_for(tc['device'])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=micro, shuffle=True, collate_fn=collate, num_workers=tc['workers'], worker_init_fn=seed_worker, generator=generator)
    val_loader = DataLoader(val_set, batch_size=micro, collate_fn=collate, num_workers=tc['workers'])
    if not len(train_set):
        raise ValueError('Empty training dataset')
    updates_epoch = math.ceil(len(train_set) / effective)
    total_updates = updates_epoch * tc['epochs']
    logging.info('device=%s images=%d effective_batch=%d accumulation=%d updates/epoch=%d total=%d', device, len(train_set), effective, accumulation, updates_epoch, total_updates)
    if device.type == 'cuda' and torch.cuda.get_device_properties(device).total_memory < 20e9:
        logging.warning('GPU below target 24 GB. Use micro_batch=1, effective_batch=32 and model.checkpointing=true if needed; resolution stays configured.')
    model = LaneModel(cfg['model']).to(device)
    if init_backbone:
        if resume: raise ValueError('Choose resume or backbone warm start')
        initial = torch.load(init_backbone, map_location='cpu', weights_only=True)
        if initial['backbone_name'] != cfg['model']['backbone']: raise ValueError('Warm-start backbone architecture mismatch')
        model.backbone.load_state_dict(initial['backbone'])
    criterion = LaneLoss(cfg).to(device)
    optimizer = make_optimizer(model, tc)
    scheduler = make_scheduler(optimizer, total_updates, tc['warmup_updates'])
    scaler = torch.amp.GradScaler('cuda', enabled=tc['amp'] and device.type == 'cuda')
    start_epoch, best, stale, updates = 0, math.inf, 0, 0
    partition_ids = {p: sorted({r['sequence'] for r in ds.records}) for p, ds in [('train', train_set), ('validation', val_set)]}
    if resume:
        saved = load_checkpoint(resume)
        if saved['config'] != cfg or saved['partition_ids'] != partition_ids:
            raise ValueError('Resume requires identical resolved configuration and sequence partitions')
        hashes = {p: digest(ds.records) for p, ds in [('train', train_set), ('validation', val_set)]}
        if saved['partition_hashes'] != hashes: raise ValueError('Resume manifest content changed')
        saved = load_checkpoint(resume, model, optimizer, scheduler, scaler, restore_rng=True)
        generator.set_state(saved['loader_rng'])
        start_epoch, best, stale, updates = saved['epoch'] + 1, saved['best'], saved['stale'], saved['updates']
    write_json(output / 'config.json', cfg)
    write_json(output / 'versions.json', {name: importlib.metadata.version(name) for name in ['torch', 'torchvision', 'numpy', 'scipy', 'Pillow', 'PyYAML']})
    write_json(output / 'workload.json', dict(images=len(train_set), updates_per_epoch=updates_epoch, total_updates=total_updates, effective_batch=effective, seed=seed, pretrained_loaded=model.backbone.pretrained_loaded))
    for epoch in range(start_epoch, tc['epochs']):
        model.train(); optimizer.zero_grad(set_to_none=True)
        sum_loss, count, started = 0., 0, time.perf_counter()
        for step, (images, targets) in enumerate(train_loader):
            group_start = (step // accumulation) * accumulation
            group_count = min(effective, len(train_set) - group_start * micro)
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                loss, _ = criterion(model(images.to(device)), targets)
                weighted_loss = loss * (len(images) / group_count)
            scaler.scale(weighted_loss).backward()
            sum_loss += float(loss.detach()) * len(images); count += len(images)
            if (step + 1) % accumulation == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc['gradient_clip'], error_if_nonfinite=True)
                old_scale = scaler.get_scale()
                scaler.step(optimizer); scaler.update()
                if scaler.get_scale() >= old_scale:
                    scheduler.step(); updates += 1
                optimizer.zero_grad(set_to_none=True)
                log_json(output / 'updates.jsonl', dict(epoch=epoch, update=updates, learning_rate=optimizer.param_groups[0]['lr'], loss=float(loss.detach()), **gpu_status(device)))
        validation = validate(model, val_loader, criterion, device)
        improved = validation['total'] < best
        best, stale = (validation['total'], 0) if improved else (best, stale + 1)
        metadata = dict(config=cfg, epoch=epoch, best=best, stale=stale, updates=updates, seed=seed,
                        loader_rng=generator.get_state(), partition_ids=partition_ids,
                        partition_hashes={p: digest(ds.records) for p, ds in [('train', train_set), ('validation', val_set)]})
        save_checkpoint(output / 'last_model.pth', model, optimizer, scheduler, scaler, **metadata)
        if improved:
            save_checkpoint(output / 'best_model.pth', model, optimizer, scheduler, scaler, **metadata)
        if (epoch+1) % tc['checkpoint_every'] == 0:
            save_checkpoint(output / f'epoch_{epoch+1:03d}.pth', model, optimizer, scheduler, scaler, **metadata)
        record = dict(epoch=epoch, train_loss=sum_loss/count, validation=validation, seconds=time.perf_counter()-started, **gpu_status(device))
        log_json(output / 'epochs.jsonl', record); logging.info('%s', record)
        if tc['early_stopping_patience'] and stale >= tc['early_stopping_patience']:
            break
    return output / 'best_model.pth'
