"""Batch-one network-only timing; supported-op FLOPs explicitly labeled partial."""
import argparse
import statistics
import time
import torch
from common import write_json
from inference.predict import load_model


@torch.inference_mode()
def measure(model, resolution, warmup=5, repetitions=30):
    device = next(model.parameters()).device
    image = torch.randn(1, 3, *resolution, device=device)
    def sync():
        if device.type == 'cuda': torch.cuda.synchronize(device)
    model.eval()
    for _ in range(warmup): model(image)
    sync()
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(repetitions):
        sync(); start = time.perf_counter(); model(image); sync()
        samples.append(time.perf_counter()-start)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as profile:
        model(image)
    counted = sum(e.flops for e in profile.key_averages())
    return {'parameters': sum(p.numel() for p in model.parameters()), 'latency_median_ms': 1000*statistics.median(samples),
            'latency_mean_ms': 1000*statistics.mean(samples), 'fps_from_mean_latency': 1/statistics.mean(samples),
            'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
            'profiler_supported_ops_flops': counted, 'full_model_flops': None,
            'flops_limitation': 'PyTorch profiler omits grid_sample, softmax and some attention/norm ops; partial count is not full FLOPs',
            'device': str(device), 'batch': 1, 'resolution': list(resolution), 'warmup': warmup, 'repetitions': repetitions,
            'timing_scope': 'model forward only; excludes data loading, calibration and rendering'}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True); p.add_argument('--device', default='auto')
    p.add_argument('--output', default='outputs/efficiency.json'); p.add_argument('--repetitions', type=int, default=30)
    a = p.parse_args(); model, saved = load_model(a.checkpoint, a.device)
    write_json(a.output, measure(model, saved['config']['dataset']['resolution'], repetitions=a.repetitions))


if __name__ == '__main__': main()
