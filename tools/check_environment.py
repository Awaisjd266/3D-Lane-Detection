"""Inspect hardware, packages, actual storage, and optional dataset manifests."""
import argparse
import ctypes
import importlib.metadata
import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def inspect():
    versions = {}
    for name in ['torch', 'torchvision', 'numpy', 'scipy', 'Pillow', 'PyYAML', 'pytest', 'matplotlib']:
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    gpu, error = None, None
    try: gpu = subprocess.check_output(['nvidia-smi'], text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc: error = str(exc)
    ram = None
    if platform.system() == 'Windows':
        class Memory(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ['total', 'available', 'page_total', 'page_available', 'virtual_total', 'virtual_available', 'extended']]
        memory = Memory(); memory.length = ctypes.sizeof(Memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)): ram = memory.total
    else:
        try:
            import os
            ram = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        except (ValueError, AttributeError): pass
    cuda = {}
    if versions['torch']:
        import torch
        cuda = {'available': torch.cuda.is_available(), 'torch_cuda_version': torch.version.cuda,
                'devices': [{'name': torch.cuda.get_device_name(i), 'vram_bytes': torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())]}
    disk = shutil.disk_usage('.')
    return dict(os=platform.platform(), python=sys.version, ram_bytes=ram, storage_free_bytes=disk.free,
                versions=versions, nvidia_smi=gpu, gpu_probe_error=error, pytorch_cuda=cuda,
                rtx3090_present=bool(gpu and 'RTX 3090' in gpu), project_data_directory_present=Path('data').exists())


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output'); a = p.parse_args()
    data = inspect(); print(json.dumps(data, indent=2))
    if a.output:
        from common import write_json
        write_json(a.output, data)
