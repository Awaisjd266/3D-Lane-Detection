"""Batch-one inference; all predictions and uncertainty scales saved separately."""
import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from inference.predict import load_model
from inference.export_predictions import export_prediction
from inference.selective_prediction import selective_prediction
from calibration.conformal_calibrator import decode_quantile
from common import file_digest
from datasets.dataset_utils import letterbox, image_tensor


def run_inference(image, checkpoint, output, calibration=None, alpha=.05, device='auto', scene=None):
    if Path(output).exists(): raise FileExistsError(output)
    model, saved = load_model(checkpoint, device)
    cfg = saved['config']
    with Image.open(image) as source:
        im, _, _ = letterbox(source.convert('RGB'), cfg['dataset']['resolution'])
    with torch.inference_mode():
        out = model(image_tensor(im)[None].to(next(model.parameters()).device))
    prediction = {k: v[0] for k, v in out.items()}
    selection = None
    if calibration:
        artifact = json.loads(Path(calibration).read_text())
        if artifact['metadata']['checkpoint_sha256'] != file_digest(checkpoint):
            raise ValueError('Checkpoint/calibration mismatch')
        group = artifact.get('scenarios', {}).get('groups', {}).get(scene, artifact)
        q = decode_quantile(group['quantiles'][str(alpha)])
        ec = artifact['metadata']['evaluation']
        selection = selective_prediction(prediction, q, ec['existence_threshold'], ec['max_width_m'], ec['visibility_threshold'])
    export_prediction(output, prediction, selection, {'source_image': str(image), 'checkpoint_sha256': file_digest(checkpoint), 'trained_epoch': saved.get('epoch'), 'alpha': alpha if calibration else None})
    return prediction, selection


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', required=True); p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', default='outputs/prediction.json'); p.add_argument('--calibration')
    p.add_argument('--alpha', type=float, default=.05); p.add_argument('--device', default='auto'); p.add_argument('--scene')
    a = p.parse_args(); run_inference(a.image, a.checkpoint, a.output, a.calibration, a.alpha, a.device, a.scene)
    print(a.output)


if __name__ == '__main__': main()
