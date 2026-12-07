import json
from pathlib import Path
from tests.conftest import make_fixture_data
from training.trainer import fit
from calibrate import run_calibration
from evaluate import run_evaluation
from infer import run_inference


def test_end_to_end_cpu_training_validation_calibration_inference(tmp_path, cfg):
    cfg = make_fixture_data(tmp_path, cfg, train_count=3)
    checkpoint = fit(cfg)
    workload = json.loads((tmp_path / 'run/workload.json').read_text())
    assert workload['updates_per_epoch'] == 2
    artifact = run_calibration(checkpoint, cfg, tmp_path / 'calibration.json', alphas=[.5])
    assert artifact['n'] == 2 and artifact['metadata']['counts']['ground_truth'] == 2
    report = run_evaluation(checkpoint, cfg, tmp_path / 'evaluation', tmp_path / 'calibration.json', alpha=.5)
    assert report['uncertainty']['eligible_sequences'] == 2
    image = next(tmp_path.glob('FIXTURE_evaluation*.png'))
    pred, selection = run_inference(image, checkpoint, tmp_path / 'prediction.json', tmp_path / 'calibration.json', .5, 'cpu')
    assert pred['mu'].shape == (3, 5, 3)
    assert (tmp_path / 'prediction.json').exists()


def test_deterministic_training_and_epoch_resume(tmp_path, cfg):
    import torch
    from training.checkpoint import load_checkpoint
    cfg['model']['kind'] = 'deterministic'
    cfg = make_fixture_data(tmp_path, cfg, train_count=1)
    checkpoint = fit(cfg)
    saved = load_checkpoint(checkpoint)
    assert saved['updates'] == 1
    before = saved['model']['head.coordinate.weight'].clone()
    # An already-completed epoch-boundary resume performs no new optimization.
    assert fit(cfg, resume=tmp_path/'run/last_model.pth') == checkpoint
    after = load_checkpoint(checkpoint)['model']['head.coordinate.weight']
    assert torch.equal(before, after)
