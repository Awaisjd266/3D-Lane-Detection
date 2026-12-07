"""High-resolution PNG/PDF plots from prediction archives and experiment logs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})


def save_figure(figure, stem):
    stem = Path(stem); stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix('.png'), dpi=300, bbox_inches='tight')
    figure.savefig(stem.with_suffix('.pdf'), bbox_inches='tight')
    figure.savefig(stem.with_suffix('.svg'), bbox_inches='tight')
    plt.close(figure)


def architecture(stem):
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(12, 4)); ax.axis('off')
    labels = ['RGB image', 'ResNet\n34 / 50', 'Multiscale\nFPN', 'Lane + point\nqueries', 'Transformer\ngrid sampling', 'Prediction heads\nμ, b\nexistence / vis.']
    xs = np.linspace(.02, .85, len(labels))
    for x, label in zip(xs, labels):
        ax.add_patch(FancyBboxPatch((x, .59), .125, .22, boxstyle='round,pad=.01', fc='#e5eff8', ec='#214866', transform=ax.transAxes))
        ax.text(x+.0625, .70, label, ha='center', va='center', transform=ax.transAxes)
    for x, nxt in zip(xs[:-1], xs[1:]):
        ax.add_patch(FancyArrowPatch((x+.125, .70), (nxt, .70), arrowstyle='->', mutation_scale=12, transform=ax.transAxes))
    for x, label in [(xs[3], 'Positive\nLaplace scale b'), (xs[4], 'Held-out\nsequence max q'), (xs[5], 'Intervals μ ± q b\nSelective lanes')]:
        ax.add_patch(FancyBboxPatch((x, .12), .125, .24, boxstyle='round,pad=.01', fc='#e9f3e5', ec='#3b6335', transform=ax.transAxes))
        ax.text(x+.0625, .24, label, ha='center', va='center', transform=ax.transAxes)
    for x, nxt in zip(xs[3:5], xs[4:6]):
        ax.add_patch(FancyArrowPatch((x+.125, .24), (nxt, .24), arrowstyle='->', mutation_scale=12, transform=ax.transAxes))
    ax.add_patch(FancyArrowPatch((xs[-1]+.0625, .59), (xs[3]+.0625, .36), connectionstyle='arc3,rad=-.15', arrowstyle='->', mutation_scale=12, transform=ax.transAxes))
    ax.text(.02, .25, 'Independent labeled sequences\ncalibrate geometry after training.\nNo sensor input beyond RGB.', transform=ax.transAxes, va='center', color='#333333')
    ax.set_title('Risk-calibrated monocular 3D lanes — implemented architecture', pad=16)
    save_figure(fig, stem)


def lanes_3d(prediction, stem, target=None):
    fig = plt.figure(figsize=(7, 5)); ax = fig.add_subplot(111, projection='3d')
    for k, (mu, confidence, vis) in enumerate(zip(prediction['mu'], prediction['existence'], prediction['visibility'])):
        if confidence < .5: continue
        p = np.asarray(mu); visible = np.asarray(vis) >= .5
        if visible.any():
            ax.plot(p[visible, 0], p[visible, 1], p[visible, 2], label=f'query {k}')
            ax.scatter(p[~visible, 0], p[~visible, 1], p[~visible, 2], marker='x', alpha=.3)
    if target:
        for p, v in zip(target['points'], target['valid']):
            p = np.asarray(p); v = np.asarray(v, bool)
            ax.plot(p[v, 0], p[v, 1], p[v, 2], color='black', linestyle='--')
    ax.set(xlabel='Lateral x (m)', ylabel='Forward y (m)', zlabel='Up z (m)')
    save_figure(fig, stem)


def lanes_2d(image, prediction, projection, stem, target=None):
    """Projection must match the displayed image's resize/padding state."""
    fig, ax = plt.subplots(figsize=(10, 6)); ax.imshow(image)
    P = np.asarray(projection)
    for mu, confidence, vis in zip(prediction['mu'], prediction['existence'], prediction['visibility']):
        if confidence < .5: continue
        p = np.asarray(mu); uvw = p @ P[:, :3].T
        if P.shape[1] == 4: uvw += P[:, 3]
        valid = (uvw[:, 2] > 0) & (np.asarray(vis) >= .5)
        uv = uvw[:, :2] / np.maximum(uvw[:, 2:], 1e-6)
        # Masking keeps invisible gaps disconnected.
        uv[~valid] = np.nan; ax.plot(uv[:, 0], uv[:, 1], linewidth=2)
    if target:
        for points, mask in zip(target['points'], target['valid']):
            p = np.asarray(points); uvw = p @ P[:, :3].T
            if P.shape[1] == 4: uvw += P[:, 3]
            uv = uvw[:, :2] / np.maximum(uvw[:, 2:], 1e-6)
            uv[~(np.asarray(mask, bool) & (uvw[:, 2] > 0))] = np.nan
            ax.plot(uv[:, 0], uv[:, 1], '--', color='lime', linewidth=1.5)
    ax.set_xlim(0, image.width); ax.set_ylim(image.height, 0)
    ax.set(xlabel='Image u (pixels)', ylabel='Image v (pixels)')
    save_figure(fig, stem)


def uncertainty(prediction, stem):
    reliability = prediction.get('reliability')
    if not reliability: raise ValueError('Prediction archive has no calibrated intervals')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    lower = np.asarray(reliability['lower'], dtype=float); upper = np.asarray(reliability['upper'], dtype=float)
    for k, (p, conf, vis) in enumerate(zip(prediction['mu'], prediction['existence'], prediction['visibility'])):
        if conf < .5: continue
        p = np.asarray(p); mask = np.asarray(vis) >= .5
        for ax, c in zip(axes, [0, 2]):
            ax.plot(p[mask, 1], p[mask, c])
            if np.isfinite(lower[k, mask, c]).all() and np.isfinite(upper[k, mask, c]).all():
                ax.fill_between(p[mask, 1], lower[k, mask, c], upper[k, mask, c], alpha=.2)
        if reliability.get('unbounded'): fig.suptitle('Unbounded conformal intervals (insufficient calibration sequences)')
    axes[0].set(xlabel='Forward y (m)', ylabel='Lateral x (m)'); axes[1].set(xlabel='Forward y (m)', ylabel='Up z (m)')
    save_figure(fig, stem)


def training(log, stem):
    rows = [json.loads(s) for s in Path(log).read_text().splitlines() if s.strip()]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r['epoch']+1 for r in rows], [r['train_loss'] for r in rows], label='Training')
    ax.plot([r['epoch']+1 for r in rows], [r['validation']['total'] for r in rows], label='Validation')
    ax.set(xlabel='Epoch', ylabel='Configured total loss'); ax.legend(); save_figure(fig, stem)


def calibration(reports, stem):
    rows = [json.loads(Path(path).read_text()) for path in reports]
    if any(not row.get('uncertainty') for row in rows): raise ValueError('Calibrated evaluation metrics required')
    rows.sort(key=lambda r: 1-r['uncertainty']['alpha'])
    fig, ax = plt.subplots(figsize=(5, 5))
    nominal = [1-r['uncertainty']['alpha'] for r in rows]
    ax.plot(nominal, [r['uncertainty']['sequence_simultaneous_coverage'] for r in rows], 'o-', label='Sequence simultaneous')
    ax.plot(nominal, [r['uncertainty']['picp'] for r in rows], 's-', label='Coordinate PICP')
    ax.plot([0, 1], [0, 1], '--', color='gray'); ax.set(xlabel='Nominal coverage', ylabel='Empirical coverage', xlim=(0, 1), ylim=(0, 1)); ax.legend()
    save_figure(fig, stem)


def risk_curve(report, stem):
    row = json.loads(Path(report).read_text()); curve = row['risk_coverage']
    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(curve['coverage'], curve['risk_m'])
    ax.set(xlabel='Accepted matched-lane fraction', ylabel='Mean 3D point error (m)'); save_figure(fig, stem)


def comparison(reports, labels, stem, metric='custom_f1'):
    rows = [json.loads(Path(path).read_text()) for path in reports]
    if len(rows) != len(labels): raise ValueError('One label per report required')
    values = [row[metric] for row in rows]
    fig, ax = plt.subplots(figsize=(max(6, len(rows)), 4)); ax.bar(labels, values)
    ax.set_ylabel(metric); ax.tick_params(axis='x', rotation=25); save_figure(fig, stem)
