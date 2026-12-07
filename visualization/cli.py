"""One plotting CLI for architecture, measured logs, projections and intervals."""
import argparse
import json
from pathlib import Path
from PIL import Image
from . import plots


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=['architecture', 'training', 'calibration', 'risk', 'comparison', '3d', '2d', 'uncertainty'])
    p.add_argument('--input', nargs='*'); p.add_argument('--output', required=True)
    p.add_argument('--image'); p.add_argument('--projection', help='JSON file with 3x3 or 3x4 projection')
    p.add_argument('--labels', nargs='*'); p.add_argument('--metric', default='custom_f1')
    a = p.parse_args()
    if a.kind == 'architecture': return plots.architecture(a.output)
    if not a.input: p.error('--input is required for this plot')
    if a.kind == 'training': return plots.training(a.input[0], a.output)
    if a.kind == 'calibration': return plots.calibration(a.input, a.output)
    if a.kind == 'risk': return plots.risk_curve(a.input[0], a.output)
    if a.kind == 'comparison': return plots.comparison(a.input, a.labels, a.output, a.metric)
    prediction = json.loads(Path(a.input[0]).read_text())
    if a.kind == '3d': return plots.lanes_3d(prediction, a.output)
    if a.kind == 'uncertainty': return plots.uncertainty(prediction, a.output)
    if not a.image or not a.projection: p.error('2d requires --image and --projection matching that image')
    plots.lanes_2d(Image.open(a.image).convert('RGB'), prediction, json.loads(Path(a.projection).read_text()), a.output)


if __name__ == '__main__': main()
