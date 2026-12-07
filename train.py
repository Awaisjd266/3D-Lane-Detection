"""Train only when explicitly invoked; no data downloads or automatic full runs."""
import argparse
import logging
from common import load_config
from training.trainer import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--model', choices=['deterministic', 'probabilistic'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output')
    parser.add_argument('--resume')
    parser.add_argument('--init-backbone', help='Optional 2D-pretrained backbone checkpoint')
    args = parser.parse_args(); cfg = load_config(args.config)
    if args.model: cfg['model']['kind'] = args.model
    if args.output: cfg['training']['output'] = args.output
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    print(fit(cfg, args.seed, args.resume, args.init_backbone))


if __name__ == '__main__':
    main()
