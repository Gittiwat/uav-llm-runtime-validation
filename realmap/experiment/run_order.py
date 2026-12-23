"""Stage 6 frozen run order (no ROS): block-by-block execution schedule for the campaign driver.

  python3 run_order.py --out run_order.csv                       # the 7 models
  python3 run_order.py --models m1 m2 ... --out run_order.csv    # fewer models (design 10 step (2))
  [--rng-seed N] (default RNG_SEED)

Writes the file and prints its row count and sha256 (for the freeze). The models must be distinct
DEFAULT_MODELS entries; they are always written in the DEFAULT_MODELS order, whatever order they are
given in, so the rotation of the models over the blocks is not a choice made after smoke.
Exit 0 written, 2 usage error (nothing written).
"""
import argparse
import csv
import hashlib
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_plan import LEVELS, SEEDS  # noqa: E402

RNG_SEED = 20261128
N_BLOCKS = 10
B1R_BLOCKS = (1, 2, 3)
DEFAULT_MODELS = ['deepseek-chat', 'deepseek-v4-pro', 'claude-sonnet-4.6', 'gpt-4.1-mini',
                  'mistral-small-3.2', 'llama-3.3-70b', 'gpt-oss-120b']
FIELDS = ('block', 'order', 'scene', 'seed', 'n', 'cond', 'model')


def make_run_order(models: list, rng_seed: int = RNG_SEED) -> list:
    """Rows {block, order, scene, seed, n, cond, model} for blocks 1..10, in execution order."""
    scene_names = list(SEEDS)
    rows = []
    for block in range(1, N_BLOCKS + 1):
        rng = random.Random(rng_seed + block)
        scenes = list(scene_names)
        rng.shuffle(scenes)
        levels = list(LEVELS)
        rng.shuffle(levels)
        k = (block - 1) % len(models)
        rotated = list(models[k:]) + list(models[:k])
        pair = ('Proposed', 'B2') if block % 2 == 1 else ('B2', 'Proposed')
        seq = []   # (scene, seed, n, cond, model)
        for scene in scenes:
            seed = SEEDS[scene][block - 1]
            for n in levels:
                seq.append((scene, seed, n, 'B1', ''))
                for m in rotated:
                    for cond in pair:
                        seq.append((scene, seed, n, cond, m))
        if block in B1R_BLOCKS:
            for scene in scenes:
                seed = SEEDS[scene][block - 1]
                for n in levels:
                    seq.append((scene, seed, n, 'B1r', ''))
        for order, (scene, seed, n, cond, m) in enumerate(seq, start=1):
            rows.append({'block': block, 'order': order, 'scene': scene, 'seed': seed,
                         'n': n, 'cond': cond, 'model': m})
    return rows


def write_run_order(path: str, models: list = None, rng_seed: int = RNG_SEED) -> str:
    """Write run_order.csv and return the sha256 hex digest of the written file."""
    rows = make_run_order(list(models) if models else list(DEFAULT_MODELS), rng_seed)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', default=None, help='default: the 7 DEFAULT_MODELS')
    ap.add_argument('--out', required=True, help='run_order.csv to write')
    ap.add_argument('--rng-seed', type=int, default=RNG_SEED)
    a = ap.parse_args(argv)
    given = list(a.models) if a.models else list(DEFAULT_MODELS)
    unknown = [m for m in given if m not in DEFAULT_MODELS]
    dups = sorted({m for m in given if given.count(m) > 1})
    if unknown or dups:
        print(f"run_order.py: {'unknown models ' + ', '.join(unknown) if unknown else ''}"
              f"{'; ' if unknown and dups else ''}{'duplicate models ' + ', '.join(dups) if dups else ''}; "
              f"nothing written", file=sys.stderr)
        return 2
    models = [m for m in DEFAULT_MODELS if m in given]
    out = os.path.expanduser(a.out)
    sha = write_run_order(out, models, a.rng_seed)
    with open(out, newline='') as f:
        n = sum(1 for _ in csv.DictReader(f))
    from freeze import public_path
    print(f"run order written: {public_path(out)}, {n} rows, {len(models)} models (model order "
          f"{', '.join(models)}), rng seed {a.rng_seed}")
    print(f"sha256 {sha}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
