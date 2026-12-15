"""Score the placed objects of a benchmark.

  python evaluation/evaluate.py --dataset sa3dao --data <dataset folder> --pred <predictions>

<predictions>/<name>/ holds mesh.glb (the generated mesh) and camera.json ({"R": 3x3, "t": 3}).
"""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from datasets import DATASETS, load_mesh
from metrics import layout_metrics


def score(job):
    dataset, name, pred = job
    if not (pred / "camera.json").exists():
        return None
    camera, truth = json.loads((pred / "camera.json").read_text()), dataset.truth(name)
    return layout_metrics(load_mesh(pred / "mesh.glb"), np.array(camera["R"]), np.array(camera["t"]), truth.mesh, truth.K,
                          truth.mask, truth.depth)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    dataset = DATASETS[args.dataset](args.data)
    with get_context("spawn").Pool(args.workers) as pool:
        scores = pool.map(score, [(dataset, name, args.pred / name) for name in dataset.names], chunksize=4)
    valid = [s for s in scores if s is not None and np.isfinite(s["ICP-Rot"])]
    print(f"{len(valid)} of {len(dataset.names)} objects")
    for key in valid[0] if valid else ():
        print(f"{key:10s} {np.mean([s[key] for s in valid]):.3f}")


if __name__ == "__main__":
    main()
