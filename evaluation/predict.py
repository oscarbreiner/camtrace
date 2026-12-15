"""Generate and place every object of a benchmark.

  python evaluation/predict.py --dataset sa3dao --data <dataset folder> --generator trellis --pred <predictions>
"""
import argparse
from pathlib import Path

from camtrace.generators import GENERATORS
from camtrace.pipeline import place_object

from datasets import DATASETS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--generator", choices=GENERATORS, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--no-depth", action="store_true", help="run CamTrace-S, without the scene depth")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset, generator = DATASETS[args.dataset](args.data), GENERATORS[args.generator]()
    for name in dataset.names:
        if (args.pred / name / "mesh.glb").exists():
            continue
        sample = dataset.sample(name)
        try:
            placed = place_object(generator, sample.image, sample.mask, sample.K, not args.no_depth, args.seed)
        except RuntimeError as error:  # the generator made an empty shape
            print(name, "failed:", error, flush=True)
            continue
        placed.save(args.pred / name)
        print(name, flush=True)


if __name__ == "__main__":
    main()
