"""From one photo to a placed 3D object.

  python run_camtrace.py --generator trellis --image photo.jpg --mask mask.png --output out

Writes to the output folder:
  mesh.glb      the generated mesh, in the object frame
  camera.json   the camera of CamTrace: x_cam = scale * (R x + t), and the intrinsics K
  placed.glb    the mesh in the camera frame (x right, y down, z forward)
  overlay.png   the placed mesh on top of the photo
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from camtrace.generators import GENERATORS
from camtrace.pipeline import place_object
from camtrace.utils.render import overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generator", choices=GENERATORS, default="trellis")
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True, help="image of the object mask, white on black")
    parser.add_argument("--output", type=Path, default=Path("out"))
    parser.add_argument("--intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"),
                        help="in pixels; default: estimated by MoGe-2")
    parser.add_argument("--no-depth", action="store_true", help="run CamTrace-S, without the scene depth")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    image = np.array(Image.open(args.image).convert("RGB"))
    mask = np.array(Image.open(args.mask).convert("L")) > 127
    K = None
    if args.intrinsics:
        fx, fy, cx, cy = args.intrinsics
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

    placed = place_object(GENERATORS[args.generator](), image, mask, K, not args.no_depth, args.seed)
    placed.save(args.output)
    if placed.camera is None:
        raise SystemExit("CamTrace found no camera for this object.")
    Image.fromarray(overlay(image, placed.mesh, placed.camera, placed.K)).save(args.output / "overlay.png")


if __name__ == "__main__":
    main()
