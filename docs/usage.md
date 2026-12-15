# Usage

Run all commands from the root of the repository.

## Place an object

From one photo and one object mask to a placed mesh:

```bash
python run_camtrace.py --generator trellis --image photo.jpg --mask mask.png --output out
```

MoGe-2 estimates the intrinsics, unless you pass `--intrinsics FX FY CX CY`. The option `--no-depth` runs CamTrace-S,
which uses the object mask instead of the scene depth.

## Use CamTrace in your own code

```python
from camtrace import View, estimate_camera
from camtrace.generators import Trellis

generation = Trellis().generate(image, mask)
view = View(K, mask, generation.crop_box, points)
camera = estimate_camera(generation.attention, view)  # x_cam = camera.scale * (camera.R @ x + camera.t)
```

`image` is (H, W, 3) uint8, `mask` is (H, W) bool, `K` is (3, 3) and `points` is (H, W, 3), the scene points in the
camera frame (x right, y down, z forward). All of them share one pixel grid.

## Select the attention heads of a generator

CamTrace reads eight cross-attention heads of each generator, which the paper calls camera heads. They are listed in
`camtrace/method/attention_heads.py`. To select them yourself, you need about 20 photos with one object mask each
(`<name>.jpg` and `<name>_mask.png`), but no pose labels.

```bash
python select_attention_heads.py --generator trellis --images <folder>
```

## Evaluation

```bash
python evaluation/predict.py --dataset sa3dao --data <dataset> --generator trellis --pred <predictions>
python evaluation/evaluate.py --dataset sa3dao --data <dataset> --pred <predictions>
```

- `sa3dao`: [SA-3DAO](https://github.com/facebookresearch/sam-3d-objects). `<dataset>` holds one folder per object.
- `adt`: [Aria Digital Twin](https://www.projectaria.com/datasets/adt/). `<dataset>` holds one folder per sequence, with
  the RGB recording, segmentation, depth and ground truth, and the object models in `objects/`. Run
  `pip install projectaria-tools`. The sequences and objects are in `evaluation/splits/adt.json`.
