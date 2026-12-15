# Installation

Each generator needs its own environment. Amodal3R can share the one of TRELLIS. Follow the installation guide of the
generator in `third_party/`, then install CamTrace and [MoGe](https://github.com/microsoft/MoGe) into the same environment:

```bash
pip install -e .
pip install --no-deps git+https://github.com/microsoft/MoGe.git@74fbce0 git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d5
```

`--no-deps` keeps the PyTorch version of the generator.

| generator | name | code | notes |
|---|---|---|---|
| TRELLIS | `trellis` | [microsoft/TRELLIS](https://github.com/microsoft/TRELLIS) | needs only `--basic --xformers --spconv --kaolin` of `setup.sh`; then `export ATTN_BACKEND=xformers` |
| Amodal3R | `amodal3r` | [Sm0kyWu/Amodal3R](https://github.com/Sm0kyWu/Amodal3R) | as TRELLIS |
| Hi3DGen | `hi3dgen` | [Stable-X/Hi3DGen](https://github.com/Stable-X/Hi3DGen) | use `spconv-cu121==2.3.8` and `diffusers==0.31.0` |
| TRELLIS.2 | `trellis2` | [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | use `"transformers<5"`; request access to [DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) and [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) |
| SAM 3D | `sam3d` | [facebookresearch/sam-3d-objects](https://github.com/facebookresearch/sam-3d-objects) | install its requirements with `uv pip`, without `nvidia-pyindex`; install CamTrace with `pip install --no-deps -e .`; request access to the [weights](https://huggingface.co/facebook/sam-3d-objects) and put them in `third_party/sam-3d-objects/checkpoints/hf` |

The other weights download on first use.
