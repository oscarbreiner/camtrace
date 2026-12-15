<div align="center">

<img src="assets/camtrace_title.png" width="60%" alt="CamTrace">

### Emergent Correspondence in Image-to-3D Generators Reveals the Camera Pose

[Oscar Breiner](https://oscarbreiner.github.io)<sup>1</sup> &nbsp;&nbsp;
[Angela Dai](https://www.3dunderstanding.org/team.html)<sup>1</sup> &nbsp;&nbsp;
[Ronald Clark](https://ronnie-clark.co.uk)<sup>2</sup>

<sup>1</sup>Technical University of Munich &nbsp;&nbsp; <sup>2</sup>University of Oxford

<a href="https://www.tum.de"><img src="assets/tum.svg" align="middle" height="30" alt="Technical University of Munich"></a>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<a href="https://www.3dunderstanding.org"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/3dai_dark.png"><img src="assets/3dai.png" align="middle" height="26" alt="3D AI Lab"></picture></a>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<a href="https://www.ox.ac.uk"><img src="assets/oxford.png" align="middle" height="48" alt="University of Oxford"></a>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<a href="https://pixl.cs.ox.ac.uk"><img src="assets/pixl.png" align="middle" height="44" alt="PIXL"></a>

<a href="https://oscarbreiner.github.io/camtrace/"><img src="https://img.shields.io/badge/Project_Page-1f6feb?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIj48Y2lyY2xlIGN4PSIxMiIgY3k9IjEyIiByPSIxMCIvPjxwYXRoIGQ9Ik0yIDEyaDIwTTEyIDJhMTUgMTUgMCAwIDEgMCAyMGExNSAxNSAwIDAgMSAwLTIwIi8%2BPC9zdmc%2B" height="24" alt="Project page"></a>&nbsp;
<a href="https://arxiv.org/abs/2612.22282"><img src="https://img.shields.io/badge/arXiv-2612.22282-b31b1b?logo=arxiv&logoColor=white" height="24" alt="arXiv"></a>&nbsp;
<a href="https://arxiv.org/pdf/2612.22282"><img src="https://img.shields.io/badge/Paper-PDF-2e7d32?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIj48cGF0aCBkPSJNMTQgMkg2djIwaDEyVjZ6TTE0IDJ2NGg0TTkgMTJoNk05IDE2aDYiLz48L3N2Zz4%3D" height="24" alt="Paper"></a>&nbsp;
<a href="https://www.youtube.com/watch?v=2kdIDT2lCAA"><img src="https://img.shields.io/badge/Video-FF0000?logo=youtube&logoColor=white" height="24" alt="Video"></a>

</div>

## Overview

Image-to-3D generators turn a photo into a complete object, but lose where it stood in the photo. We show that their
cross-attention already knows: without being trained to, some attention heads match each 3D voxel to the image patch
where it appears. **CamTrace** reads these correspondences and solves for the camera. It needs no training, no pose labels
and no rendering, and works on TRELLIS, TRELLIS.2, Amodal3R, Hi3DGen and SAM 3D.

## How CamTrace works

**Main finding: image-to-3D generators learn the camera implicitly.** Some cross-attention heads of 3D generators link each
voxel to the 2D patch it projects onto. These 2D–3D correspondences are an emergent property: no loss asks for them. We find
such heads in all five generators we tested.

**Second contribution: CamTrace turns these links into a camera.** CamTrace picks the heads whose links agree on one camera,
pools their correspondences and solves for that camera. It needs no training and no pose labels, so it works on any generator
with such heads.

<p align="center"><img src="assets/method_steps.jpg" width="100%" alt="Three steps: a photo of a sofa goes into the frozen generator, which builds the sofa; coloured lines link voxels of the sofa to the photo patches where they appear; the camera found by PnP-RANSAC, with rays through the photo to the voxels"></p>

**1&nbsp;&nbsp;Generate.** A frozen image-to-3D generator builds the object from one photo. CamTrace does not change the generator.

**2&nbsp;&nbsp;Read the correspondences.** Some cross-attention heads link each 3D voxel to the pixel where it appears. Nobody
trained them to do this. CamTrace finds these heads with a label-free search.

**3&nbsp;&nbsp;Solve for the camera.** PnP-RANSAC searches for the camera that agrees with the correspondences. The camera
projects the object back into the scene.

No training. No pose labels. No render-and-compare. 0.5–0.6 s per object on one CPU thread. The same readout works on all
five generators we tested.

## Getting started

```bash
git clone --recursive https://github.com/oscarbreiner/camtrace.git
cd camtrace
```

[Install](docs/installation.md) one of the generators, then place an object from a photo and its mask:

```bash
python run_camtrace.py --generator trellis --image photo.jpg --mask mask.png --output out
```

See [usage](docs/usage.md) for the Python interface, the selection of attention heads and the evaluation.

## Citation

```bibtex
@misc{breiner2026camtrace,
  title         = {CamTrace: Emergent Correspondence in Image-to-3D Generators Reveals the Camera Pose},
  author        = {Oscar Breiner and Angela Dai and Ronald Clark},
  year          = {2026},
  eprint        = {2612.22282},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.22282}
}
```

## Acknowledgments

CamTrace builds on [TRELLIS](https://github.com/microsoft/TRELLIS), [TRELLIS.2](https://github.com/microsoft/TRELLIS.2),
[Amodal3R](https://github.com/Sm0kyWu/Amodal3R), [Hi3DGen](https://github.com/Stable-X/Hi3DGen),
[SAM 3D](https://github.com/facebookresearch/sam-3d-objects) and [MoGe-2](https://github.com/microsoft/MoGe). We evaluate
on SA-3DAO and [Aria Digital Twin](https://www.projectaria.com/datasets/adt/). We thank the authors for releasing them.

## License

CamTrace is released under the [MIT license](LICENSE). The generators have their own licenses. In particular, Amodal3R is
for non-commercial use only.
