# Third-party notices

The root [MIT License](LICENSE) applies to original MVDeTr source code.
Third-party material, including adaptations of upstream code, retains its upstream terms.

| Code in this repository | Upstream and terms |
| --- | --- |
| `multiview_detector/models/deformable_transformer.py` and `multiview_detector/models/ops/` | Adapted from [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR), copyright 2020 SenseTime, under [Apache 2.0](licenses/deformable-detr.txt). Existing file headers identify additional upstream sources. |
| `multiview_detector/models/transformer.py` and the adapted positional encoding in `multiview_detector/models/trans_world_feat.py` | Adapted from [DETR](https://github.com/facebookresearch/detr), copyright Facebook, Inc. and its affiliates, under [Apache 2.0](licenses/detr.txt). DETR's transformer also credits code from [PyTorch](https://github.com/pytorch/pytorch), whose [license and notices](licenses/pytorch.txt) are included. |
| `multiview_detector/models/resnet.py` | Adapted from [torchvision's ResNet](https://github.com/pytorch/vision/blob/v0.8.2/torchvision/models/resnet.py) under [BSD 3-Clause](licenses/torchvision.txt). |
| CornerNet-derived portions of `multiview_detector/loss/losses.py` | [CornerNet](https://github.com/princeton-vl/CornerNet), copyright 2018 University of Michigan, under [BSD 3-Clause](licenses/cornernet.txt). |
| `multiview_detector/utils/nms.py` | Credits [Francisco Massa](https://github.com/fmassa/object-detection.torch) and a PyTorch port by Max deGroot. This file is excluded from the MIT grant pending confirmation of the upstream terms. |
| `multiview_detector/evaluation/motchallenge-devkit/` and `multiview_detector/evaluation/pyeval/` | The bundled MOTChallenge kit and its Python translation are excluded from the MIT grant. See the existing source notices, the [IniConfig license](multiview_detector/evaluation/motchallenge-devkit/utils/external/iniconfig/license.txt), and the [Piotr's Image & Video Toolbox BSD notice](licenses/piotr-toolbox.txt). |

Externally hosted datasets and model checkpoints are outside the scope of the root license.
