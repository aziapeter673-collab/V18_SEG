# Attribution and distribution scope

The [Apache License 2.0](LICENSE) is preserved from the Sa2VA source tree. Original copyright headers are retained. The V18 project adds the multi-phase MRI readers, fusion and target residual path, retraining configuration, checkpoint policy, evaluation and the public AT1 interface. The release replaces machine-specific launchers and adds a single AT1 evaluation path and task-specific sampling.

| Component | Scope | Upstream |
|---|---|---|
| Sa2VA | Selected model, dataset, utility and training code, extended for this experiment | [ByteDance Sa2VA](https://github.com/bytedance/Sa2VA) · [License](https://github.com/bytedance/Sa2VA/blob/main/LICENSE) |
| SAM 2 | Compatibility modules for base Sa2VA imports under `third_parts/sam2`. The optional connected-components CUDA extension is excluded. | [Meta SAM 2](https://github.com/facebookresearch/sam2) · [License](https://github.com/facebookresearch/sam2/blob/main/LICENSE) |
| OpenMMLab | Selected MMDetection utilities and video helpers carried by Sa2VA | [MMDetection](https://github.com/open-mmlab/mmdetection) · [MMCV](https://github.com/open-mmlab/mmcv) |

MedSAM3 source and SAM3 assets are external. Obtain [MedSAM3](https://github.com/Joey-S-Liu/MedSAM3/tree/84f43118b5b67b50abad81d7c946681ebb97dcda), [SAM3](https://huggingface.co/facebook/sam3), [MedSAM3 v1 weights](https://huggingface.co/lal-Joey/MedSAM3_v1), and [Lingshu-7B](https://huggingface.co/lingshu-medical-mllm/Lingshu-7B) separately. Their own access conditions and licenses apply. Python dependencies are installed separately under their own terms.

No license to patient data, private annotations, cohort manifests or trained model weights is granted by this repository. No upstream endorsement is implied.
