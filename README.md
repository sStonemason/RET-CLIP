# **RET-CLIP**: A Retinal Image Foundation Model Pre-trained with Clinical Diagnostic Reports
Accepted by MICCAI2024.

The **RET-CLIP** series is based on Chinese text. We will soon make the English version available.

This code repository is based on the official **Chinese-CLIP**. ([LINK](https://github.com/OFA-Sys/Chinese-CLIP))

| [Paper](https://arxiv.org/pdf/2405.14137) |

## News
* 2026.12.24 We updated [**RET-CLIP+**](https://github.com/sStonemason/RET-CLIP-PLUS) with **VisionFlow** pretraining code and [downstream evaluation scripts and instructions](https://github.com/sStonemason/RET-CLIP-PLUS/blob/main/docs/EVALUATION.md).
* 2026.1.30 Introducing **RET-CLIP+** -- PLUS version of **RET-CLIP**. ([LINK](https://github.com/sStonemason/RET-CLIP-PLUS))
* 2026.1.29 ⭐Introducing **ReVision** -- the most powerful retinal foundation model to date. ([LINK](https://arxiv.org/abs/2512.14499))
* 2024.7.16 Fix several bugs in the code.
* 2024.7.10 Release the pretrained model using **vit-b-16** as vision backbone.
* More updates coming soon...

## Environments
To start with this project, make sure that your environment meets the requirements below:

python >= 3.6.4
pytorch >= 1.8.0 (with torchvision >= 0.9.0)
CUDA Version >= 10.2

Run the following command to install required packages.
```
pip install -r requirements.txt
```

## Pretrained Model

If you encounter any issue while downloading or using the pretrained model, please feel free to contact us.

| Vision Backbone  |      Text Backbone      |                                                                                               |
|-----------|:------------:|:---------------------------------------------------------------------------------------------:|
| **ViT-b-16** | **RoBERTa-wwm-ext-base-chinese** | [LINK](https://drive.google.com/file/d/1lYrAg5qzFbNghEW-3UB36v9WL-mo5eN9/view?usp=sharing) |

## License

The original **RET-CLIP** code and the official pretrained weights linked above are licensed under [CC BY-NC 4.0](LICENSE). Third-party components retain their [original licenses](THIRD_PARTY_NOTICES.md).

You may conduct noncommercial research, publish your findings, and share fine-tuned weights for noncommercial use. When sharing code or weights, credit the original authors, retain existing notices, link to the [license](https://creativecommons.org/licenses/by-nc/4.0/), and indicate any changes.

**Commercial use requires separate authorization.** For licensing inquiries, contact [j4reddu@gmail.com](mailto:j4reddu@gmail.com).
