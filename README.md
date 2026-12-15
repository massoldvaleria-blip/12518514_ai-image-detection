# How well do AI image detectors age?

Applied Deep Learning · Assignment 2 · Bring your own method

For Assignment 2, the target was a mean ROC-AUC of at least 0.70 on the 2025 and 2026 test sets. The RGB model trained on mixture C reached **0.7434**. High-pass C reached **0.7729**. For test years later than training, the average AUC increased from 0.7171 to 0.7982. These results are exploratory because the annual test images had been used before.

[Evaluation metrics](results/metrics.csv)

## What is compared?

Each row below extends the latest training year. A uses 2022, B adds 2023, C adds 2024, D adds 2025 and E adds 2026. Each run sees the same 1,416 COCO photographs and an equal number of generated images. The first six generators come from DRAGON. D replaces 48 older outputs with CoReBench images and E replaces 50 more. A year describes the release of a generator version. The photographic controls have no generator year.

The baseline processes a 256 × 256 RGB image. Four convolution blocks learn features, global averaging summarizes each feature and a single output scores the image. High-pass (HP) adds a fixed first layer that subtracts a 3 × 3 local mean and scales the residual by four. The idea is to focus on small image details that might also appear in images from other generators. Both models learn the same 79,281 parameters.

For every pair, the seeds (42, 123, 2026), training images, starting weights, batch order and optimizer settings match. The 15 RGB fits come from the earlier temporal study. The 15 HP fits were trained from scratch. All 30 checkpoints were scored again on common evaluation groups. The best validation loss on 264 held-out 2022 images determines the checkpoint. This common validation set avoids using future versions for early cutoffs but can favor older generators.

## Changes since Assignment 1

I replaced CIFAKE because its images are only 32 x 32 pixels. DRAGON, COCO and CoReBench provide larger images and allow a comparison across generator release years. I also added the high-pass filter as a specific model modification.

## Dataset preparation

I used ChatGPT and Codex to help prepare and review the dataset. The images were grouped into broad subject categories, such as people, nature, objects, and buildings, to make the real and AI-generated images more comparable. For DRAGON, these categories were assigned using keyword rules applied to the image prompts. Some categories in the earlier image collection were reviewed with AI assistance.

The labels "real" and "AI-generated" came from the original dataset sources. The subject categories are only approximate. A spot check with AI assistance found some incorrect or ambiguous assignments, so matching the categories does not guarantee that the image content is fully balanced.

## ROC-AUC by test year

AUC measures how often a generated image ranks above a photo. Random ordering gives 0.50. Values are means of three runs. The last column is a separate mixed-year check.

| Training | 2022 | 2023 | 2024 | 2025 | 2026 | Reserve |
|---|---:|---:|---:|---:|---:|---:|
| A RGB | 0.9131 | 0.7995 | 0.7440 | 0.6965 | 0.6277 | 0.9138 |
| A HP | 0.9165 | 0.8290 | 0.8792 | 0.8185 | 0.7291 | 0.8996 |
| B RGB | 0.8749 | 0.8943 | 0.7288 | 0.7270 | 0.6605 | 0.9302 |
| B HP | 0.8793 | 0.9313 | 0.9033 | 0.8170 | 0.7118 | 0.9319 |
| C RGB | 0.8864 | 0.9008 | 0.8875 | 0.7941 | 0.6928 | 0.9413 |
| C HP | 0.8807 | 0.8888 | 0.8998 | 0.8095 | 0.7364 | 0.9271 |
| D RGB | 0.8846 | 0.8951 | 0.8842 | 0.8038 | 0.6998 | 0.9430 |
| D HP | 0.8852 | 0.9162 | 0.9257 | 0.8295 | 0.7486 | 0.9274 |
| E RGB | 0.8833 | 0.9150 | 0.8909 | 0.8184 | 0.7200 | 0.9480 |
| E HP | 0.8881 | 0.9015 | 0.9057 | 0.8687 | 0.7921 | 0.9183 |

![AUC matrix](results/matrix.svg)

[All metrics for each seed](results/metrics.csv)

| C model | Test year | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| RGB | 2025 | 0.6932 | 0.7906 | 0.5303 | 0.6254 | 0.7941 |
| High-pass | 2025 | 0.7045 | 0.9064 | 0.4697 | 0.6026 | 0.8095 |
| RGB | 2026 | 0.6020 | 0.6828 | 0.3946 | 0.4904 | 0.6928 |
| High-pass | 2026 | 0.5986 | 0.7397 | 0.3537 | 0.4456 | 0.7364 |

For these two test years high-pass improved ROC-AUC but lowered recall and F1. Values are means of the three seeds.

The high-pass mean improved in all ten future cells, although three individual seed comparisons declined. The separate reserve was not previously scored and contains 164 images from 2022-2024. C achieved 0.9413 with RGB and 0.9271 with high-pass there. This check covers new prompts from known sources, not future generators. E has no future test year.

## Learning behavior

Training accuracy averaged 85.4% for RGB and 86.6% for high-pass at epoch 12. Most runs learned above chance. Ten of 15 high-pass runs reached their best validation loss before the last epoch, and ten worsened by more than 0.05 afterward. For high-pass A seed 2026 validation loss rose from 0.380 at epoch 5 to 2.795 at epoch 12 while training loss remained low. This suggests overfitting or distribution and batch-statistics effects. Five high-pass runs still improved through epoch 12, so convergence is uncertain.

![Learning curves](results/learning.svg)

The image identifiers, sources and checksums are recorded in metadata/split.json.

## Limits of the comparison

The annual samples were explored in earlier work. The annual results are exploratory. Matched motifs are coarse and sometimes wrong. The 2025 and 2026 groups contain only 44 and 49 generated images, mainly objects. They share 23 tasks. The three early years reuse controls. These measurements are dependent. Changes in source, genre, generator family and compression can affect scores. A high-pass filter can amplify JPEG traces. Repeated seeds measure training variability on these fixed images. They do not quantify uncertainty for all future generators.

## Working hours

| Task | Planned | Actual (estimated) |
|---|---:|---:|
| Literature review and project planning | 4 h | 4 h |
| Dataset acquisition and preparation | 5 h | 7 h |
| Model selection and adaptation | 6 h | 4 h |
| Training and optimization | 9 h | 9 h |
| Evaluation and comparison | 5 h | 5 h |
| **Total** | **29 h** | **29 h** |

These are retrospective estimates of personal work across Assignments 1 and 2. Dataset preparation, model adaptation, training and evaluation took place in several iterations. Revising the datasets added about two hours. The basic model choice was settled early, reducing adaptation time by about two hours. GPU runtime is recorded separately.


## Setup and execution

The training environment was Python 3.11.16, PyTorch 2.15.0+cu132, NumPy 1.26.4 and Pillow 12.3.0 on a Tesla T4. Its Matplotlib version was 3.10.6. The current SVG figures were generated separately with Matplotlib 3.10.9. Pillow and its JPEG library can affect image hashes.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python prepare_data.py
python train.py
python evaluate.py
python plot_results.py
```

Training overwrites result files and needs prepared JPEG files named `data/<image-id>.jpg` matching metadata/split.json. The script checks SHA-256. Existing weights go in `weights/` as `A-42.pt`, `A_hp-42.pt` and so on. Run on a working copy to preserve published results. prepare_data.py fetches only the 1,881 selected COCO images and selected images from streamed DRAGON and CoReBench archives. Archives can be large. Each image is verified against the manifest. Different Pillow or JPEG versions can cause hash differences.

DRAGON is [CC BY-SA 4.0](https://huggingface.co/datasets/lesc-unifi/dragon). [COCO 2017](https://cocodataset.org/#download) photo rights belong to individual photographers, and the selected records retain Flickr URLs and license IDs in the manifest. [T2I-CoReBench](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images) has Apache-2.0 repository metadata, with possible additional rights in the images. The generated examples below are resized crops from DRAGON. COCO photo links load images from the source server and the original Flickr pages identify the photographers and license.

The manifest groups related prompts and tasks into disjoint partitions. Exact and close perceptual duplicates were removed, though some may remain.

A higher ROC-AUC does not guarantee higher recall or F1. ROC-AUC measures ranking over all thresholds. Recall measures the fraction of generated images detected at the fixed 0.5 threshold. Precision describes the proportion of flagged images that are generated, and F1 combines precision and recall. A good AUC can therefore coexist with poor recall or F1.

## Training details and references

For each model and seed, train for 12 epochs with batch size 64, AdamW at learning rate 0.001 and binary cross-entropy. Pixels are normalized to [-1, 1]. The checkpoint with lowest validation loss is evaluated at threshold 0.5. Each block uses convolution, batch normalization, ReLU and max pooling. High-pass adds no trainable parameters.

Planned future work includes the demo (3 h), final report (5 h), and presentation (3 h). Actual times are not yet available.

Sources and related work include [DRAGON](https://huggingface.co/datasets/lesc-unifi/dragon), [COCO 2017](https://cocodataset.org/#download), [T2I-CoReBench](https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images), [CIFAKE](https://doi.org/10.1109/ACCESS.2024.3356122), and [Community Forensics](https://openaccess.thecvf.com/content/CVPR2025/html/Park_Community_Forensics_Using_Thousands_of_Generators_to_Train_Fake_Image_CVPR_2025_paper.html).

## Training and test examples

| Split | Generated image | Real photograph |
|---|---|---|
| Training | ![Training generated image](examples/training-generated.png) | ![Training COCO photograph](https://images.cocodataset.org/train2017/000000407216.jpg) |
| Test 2022 | ![Test generated image](examples/test-generated.png) | ![Test COCO photograph](https://images.cocodataset.org/train2017/000000505111.jpg) |

The generated examples are from [DRAGON](https://huggingface.co/datasets/lesc-unifi/dragon), LESC, University of Florence, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). They were resized and cropped for display. IDs are sd_1_5_587_4_train and sd_1_5_94_0_train.

The photographs are linked from COCO 2017, IDs 407216 and 505111. Their Flickr source images are [training photo](https://farm3.staticflickr.com/2776/4117131617_2c8d9f75b6_z.jpg) and [test photo](https://farm8.staticflickr.com/7120/7868073526_2278f79c0b_z.jpg). COCO lists both as [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The original photographers and the current licensing of each photo should be verified before redistributing copies.
