# LENS-Net: Learned Enhancement & Nodal-Semantic Network
> Navigating in the Dark: A Multimodal Framework and Dataset for Nighttime Traffic Sign Recognition [IEEE Transactions-ITS]
>  [Publication](adityamishra-ml.github.io/homepage) | [arXiv](https://arxiv.org/abs/2511.17183)

## Introduction
> Traffic sign recognition (TSR) degrades sharply at night, yet existing benchmarks are predominantly daytime, and synthetic day-to-night translation fails to reproduce headlight glare, motion blur, sensor noise, and underexposure. We introduce INTSD, an Indian nighttime traffic sign dataset of 11,016 street-level images with 14,044 annotated instances across 41 classes, collected on urban and rural roads with six consumer-grade sensors under varied illumination and weather. INTSD includes distractor classes (advertisement boards, tampered and ambiguous signs) that commonly cause false recognitions, together with per-image degradation attributes. We benchmark contemporary detectors and classifiers and provide LENS-Net, which couples an end-to-end adaptive illumination-enhancement module with detection, and a classifier that fuses vision-language representations with soft shape and color attribute reasoning. Cross-domain experiments show that models trained only on daytime Indian signs fail at night, with detection mAP@50 collapsing to about 5%, whereas adding INTSD restores it to over 91\%, even when controlling for training data volume. INTSD thus supplies training and validation signal that daytime data cannot. The [dataset](https://huggingface.co/datasets/SIR-Lab/INTSD) are publicly available.

## Model Architecture
![](images/LENS-Net.jpeg)
>The proposed LENS-Net model .....

## Predictions
![](images/pred1.jpeg)
>Qualitative results of LENS-Net on INTSD.

## INTSD v/s Other Datasets
**Table 1: Comparison of publicly available traffic sign datasets.**

| Dataset | Images | Classes | Signs | Attributes | Region | Boxes | Unique | Nighttime |
| :--- | ---: | ---: | ---: | :--- | :--- | :---: | :---: | :---: |
| **INTSD (ours)** | **11,016** | **41** | **14,044** | tampered, blur, glare, advertisements, MTSD's attributes | India | ✓ | ✗ | ✓ |
| CNTSSS | 4,062 | 3 | 7,687 | ✗ | China | ✓ | ✗ | ✓ |
| MTSD | 105,830 | 400 | 354,154 | occluded, exterior, dummy, out-of-frame, included, ambiguous | Global | ✓ | ✓ | ✗ |
| TT100K | 100,000<sup>‡</sup> | 221<sup>¶</sup> | 26,349 | ✗ | China | ✓ | ✓ | ✗ |
| MVD | 20,000 | 2<sup>⊺</sup> | 174,541 | ✗ | Global | ✓ | ✓ | ✗ |
| BDD100K | 100,000 | 1 | 343,777 | ✗ | USA | ✓ | ✗ | ✗ |
| DFG | 6,957 | 200 | 13,239<sup>⋄</sup> | ✗ | Slovenia | ✓ | ✗ | ✗ |
| GTSDB | 900 | 43 | 852 | ✗ | Germany | ✓ | ✗ | ✗ |
| RTSD | 179,138<sup>§</sup> | 156 | 104,358<sup>§</sup> | ✗ | Russia | ✓ | ✗ | ✗ |
| STS | 3,777 | 20 | 5,582 | ✗ | Sweden | ✓ | ✗ | ✗ |
| LISA | 6,610 | 47 | 7,855 | ✗ | USA | ✓ | ✗ | ✗ |
| GTSRB | ✗ | 43 | 39,210 | ✗ | Germany | ✗ | ✓ | ✗ |
| BelgiumTS | ✗ | 108 | 8,851 | ✗ | Belgium | ✗ | ✗ | ✗ |

<sub>
<b>Unique</b>: the same physical signboard does not appear in multiple images.<br>
<b>Nighttime</b>: dataset primarily collected under nighttime conditions.<br>
<sup>‡</sup> TT100K contains only 10,000 images with signboards.<br>
<sup>¶</sup> 45 classes have more than 100 examples.<br>
<sup>⊺</sup> MVD contains only front and back signboard classes.<br>
<sup>⋄</sup> Only tightly annotated instances larger than 30 px are counted.<br>
<sup>§</sup> Video frames covering only 15,630 unique signs.
</sub>

## Results

>Table 2: Signbaord Detection on the INTSD.


| Model | mAP@50 | mAP@50:95 | FPS | Total Params (M) | Trainable Params (M) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN | 62.60 | 43.22 | 23.38 | 41.50 | 41.50 |
| DAI-Net | 87.18 | 62.56 | 20.15 | 49.83 | 49.83 |
| YOLOv12-L | 82.84 | 64.93 | 59.08 | 26.48 | 26.48 |
| GOLD-YOLO-L | 88.70 | 72.11 | 42.64 | 74.99 | 74.99 |
| YOLO-LLTS | 90.00 | 73.65 | 56.34 | 9.87 | 9.87 |
| YOLOv10-L | 90.00 | 75.81 | 64.39 | 25.83 | 25.83 |
| YOLOv8 | 90.13 | 77.21 | **83.71** | 11.14 | 11.14 |
| YOLO-TS | 90.82 | 77.27 | 62.52 | 23.39 | 23.39 |
| **LENS-Net (ours)** | **94.46** | **81.56** | 78.11 | 11.18 | 11.18 |

>Table 3: Signbaord Classification on the INTSD.

| Model | A.P. | A.R. | Acc. | FPS | Total Params (M) | Trainable Params (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv10-L | 37.24 | 26.51 | 70.32 | 64.37 | 25.83 | 25.83 |
| YOLOv12-L | 45.70 | 39.60 | 67.66 | 59.14 | 26.48 | 26.48 |
| BLIP | 49.33 | 47.81 | 69.90 | 75.37 | 4060.87 | 8.93 |
| CLIP | 65.25 | 68.11 | 82.49 | 72.37 | 434.04 | 12.85 |
| DeiT | 65.89 | 59.69 | 82.13 | 136.98 | 85.83 | 85.83 |
| Rishabh et al. | 74.49 | 69.98 | 88.21 | 60.25 | 26.87 | 26.85 |
| YOLO-TS | 75.08 | 74.43 | **89.70** | 63.36 | 23.39 | 23.39 |
| EfficientNet-B0 | 81.68 | 75.42 | 89.12 | **188.44** | 4.06 | 4.06 |
| **LENS-Net (ours)** | **85.09** | **79.32** | 88.38 | 64.33 | 453.54 | 25.93 |

## Requirements
Use the `requirements.txt` file to install all the necessary libraries. Execute the following command:

```bash
pip install -r requirements.txt
```

## Reproducing Training Results
- To run the detector use the following command:

```bash
python detector.py
```

- To run the classifier use the following command:

```bash
python classifier.py
```

## Running the Evaluation Script

To evaluate the model's performance run the following command:

```bash
python eval.py
```
## Citation
If you find this research work useful, please consider citing:

```bash
@article{mishra2025benchmarking,
  title={Benchmarking Nighttime Traffic Sign Recognition with Illumination-Adaptive Detection and Semantic Attribute Reasoning},
  author={Mishra, Aditya and Agarwal, Akshay and Lone, Haroon},
  journal={arXiv preprint arXiv:2511.17183},
  year={2025}
}
```

