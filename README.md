# LENS-Net: Learned Enhancement & Nodal-Semantic Network
> Navigating in the Dark: A Multimodal Framework and Dataset for Nighttime Traffic Sign Recognition [CVPR 2026]
>  [Publication](adityamishra-ml.github.io/homepage) | [arXiv](https://arxiv.org/abs/2511.17183)

## Introduction
> Traffic sign recognition (TSR) degrades sharply at night, yet existing benchmarks are predominantly daytime, and synthetic day-to-night translation fails to reproduce headlight glare, motion blur, sensor noise, and underexposure. We introduce INTSD, an Indian nighttime traffic sign dataset of 11,016 street-level images with 14,044 annotated instances across 41 classes, collected on urban and rural roads with six consumer-grade sensors under varied illumination and weather. INTSD includes distractor classes (advertisement boards, tampered and ambiguous signs) that commonly cause false recognitions, together with per-image degradation attributes. We benchmark contemporary detectors and classifiers and provide LENS-Net, which couples an end-to-end adaptive illumination-enhancement module with detection, and a classifier that fuses vision-language representations with soft shape and color attribute reasoning. Cross-domain experiments show that models trained only on daytime Indian signs fail at night, with detection mAP@50 collapsing to about 5%, whereas adding INTSD restores it to over 91\%, even when controlling for training data volume. INTSD thus supplies training and validation signal that daytime data cannot. The [dataset](https://huggingface.co/datasets/SIR-Lab/INTSD) are publicly available.

## Model Architecture
![](images/LENS-Net.jpeg)
>The proposed LENS-Net model .....

## Predictions
![](images/pred1.jpeg)
>blah blah blah.

## INTSD v/s Other Datasets
>Table 1: Overview of traffic sign datasets. ‡ TT100K has only 10000 images with signboard in it. §video-frames covering only 15,630
unique signs. ¶45 classes have more than 100 examples. ⊺ The MVD data set only contains front and back signboard classes. † signifies if
the dataset contains more than 50% night-time images.
| Dataset   |  Images | Classes |   Signs | Attributes                                                   | Region  | Boxes | Unique | Heavily Night-time† |
| --------- | ------: | ------: | ------: | ------------------------------------------------------------ | ------- | :---: | :----: | :-----------------: |
| **INTSD** |   6,004 |      41 |  14,044 | tampered, blur, glare, advertisements, MTSD attributes       | India   |   ✓   |    ✗   |          ✓          |
| MTSD      | 105,830 |     400 | 354,154 | occluded, exterior, dummy, out-of-frame, included, ambiguous | Global  |   ✓   |    ✓   |          ✗          |
| TT100K‡   | 100,000 |    221¶ |  26,349 | ✗                                                            | China   |   ✓   |    ✓   |          ✗          |
| MVD⊥      |  20,000 |       2 | 174,541 | ✗                                                            | Global  |   ✓   |    ✓   |          ✗          |
| BDD100K   | 100,000 |       1 | 343,777 | ✗                                                            | USA     |   ✓   |    ✗   |          ✗          |
| GTSDB     |     900 |      43 |     852 | ✗                                                            | Germany |   ✓   |    ✗   |          ✗          |
| RTSD§     | 179,138 |     156 | 104,358 | ✗                                                            | Russia  |   ✓   |    ✗   |          ✗          |
| STS       |   3,777 |      20 |   5,582 | ✗                                                            | Sweden  |   ✓   |    ✗   |          ✗          |
| LISA      |   6,610 |      47 |   7,855 | ✗                                                            | USA     |   ✓   |    ✗   |          ✗          |
| GTSRB     |       ✗ |      43 |  39,210 | ✗                                                            | Germany |   ✗   |    ✓   |          ✗          |
| BelgiumTS |       ✗ |     108 |   8,851 | ✗                                                            | Belgium |   ✗   |    ✗   |          ✗          |


## Results

>Table 2: Signbaord Detection on the INTSD.

| Model           | mAP@50 (%)                              | mAP@50:95 (%)                             | 
|-----------------|-----------------------------------------|-------------------------------------------|
| **Faster-RCNN** | 62.60                                   | 43.22                                     |
| **DAI-Net**     | 87.18                                   | 62.56                                     | 
| **YOLOv8**      | 90.13                                   | 77.21                                     | 
| **YOLO-TS**     | 90.77                                   | 77.27                                     | 
| **LENS-Net**    | **92.56**                               | **79.54**                                 | 

>Table 3: Signbaord Classification on the INTSD.

| Model                  | A.P. (%)                         | A.R. (%)                                  | 
|------------------------|----------------------------------|-------------------------------------------|
| **BLIP**               | 49.33                            | 47.81                                     |
| **CLIP**               | 65.25                            | 68.11                                     |  
| **DeIT**               | 65.89                            | 59.69                                     | 
| **Rishabh et al.**     | 70.49                            | 66.99                                     | 
| **LENS-Net**           | **78.89**                        | **75.56**                                 | 


>Ablation study on the impact of major components in LENS-Net for TSR on INSTD.
![](images/ablation.jpeg)

## Requirements
Use the `requirements.txt` file to install all the necessary libraries. Execute the following command:

```bash
pip install -r requirements.txt
```

## Data Pre-processing
- The first step is data preparation. Begin by downloading the dataset, ensuring the folder structure remains unaltered. The dataset can be obtained from the [ERP-CORE repository](https://osf.io/thsqg/). Within the `data_preparation` directory, the `create_dataset.py` script processes the data to generate a Pickle file containing all examples, along with their corresponding subject and task labels. You can execute the script using the following command:

```bash
python erp_core.py
```

- Use the `sleepedfx.py` in the `SleepEDFx` folder for pre-processing the [SleepEDFx](https://www.physionet.org/content/sleep-edfx/1.0.0/) database. It can be implemented by the following command:

```bash
python sleepedfx.py
```

## Reproducing Training Results

The `gc_vase` directory contains code for the GC-VASE variant and the `ft_gc_vase` directory contains the subject adaptive fine-tuned version of GC-VASE using adapters and attention layers.

- To train the GC-VASE model run the following command:

```bash
python train.py --sub_contra_s_enabled 1 --task_contra_t_enabled 1 --latent_permute_s_enabled 1 --latent_permute_t_enabled 1 
```

- To train the GC-VASE model without contrastive learning run the following command:

```bash
python train.py --latent_permute_s_enabled 1 --latent_permute_t_enabled 1 
```

- To train the GC-VASE model with Autoencoder (AE replacing VAE) run the following command:

```bash
python train.py --recon_enabled 1 
```
- To train the GC-VASE model with a single latent space run the following command:

```bash
python train-org.py --sub_cross_s_enabled 1 --task_cross_t_enabled 1 --epochs 1 
```

- To train the GC-VASE model without GCNN layers, edit the `split_model.py` and change the number of GCNN layers to `0`.

## Running the Evaluation Script

To evaluate the model's performance run the following command:

```bash
python eval.py --model_path model-name.pt --data_dir ./ --data_line simple 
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

