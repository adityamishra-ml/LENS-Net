# LENS-Net: Learned Enhancement & Nodal-Semantic Network
> Navigating in the Dark: A Multimodal Framework and Dataset for Nighttime Traffic Sign Recognition [CVPR 2026]
>  [Publication](adityamishra-ml.github.io/homepage) | [arXiv](https://arxiv.org/abs/2511.17183)

## Introduction
> Traffic signboards are vital for road safety and intelligent transportation systems, enabling navigation and autonomous driving. Yet, recognizing traffic signs at night remains challenging due to visual noise and scarcity of public nighttime datasets. Despite advances in vision architectures, existing methods struggle with robustness under low illumination and fail to leverage complementary mutlimodal cues effectively. To overcome these limitations, firstly, we introduce INTSD, a large-scale dataset comprising street-level night-time images of traffic signboards collected across diverse regions of India. The dataset spans 41 traffic signboard classes captured under varying lighting and weather conditions, providing a comprehensive benchmark for both detection and classification tasks. To benchmark INTSD for night-time sign recognition, we conduct extensive evaluations using state-of-the-art detection and classification models. Secondly, we propose LENS-Net, which integrates an adaptive image enhancement detector for joint illumination correction and sign localization, followed by a structured multimodal CLIP-GCNN classifier that leverages cross-modal attention and graph-based reasoning for robust and semantically consistent recognition. Our method surpasses existing frameworks, with ablation studies confirming the effectiveness of its key components. The dataset and code for LENS-Net is publicly available for research.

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
@inproceedings{mishra2025subject,
  title={Subject Representation Learning from EEG using Graph Convolutional Variational Autoencoders},
  author={Mishra, Aditya and Samin, Ahnaf Mozib and Etemad, Ali and Hashemi, Javad},
  booktitle={ICASSP 2025-2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={1--5},
  year={2025},
  organization={IEEE}
}
```

## Acknowledgement
This research was supported by [Mitacs GRI 2024](https://www.mitacs.ca/our-programs/globalink-research-internship-students/) program.

