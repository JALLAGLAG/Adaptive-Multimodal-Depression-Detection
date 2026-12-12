# Adaptive Multimodal Depression Detection

## Authors

- Achraf Jallaglag
- My Abdelouahed Sabri
- Ali Yahyaouy
- Abdellah Aarab

## Overview

This repository provides a preliminary implementation of the research framework described in:

**An Adaptive Multimodal Deep Learning Framework for Depression Detection via Modality-Level Attention Fusion**

The proposed framework integrates four complementary modalities through an adaptive attention-based fusion mechanism for depression detection.

## Model Architecture

- **Audio:** Acoustic feature extraction and BiLSTM encoding.
- **Visual:** VGG16, DenseNet201, dual-backbone attention, and BiLSTM encoding.
- **Behavioral:** Facial Action Units, head pose, and gaze representations.
- **Textual:** Pre-trained BERT-based representations.
- **Multimodal Fusion:** Adaptive modality-level attention.
- **Classification:** Fully connected neural network.

## Datasets

The framework is designed for the following benchmark datasets:

- DAIC-WOZ
- Extended DAIC (E-DAIC)

Both datasets are available to the scientific community upon formal request through the official University of Southern California platform:

https://dcapswoz.ict.usc.edu/

Access is subject to the respective data-use and confidentiality agreements.

## Installation

Python 3.10 or later is recommended.

`pip install -r requirements.txt`

## Model Verification

`python smoke_test.py`

## Training

Prepare the authorized dataset features locally according to the input specifications.

`python train.py /private/path/features.npz --mode attention --seed 42`

## Reproducibility

The implementation supports attention-based fusion, early fusion, late fusion, and modality ablation experiments.

The recommended random seeds are 42, 123, 2024, 3407, and 999.

## Data and Model Availability

This repository contains implementation code only. Original datasets, trained model weights, and participant-level predictions are not distributed.

## Repository Status

**Version:** 0.1.0

This preliminary research implementation is under development. Dataset-specific preprocessing, experimental configurations, and cross-dataset evaluation procedures remain subject to final verification. Reproduction of the manuscript results has not yet been established.

## Intended Use

This framework is intended exclusively for scientific research and is not a clinical diagnostic tool.
