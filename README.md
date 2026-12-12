# Adaptive Multimodal Depression Detection

**Version:** 0.1.0  
**Language:** Python  
**Framework:** PyTorch  
**Research Area:** Artificial Intelligence, Multimodal Deep Learning, Digital Mental Health

## Authors

- Achraf Jallaglag
- My Abdelouahed Sabri
- Ali Yahyaouy
- Abdellah Aarab

## Overview

This repository provides a research implementation associated with the manuscript entitled:

**An Adaptive Multimodal Deep Learning Framework for Depression Detection via Modality-Level Attention Fusion**

The proposed framework integrates acoustic, visual, behavioral, and textual information through an adaptive modality-level attention mechanism to investigate automated depression detection from multimodal interview data.

The architecture combines modality-specific feature extraction, temporal modeling, latent-space projection, and adaptive multimodal fusion.

## Main Features

- Four-modality deep learning architecture.
- Modality-specific feature extraction.
- Bidirectional Long Short-Term Memory (BiLSTM) encoders.
- Dual-backbone visual attention.
- Adaptive modality-level attention fusion.
- Hybrid focal loss and weighted binary cross-entropy.
- Early and late fusion baselines.
- Unimodal and multimodal ablation experiments.
- Reproducible experimental configurations.

## Model Architecture

| Modality | Feature extraction and encoding | Embedding dimension |
|---|---|---:|
| Audio | MFCC, Log-Mel, acoustic descriptors, BiLSTM | 256 |
| Visual | VGG16, DenseNet201, attention, BiLSTM | 512 |
| Behavioral | Facial Action Units, head pose, gaze | 198 |
| Textual | Pre-trained BERT representations | 768 |
| Multimodal fusion | Adaptive modality-level attention | 256 |

The modality-specific representations are projected into a shared latent space before adaptive attention-based fusion and binary classification.

## Datasets

The research framework is designed for two benchmark datasets:

- **DAIC-WOZ:** Distress Analysis Interview Corpus – Wizard of Oz.
- **E-DAIC:** Extended Distress Analysis Interview Corpus.

Both datasets are available to the scientific community upon formal request through the University of Southern California (USC), Institute for Creative Technologies.

**Official dataset website:**

https://dcapswoz.ict.usc.edu/

Access to these datasets is subject to approval by the dataset providers and acceptance of the applicable data-use and confidentiality agreements.

The associated study relies exclusively on previously collected research data. No new participants were recruited, and no additional interviews or human data were collected.

## Repository Structure

| File | Description |
|---|---|
| `model.py` | Multimodal architecture and attention-based fusion |
| `preprocessing.py` | Modality-specific feature processing |
| `train.py` | Model training, validation, and evaluation |
| `smoke_test.py` | Architecture verification using synthetic data |
| `requirements.txt` | Required Python dependencies |
| `CITATION.cff` | Scientific citation metadata |
| `README.md` | Repository documentation |
| `.gitignore` | Exclusion of restricted data and model artifacts |

## Installation

Python 3.10 or later is recommended.

Clone the repository:

`git clone https://github.com/JALLAGLAG/Adaptive-Multimodal-Depression-Detection.git`

Navigate to the project directory:

`cd Adaptive-Multimodal-Depression-Detection`

Install the required dependencies:

`pip install -r requirements.txt`

## Model Verification

Run the synthetic architecture test:

`python smoke_test.py`

## Data Preparation

Authorized dataset features must be prepared locally in NPZ format, with the following fields:

| Field | Description |
|---|---|
| `participant_id` | Unique participant identifier |
| `phq8` | PHQ-8 score |
| `split` | Training, validation, or test partition |
| `audio` | Acoustic feature sequences |
| `visual` | Visual feature sequences |
| `visual2` | Optional complementary visual features |
| `behavioral` | Behavioral feature representations |
| `text` | Textual feature representations |

Participant-level partitioning must be performed before segmentation to prevent data leakage. Normalization parameters must be estimated exclusively from the training partition.

## Model Training

Train the attention-based multimodal framework:

`python train.py /private/path/features.npz --mode attention --seed 42`

### Early Fusion

`python train.py /private/path/features.npz --mode early --seed 42`

### Late Fusion

`python train.py /private/path/features.npz --mode late --seed 42`

### Text-Only Ablation

`python train.py /private/path/features.npz --modalities 3 --seed 42`

## Experimental Reproducibility

The experimental protocol considers five independent random seeds:

`42, 123, 2024, 3407, 999`

Classification thresholds are selected using the validation partition and subsequently fixed for test evaluation.

This software release is a research reimplementation of the proposed framework. Exact reproduction of the manuscript results has not yet been verified. Dataset-specific preprocessing and cross-dataset evaluation require further implementation and verification.

## Data and Model Availability

This repository distributes implementation code only.

The original DAIC-WOZ and E-DAIC datasets, trained model checkpoints, model weights, and participant-level predictions are not publicly distributed.

Researchers interested in accessing the datasets must submit an independent request through the official USC platform and comply with the corresponding data-use agreements.

## Software Version

- **Release:** 0.1.0
- **Programming language:** Python
- **Deep learning framework:** PyTorch
- **Release year:** 2026

## Citation

If you use this repository in your research, please cite the associated manuscript:

Jallaglag, A., Sabri, M. A., Yahyaouy, A., & Aarab, A. *An Adaptive Multimodal Deep Learning Framework for Depression Detection via Modality-Level Attention Fusion.*

Additional citation metadata is provided in the `CITATION.cff` file.

## Acknowledgments

The authors acknowledge the University of Southern California, Institute for Creative Technologies, and the researchers responsible for developing and maintaining the DAIC-WOZ and E-DAIC datasets.

## Intended Use

This implementation is intended exclusively for scientific and academic research. It is not intended to serve as a clinical diagnostic tool or replace professional mental health assessment.
