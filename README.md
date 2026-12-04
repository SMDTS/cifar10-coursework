# CIFAR-10 Image Classification: Architecture, Regularisation and Model Capacity

**PUSL3123 – AI and Machine Learning · W1: Set Exercises · Group 118**

This repository contains the code for four controlled experiments on the
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset, investigating how network
architecture, regularisation, data augmentation and model complexity affect image classification:

| Exercise | Topic |
|---|---|
| 1 | Multi-Layer Perceptron (MLP) with three trainable layers |
| 2 | Convolutional Neural Network (CNN) with three trainable layers, compared with the MLP |
| 3 | Dropout and data augmentation applied to the CNN |
| 4 | Effect of CNN width and depth |

## Team

| Member | Student ID | Main responsibilities |
|---|---|---|
| Subasinghe Subasinghe | 10965570 | Repository owner; shared data pipeline and training loop; augmentation experiment; final notebook runs; report assembly |
| Welmillage Anuda | 10965154 | Exercise 1 MLP; Exercise 4 model, width study and graphs |
| Wasalawanni Kamalarathna | 10965411 | Exercise 2 CNN and MLP vs CNN comparison; Exercise 4 depth study |
| G. Thevasangeeth | 10965582 | Exercise 3 dropout experiment and regularisation comparison |

## Repository structure

```
cifar10-coursework/
├── notebooks/            FINAL submission notebooks (self-contained, run on Google Colab)
│   ├── Exercise1_MLP.ipynb
│   ├── Exercise2_CNN.ipynb
│   ├── Exercise3_Regularisation.ipynb
│   └── Exercise4_Width_and_Depth.ipynb
├── src/                  shared Python modules used by the script-based version
│   ├── config.py         shared settings (seed, epochs, batch size, learning rate, ...)
│   ├── data.py           CIFAR-10 loading, fixed train/validation split, augmentation
│   ├── train.py          training loop, evaluation, best-checkpoint selection
│   ├── utils.py          parameter counts, plots, saving/loading results
│   └── models/           MLP, CNN, CNN + dropout, configurable-width/depth CNN
├── experiments/          one script per experiment, plus comparison and plotting scripts
├── results/              results of the earlier script-based version of the project
│                         (metrics .json, tables .csv, figures .png) and the Colab
│                         notebooks used to run those scripts
├── requirements.txt
└── README.md
```

### Which version is which?

The project was developed in two stages:

1. **Script-based version (development).** The code was first built as shared Python modules
   (`src/`) and experiment scripts (`experiments/`), developed on separate branches and merged
   through reviewed pull requests. These scripts were run on Google Colab using the notebooks in
   the **`results/`** folder, and their outputs are stored there as well.
2. **Notebook version (final submission).** For submission, the code was consolidated into four
   self-contained notebooks in the **`notebooks/`** folder in the repository root, one per
   exercise. Each notebook contains its own dataset preparation, model implementation, training
   and evaluation, so it runs on its own. **All results reported in the coursework report come
   from these notebooks.**

The two versions use the same data split, preprocessing, training settings and models. Their
results agree to within one percentage point.

## Experimental setup

| Setting | Value |
|---|---|
| Data split | 45,000 training / 5,000 validation (from the official 50,000 training images, fixed seed) / 10,000 test |
| Preprocessing | Tensor conversion and per-channel normalisation |
| Loss | Cross-entropy |
| Optimiser | Adam, learning rate 0.001 |
| Batch size | 128 |
| Epochs | 30 |
| Model selection | Weights from the epoch with the highest validation accuracy |
| Seed | 42, with deterministic cuDNN settings |
| Hardware | Google Colab GPU runtime (NVIDIA T4) |

The test set is used only for the final evaluation of each trained model (Exercises 1–3). It is
never used for training, tuning or model selection, and Exercise 4 uses the validation set only.

## Results

| Model | Parameters | Train acc | Val acc | Test acc |
|---|---|---|---|---|
| MLP | 1,707,274 | 78.02% | 52.58% | 52.54% |
| Baseline CNN | 157,578 | 86.80% | 73.04% | 72.23% |
| CNN + dropout | 157,578 | 92.67% | 78.20% | 77.68% |
| CNN + data augmentation | 157,578 | 78.44% | 75.72% | 76.32% |

| Exercise 4 variant | Kernels per layer | Parameters | Val acc |
|---|---|---|---|
| Width: narrow | 32 → 64 | 60,362 | 71.68% |
| Width: medium (= baseline) | 64 → 128 | 157,578 | 73.04% |
| Width: wide | 128 → 256 | 462,602 | 72.52% |
| Depth: 3 conv layers | 64 → 128 → 256 | 411,786 | 76.36% |
| Depth: 4 conv layers | 64 → 128 → 256 → 512 | 1,571,466 | 77.98% |

## How to run

### Final notebooks (recommended)

1. Open a notebook from `notebooks/` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Select **Runtime → Run all**. CIFAR-10 (about 170 MB) downloads automatically.

Each notebook saves its metrics, tables and figures to a `results/` folder in its working
directory.

### Script-based version

```bash
git clone https://github.com/SMDTS/cifar10-coursework.git
cd cifar10-coursework
pip install -r requirements.txt

python -m experiments.run_mlp                       # Exercise 1
python -m experiments.run_cnn                       # Exercise 2
python -m experiments.run_dropout                   # Exercise 3: dropout
python -m experiments.run_augment                   # Exercise 3: augmentation
python -m experiments.run_capacity --study width    # Exercise 4: width
python -m experiments.run_capacity --study depth    # Exercise 4: depth

python -m experiments.compare_mlp_cnn               # comparison tables and figures
python -m experiments.compare_regularisation
python -m experiments.compare_capacity
```

Run the commands from the repository root. A GPU is strongly recommended; on a CPU, each model
takes hours to train.

## Requirements

Python 3.10–3.13 with:

```
torch
torchvision
numpy
matplotlib
pandas
```
