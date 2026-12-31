# Does a quantum layer improve medical image classification?

Code and results for the paper *Does a quantum layer improve medical image classification? A controlled comparison with same-size classical layers using a pretrained vision transformer*.

A simulated eight-qubit circuit is added to a linear classifier on the features of a vision transformer. It is then replaced by classical layers with the same number of parameters, while everything else stays the same. The experiments use BreastMNIST, BloodMNIST and PneumoniaMNIST. In these experiments the quantum layer gave no consistent benefit over the classical controls.

## Contents

| Path | What it is |
| --- | --- |
| `get_data.py` | Downloads the MedMNIST files and resumes broken downloads |
| `run_experiments.py` | Quantum circuit, classification heads, training and statistics |
| `run_resnet18.py` | ResNet-18 comparison |
| `extra_checks.py` | t intervals, linear + cosine against linear, and the similar-image checks |
| `results_main/` | Main experiment (fine-tuned ViT-B/16) |
| `results_resnet18/` | ResNet-18 comparison |
| `results_small_data/` | Training-set size experiment (frozen DINO ViT-B/16) |

Each result folder has `all_seeds.csv` (one row per run) and `summary.csv` (mean and standard deviation). `quantum_vs_others.csv` and `cnn_comparison.csv` hold the AUC differences with their 95% bootstrap intervals.

## How it works

A pretrained network turns each image into a feature vector, which is cached on disk. Every head is then trained on the same features, with all seeds trained at the same time. The quantum circuit is a noiseless state-vector simulation written in PyTorch.

The best epoch, the learning rate and the decision threshold are chosen on validation data only. Training and validation images that are near-copies of test images are removed.

### Model names in the code

The first four heads differ only in the middle layer, which has 8 inputs, 8 outputs and 72 parameters.

| Code | Paper | Middle layer |
| --- | --- | --- |
| `quantum` | quantum only | 8 qubits, 3 layers, a CNOT ring followed by trainable rotations |
| `no_entangle` | no entanglement only | the same circuit without the CNOT gates |
| `cosine` | cosine only | `cos(Mx + m)` |
| `tanh` | tanh only | `tanh(Mx + m)` |

A `linear+` prefix adds a linear path over all features. `linear+quantum` is the main model. Two more heads serve as references: `linear` (linear classifier on the features) and `old_fixed` (the fixed, untrained circuit on 14 x 14 images).

### ResNet-18 comparison

`run_resnet18.py` reuses `run_experiments.py`, so the images, splits, near-copy removal and seeds are handled the same way. Two settings differ so that the convolutional network is trained fairly:

1. The last layer of ResNet-18 gets the same higher learning rate as the new layer of the transformer.
2. Four fine-tuning rates are tried on the first network, and the one with the best validation AUC is used.

## Installation

The experiments were run with Python 3.10, PyTorch 2.8.0 (CUDA 12.6) on Windows 11, with an NVIDIA GeForce RTX 4060 (8 GB) and 16 GB of memory.

```bash
python -m venv venv
venv\Scripts\activate          # Linux or macOS: source venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

To check the installation without downloading any data:

```bash
python run_experiments.py --demo
```

The demo uses small digit images. Its numbers are not part of the paper.

## Reproducing the results

Run the commands from the repository folder, in this order.

```bash
# 1. Data (MedMNIST+, 224 x 224)
python get_data.py breastmnist bloodmnist pneumoniamnist

# 2. Main experiment
python run_experiments.py --finetune --data breastmnist bloodmnist pneumoniamnist

# 3. ResNet-18 comparison (needs the output of step 2)
python run_resnet18.py

# 4. Training-set size experiment
python run_experiments.py --data breastmnist bloodmnist pneumoniamnist --out results_small_data

# 5. Extra checks reported in the paper (needs the output of step 2)
python extra_checks.py
```

The scripts write into the result folders and replace the CSV files there, so copy them first if you want to compare. Pretrained weights are downloaded automatically by `timm`. Image features and predictions are saved as `.npz` files and are not included in this repository. Small numerical differences can occur on other hardware.

## Data

The datasets are not part of this repository and keep their own license terms. They come from [MedMNIST+](https://doi.org/10.5281/zenodo.10519652).

## License

The code is released under the [MIT License](LICENSE).