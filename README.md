# Quantum Measurement Embeddings: Engineering Feature Space Beyond Single-Qubit Projections

Reference implementation (PennyLane + JAX) and pretrained checkpoints for Quantum Measurement Embeddings (QME) on 10-class Fashion-MNIST, covering Euclidean (`U`) vs. L2-normalized (`N`) metric training across canonical multi-qubit Pauli readout families (`FCS`, `BACS`, `FACS`) and finite-shot evaluation.

## Setup

```bash
pip install -r requirements.txt
```

Fashion-MNIST is downloaded automatically on first run into `qme/fashion-mnist` (or specify `--data-dir`).

## Evaluation

Evaluate the pretrained 10-seed checkpoints (`L = 4`, `d = 7`, 64 circuit parameters) under exact expectations (Prototype, 5-NN, Ridge, and unnormalized excess margin):

```bash
python evaluate_qme.py --checkpoint checkpoints/fmnist_l4_k10.npz
```

Include finite-shot prototype evaluation across commuting measurement groups:

```bash
python evaluate_qme.py --checkpoint checkpoints/fmnist_l4_k10.npz --shots 300 1000 4000
```

## Training

Train a single seed from scratch (30 epochs, batch size 32, Adam `lr = 1e-3`, margin `0.5`):

```bash
python train_qme.py --geometry FCS --mode N --seed 0 --output checkpoints/fcs_n_seed0.npz
python evaluate_qme.py --checkpoint checkpoints/fcs_n_seed0.npz --shots 300 1000 4000
```

Optional arguments include `--layers {4,5}` and `--lambda_reg` for inverse-norm regularization during normalized training.
