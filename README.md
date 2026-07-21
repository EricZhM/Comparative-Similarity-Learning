# Comparative Similarity Learning

This is a minimal public CSL-Full example extracted from the research workspace.

CSL learns a multi-class classifier from anchor-conditioned comparative supervision. For each anchor, the high-comparative branch has a higher probability of containing a same-class sample than the low-comparative branch. The model uses comparative ranking, soft calibration, class-prior regularization, and entropy regularization to recover latent class structure.

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python train.py
```

With explicit parameters:

```bash
python train.py \
  --dataset mnist \
  --rho-high 0.8 \
  --rho-low 0.2 \
  --epochs 40 \
  --seed 0
```

## Quick Check

```bash
python train.py \
  --dataset mnist \
  --epochs 1 \
  --steps-per-epoch 2 \
  --batch-size 32 \
  --device cpu
```

Metrics are saved to `outputs/metrics.csv`.

## Files

- `train.py`: command-line entry point and CSL-Full training loop.
- `csl/data.py`: torchvision dataset loading and comparative triplet sampling.
- `csl/model.py`: small CNN for MNIST-style grayscale images.
- `csl/loss.py`: pair similarity, soft comparative loss, ranking loss, prior loss, and entropy loss.
- `csl/utils.py`: seeding, device selection, and Hungarian ACC/NMI/ARI evaluation.
