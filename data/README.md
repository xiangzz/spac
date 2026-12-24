# Datasets

Raw datasets are excluded from this repository to keep the clone lightweight.

## CIFAR-10

The ViT and ResNet-18 CIFAR-10 experiments load test samples via `torchvision.datasets.CIFAR10` from `data/cifar10/`.
You can download it automatically using:

```bash
python -c "from torchvision.datasets import CIFAR10; CIFAR10(root=\"data/cifar10\", train=False, download=True)"
```

Expected path:

```text
data/cifar10/cifar-10-batches-py/
```

Synthetic Gaussian-vector experiments (MLP) require no external dataset.
