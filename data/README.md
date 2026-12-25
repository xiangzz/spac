# CIFAR-10 data

Run this once at the repository root in the environment used for the experiments.

```bash
python -c "from torchvision.datasets import CIFAR10; CIFAR10(root='data/cifar10', train=True, download=True); CIFAR10(root='data/cifar10', train=False, download=False)"
```

Torchvision verifies and unpacks the training and test files into `data/cifar10/cifar-10-batches-py/`. The root argument is the **parent** of that directory. An existing extraction at `data/cifar-10-batches-py/` is also recognized by the numerical suite when the preferred path is absent. For all runners use the preferred path. Data and downloaded archives are ignored by Git.

- C5 calibrates on training indices 0–1023. C7 compares independent executions on indices 1024–1151.
- W1 full evaluation uses test indices 0–9999. The ResNet CPU timing study uses the first 100 test examples per class. The checkpoint and stride choices used test data. See the [model card](../spac/assets/model_card.json).
- The [separately trained ViT](../results/rq3_encoding_contract/vit_validation_20261225/selection.json) uses 45,000 fitting and 5,000 validation images from the official training split. Calibration uses the first 1,024 fitting images. Testing uses all 10,000 test indices at both depths.
- Unit tests, synthetic inputs and [plot regeneration](../scripts/reproduce_all_figures.py) work without CIFAR-10.

See [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) for the required run order and output locations.
