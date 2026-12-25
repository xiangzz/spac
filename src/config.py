"""Global experiment constants and deterministic key generation."""

import hashlib
import os

# Reproducibility
SEED = 42

# Model parameters
MLP_INPUT_DIM = 64
MLP_HIDDEN_DIM = 128
MLP_OUTPUT_DIM = 10
MLP_NUM_LAYERS = 6

RESNET_NUM_CLASSES = 10
RESNET_INPUT_CHANNELS = 3
RESNET_INPUT_SIZE = 32

SMALL_CNN_NUM_CLASSES = 10
SMALL_CNN_INPUT_CHANNELS = 3
SMALL_CNN_CHANNELS = [16, 32, 64]

TRANSFORMER_DIM = 64
TRANSFORMER_HEADS = 4
TRANSFORMER_LAYERS = 6
TRANSFORMER_SEQ_LEN = 16
TRANSFORMER_NUM_CLASSES = 10

VIT_IMAGE_SIZE = 32
VIT_PATCH_SIZE = 4
VIT_DIM = 64
VIT_HEADS = 4
VIT_LAYERS = 6
VIT_MLP_DIM = 256
VIT_NUM_CLASSES = 10

# Distributed topology depths
TOPOLOGY_DEPTHS = [3, 5, 10]

# Quantization presets
QUANT_CONFIGS = {
    "fp32": {"mode": "fp32"},
    "fp16": {"mode": "fp16"},
    "int8": {"mode": "int8", "num_bits": 8},
}

EXP3_QUANT_MODES = ["fp16", "int8", "mixed"]

# Task tolerance and protocol setup
DELTA_TASK = 1e-3
HMAC_KEY_LEN = 32

# Experiment setup
EXP_NUM_SAMPLES = 200
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def generate_key(seed: int = None) -> bytes:
    """Generate a deterministic HMAC key when a seed is provided."""
    if seed is None:
        return os.urandom(HMAC_KEY_LEN)
    return hashlib.sha256(seed.to_bytes(8, "big")).digest()[:HMAC_KEY_LEN]
