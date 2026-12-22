"""CPU initialization for PaddleScience's pinned EarthFormer ENSO configuration."""
import math
from collections import Counter

import numpy as np
import paddle
from paddle import nn


def _truncated_normal(rng, shape):
    # ppsci.utils.initializer.trunc_normal_(std=0.02) uses absolute bounds,
    # not multiples of the standard deviation. Resample instead of clipping.
    values = rng.normal(0.0, 0.02, shape)
    outside = np.abs(values) > 2.0
    while outside.any():
        values[outside] = rng.normal(0.0, 0.02, int(outside.sum()))
        outside = np.abs(values) > 2.0
    return values


def _parameter(rng, layer, name, shape):
    path, _, field = name.rpartition(".")
    if field == "relative_position_bias_table" or isinstance(layer, nn.Embedding):
        return "truncated_normal", _truncated_normal(rng, shape)
    if field == "bias" and isinstance(layer, (nn.Linear, nn.Conv2D, nn.LayerNorm, nn.GroupNorm)):
        return "zeros", np.zeros(shape)
    if field == "weight":
        if isinstance(layer, nn.LayerNorm):
            # cuboid_transformer_utils.apply_initialization explicitly zeroes gamma.
            return "zeros", np.zeros(shape)
        if isinstance(layer, nn.GroupNorm):
            return "ones", np.ones(shape)
        if isinstance(layer, nn.Linear):
            # Upstream kaiming_normal_(nonlinearity="linear", reverse=False)
            # uses shape[1] even for Paddle's [in_features, out_features] layout.
            std = 1.0 / math.sqrt(shape[1])
            return "linear_fan_in", rng.normal(0.0, std, shape)
        if isinstance(layer, nn.Conv2D):
            area = math.prod(shape[2:])
            if path.startswith(("initial_encoder.conv_block.", "final_decoder.conv_block.")):
                # reset_parameters visits the Sequential, not its children.
                # These three convolutions retain Paddle's default normal law.
                std = math.sqrt(2.0 / (shape[1] * area))
                return "conv_fan_in", rng.normal(0.0, std, shape)
            if path in ("final_decoder.upsample.conv", "decoder.upsample_layers.0.conv"):
                gain = math.sqrt(2.0 / (1.0 + 0.1**2))
                std = gain / math.sqrt(shape[0] * area)
                return "upsample_fan_out", rng.normal(0.0, std, shape)
    raise ValueError(f"Unknown EarthFormer initializer for {name} ({type(layer).__name__})")


def initialize(model, seed, checkpoint=None):
    """Replace every parameter before the device transfer, preserving model buffers."""
    if checkpoint is not None:
        missing, unexpected = model.set_state_dict(paddle.load(str(checkpoint)))
        if missing or unexpected:
            raise ValueError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        return {"method": "checkpoint"}

    rng = np.random.RandomState(seed)
    layers = dict(model.named_sublayers(include_self=True))
    rules = Counter()
    with paddle.no_grad():
        for name, param in sorted(model.named_parameters()):
            layer = layers[name.rpartition(".")[0]]
            rule, array = _parameter(rng, layer, name, tuple(param.shape))
            param.set_value(array.astype("float32"))
            rules[rule] += 1
    return {"method": "numpy_randomstate_v1", "seed": seed, "rules": dict(rules)}
