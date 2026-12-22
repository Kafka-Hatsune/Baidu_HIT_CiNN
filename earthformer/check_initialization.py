"""CPU-only reproducibility check for the pinned EarthFormer model."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parent
    seed = json.loads((root / "model_spec.json").read_text())["seed"]
    ps_dir = Path(os.environ["PADDLE_PSCI_DIR"])
    sys.path[:0] = [str(ps_dir / "test/cinn"), str(ps_dir)]
    import paddle
    from cases import earthformer
    from numpy_init import initialize

    paddle.set_device("cpu")
    expected = {
        "linear_fan_in": 50, "conv_fan_in": 3, "upsample_fan_out": 2,
        "truncated_normal": 17, "zeros": 91, "ones": 3,
    }

    def generate(paddle_seed, numpy_seed):
        paddle.seed(paddle_seed)
        np.random.seed(paddle_seed)
        model = earthformer.build_model()
        buffers = {name: x.numpy().copy() for name, x in model.named_buffers()}
        meta = initialize(model, numpy_seed)
        assert meta["rules"] == expected, meta
        for name, tensor in model.named_buffers():
            np.testing.assert_array_equal(tensor.numpy(), buffers[name])
        for name, param in model.named_parameters():
            values = param.numpy()
            assert np.isfinite(values).all(), name
            if name.endswith(".bias"):
                assert not values.any(), name
        digest = hashlib.sha256()
        for name, value in sorted(model.state_dict().items()):
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(value.numpy()).tobytes())
        return digest.hexdigest()

    original = generate(seed, seed)
    assert generate(seed + 1, seed) == original, "upstream RNG leaked into initialized state"
    assert generate(seed, seed + 1) != original, "NumPy seed has no effect"
    print(json.dumps(dict(seed=seed, rules=expected, weights_sha256=original,
                          numpy=np.__version__, paddle=paddle.__version__, ok=True)))


if __name__ == "__main__":
    main()
