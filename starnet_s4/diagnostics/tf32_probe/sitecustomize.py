"""Record minibatches and optimizer inputs around the native training entry."""
import atexit
import hashlib
import json
import os
from pathlib import Path
import sys


def install():
    import numpy as np
    import paddle

    directory = Path(os.environ["TF32_AUDIT_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    batches = (directory / f"batches-{pid}.jsonl").open("x", buffering=1)
    updates = (directory / f"updates-{pid}.jsonl").open("x", buffering=1)
    metadata = {
        "pid": pid, "argv": sys.argv, "paddle": paddle.__version__,
        "source_entry_sha256": hashlib.sha256(Path(sys.argv[0]).read_bytes()).hexdigest(),
        "environment": {k: v for k, v in os.environ.items()
                        if k.startswith(("FLAGS_", "MCDNN_", "NVIDIA_"))
                        or k in ("CINN_TRAIN_SEED", "CUDA_VISIBLE_DEVICES")},
    }
    (directory / f"environment-{pid}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    original_iter = paddle.io.DataLoader.__iter__
    loaders, seen_optimizers, optimizers = {}, set(), []
    state = {"batch_ordinal": -1, "updates": 0, "depth": 0}

    def tensors(value, prefix=""):
        if isinstance(value, (paddle.Tensor, np.ndarray)):
            array = np.ascontiguousarray(value.numpy() if isinstance(value, paddle.Tensor) else value)
            yield {"key": prefix, "shape": list(array.shape), "dtype": str(array.dtype),
                   "sha256": hashlib.sha256(array.view(np.uint8)).hexdigest()}
        elif isinstance(value, dict):
            for key in sorted(value):
                yield from tensors(value[key], prefix + "/" + str(key))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                yield from tensors(item, prefix + "/" + str(index))
        else:
            yield {"key": prefix, "value": str(value)}

    def capture_initial(optimizer, phase):
        if id(optimizer) in seen_optimizers:
            return
        params = optimizer._parameter_list
        if params and isinstance(params[0], dict):
            params = [param for group in params for param in group["params"]]
        shapes = list(tensors(params))
        digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
        initial = {"optimizer": type(optimizer).__name__, "sha256": digest, "parameters": shapes,
                   "phase": phase, "parameter_names": [param.name for param in params],
                   "stop_gradient": [bool(param.stop_gradient) for param in params]}
        (directory / f"initial-parameters-{pid}-{len(seen_optimizers)}.json").write_text(
            json.dumps(initial, indent=2) + "\n")
        seen_optimizers.add(id(optimizer))

    def wrap_init(original):
        def init(optimizer, *args, **kwargs):
            original(optimizer, *args, **kwargs)
            if all(existing is not optimizer for existing in optimizers):
                optimizers.append(optimizer)
        return init

    class ObservedIterator:
        def __init__(self, original, loader_id, dataset):
            self.original, self.loader_id, self.dataset = original, loader_id, dataset

        def __iter__(self):
            return self

        def __next__(self):
            batch = next(self.original)
            for optimizer in optimizers:
                capture_initial(optimizer, "before_first_batch_yield")
            state["batch_ordinal"] += 1
            record = {"ordinal": state["batch_ordinal"], "loader": self.loader_id,
                      "dataset": self.dataset, "tensors": list(tensors(batch))}
            batches.write(json.dumps(record) + "\n")
            return batch

        def __getattr__(self, name):
            return getattr(self.original, name)

    def observe_iter(loader):
        key = id(loader)
        if key not in loaders:
            loaders[key] = len(loaders)
        dataset = type(loader.dataset).__module__ + "." + type(loader.dataset).__name__
        return ObservedIterator(original_iter(loader), loaders[key], dataset)

    def wrap_step(original):
        def step(optimizer, *args, **kwargs):
            outer = state["depth"] == 0
            if outer:
                capture_initial(optimizer, "before_first_update_fallback")
                updates.write(json.dumps({"step": state["updates"], "batch_ordinal": state["batch_ordinal"],
                                          "lr_used": float(optimizer.get_lr())}) + "\n")
                state["updates"] += 1
            state["depth"] += 1
            try:
                return original(optimizer, *args, **kwargs)
            finally:
                state["depth"] -= 1
        return step

    paddle.io.DataLoader.__iter__ = observe_iter
    classes = set()
    for value in vars(paddle.optimizer).values():
        if isinstance(value, type) and issubclass(value, paddle.optimizer.Optimizer):
            classes.add(value)
    for cls in classes:
        if "__init__" in cls.__dict__:
            cls.__init__ = wrap_init(cls.__init__)
        if "step" in cls.__dict__:
            cls.step = wrap_step(cls.step)
    atexit.register(updates.close)
    atexit.register(batches.close)


if os.environ.get("TF32_AUDIT_DIR") and Path(sys.argv[0]).name == "train.py":
    install()

