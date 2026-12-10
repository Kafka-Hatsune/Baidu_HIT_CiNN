"""Time synchronized windows of PaddleOCR training on device-resident real batches."""
from collections import Counter
import hashlib
import math
import time

import paddle


def measure_training(loader, model, loss_class, optimizer, lr_scheduler):
    available = Counter(tuple(row["shapes"][0]) for row in loader.spec["rows"])
    per_shape = min(24, min(available.values()))
    counts = Counter()
    batches, hashes = [], []
    for batch in loader:
        shape = tuple(batch[0].shape)
        if counts[shape] < per_shape:
            batches.append(batch)
            hashes.append(loader.seen[-1])
            counts[shape] += 1
        if len(batches) == per_shape * len(available):
            break
    if len(batches) != per_shape * len(available):
        raise ValueError("Incomplete set of training shapes")
    images = sum(batch[0].shape[0] for batch in batches)

    def window():
        paddle.device.synchronize()
        start = time.perf_counter()
        for batch in batches:
            predictions = model(batch[0], data=batch[1:])
            losses = loss_class(predictions, batch)
            losses["loss"].backward()
            optimizer.step()
            optimizer.clear_grad()
            lr_scheduler.step()
        paddle.device.synchronize()
        seconds = time.perf_counter() - start
        last_loss = float(losses["loss"].item())
        if not math.isfinite(last_loss):
            raise ValueError(f"Nonfinite loss at window end: {last_loss}")
        return {"seconds": seconds, "images_per_second": images / seconds, "last_loss": last_loss}

    warmup = window()
    print("BENCHMARK_WARM " + str(warmup), flush=True)
    windows = [window() for _ in range(3)]
    return {
        "steps_per_window": len(batches),
        "images_per_window": images,
        "shape_counts": [{"shape": list(shape), "batches": counts[shape]} for shape in sorted(counts)],
        "input_stream_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(),
        "warmup": warmup,
        "windows": windows,
        "images_per_second": images * len(windows) / sum(w["seconds"] for w in windows),
    }
