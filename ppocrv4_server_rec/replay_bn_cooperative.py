#!/usr/bin/env python3
"""Replay the captured BN forward kernel with controlled launch/sync/tiling changes.

No Paddle library is modified. The manually retiled kernel is a diagnostic,
not a replacement for the CINN scheduler or backward/full-training validation.
"""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    source = a.source.read_text()
    functions = list(re.finditer(r"__global__\s+void __launch_bounds__\([^)]*\) (\w+)\(", source))
    selected = [m for m in functions if "GE16385ll" in m.group(1) and "LE2147483647ll" in m.group(1)]
    assert len(selected) == 1
    selected = selected[0]
    end = source.find("__global__", selected.end())
    assert end > 0
    kernel = source[selected.start():end]
    assert "blockIdx.y < 4" in kernel
    retiled = re.sub(r"\b1024(ll)?\b", lambda m: "512" + (m.group(1) or ""), kernel)
    retiled = re.sub(r"\b4096(ll)?\b", lambda m: "1024" + (m.group(1) or ""), retiled)
    retiled = retiled.replace("blockIdx.y < 4", "blockIdx.y < 2")
    assert "4096" not in retiled and "blockIdx.y < 2" in retiled

    def variant(sync, retile):
        text = source[:selected.start()] + (retiled if retile else kernel) + source[end:]
        if sync:
            text = text.replace("#include <cuda_runtime.h>", "#include <cuda_runtime.h>\n#include <cooperative_groups.h>", 1)
            position = text.index("\n", text.index("#define CINN_GRID_REDUCE_IMPL")) + 1
            text = text[:position] + "  cooperative_groups::this_grid().sync();                                   \\\n" + text[position:]
        return text

    variants = {"original": (False, False), "sync": (True, False),
                "retile": (False, True), "retile-sync": (True, True)}
    for name, flags in variants.items():
        path = a.output / (name + ".cu")
        path.write_text(variant(*flags))
        cmd = ["/opt/maca/mxgpu_llvm/bin/mxcc", "-O3", "-std=c++17", "-w", "--fatbin",
               "--offload-arch=native", "-fvisibility=default", "-I/opt/maca/include",
               "-I/opt/maca/tools/cu-bridge/include", "-o", str(a.output / (name + ".co")), str(path)]
        with (a.output / (name + ".build.log")).open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    library = a.output / "probe_driver.so"
    cmd = ["c++", "-shared", "-fPIC", "-O2", "-I/opt/maca/tools/cu-bridge/include",
           "-I/opt/maca/include", "-I/opt/maca/include/mcr", "-I/opt/maca/include/mcd",
           str(Path(__file__).with_name("probe_cooperative_driver.cc")), "-L/opt/maca/lib",
           "-lruntime_cu", "-lsymbol_cu", "-Wl,-z,defs", "-o", str(library)]
    with (a.output / "driver.build.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    lib = C.CDLL(str(library))
    signatures = {
        "probe_driver_init": [C.POINTER(C.c_int), C.POINTER(C.c_int)],
        "probe_load": [C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)],
        "probe_alloc": [C.c_uint64, C.POINTER(C.c_uint64)],
        "probe_h2d": [C.c_uint64, C.c_void_p, C.c_uint64],
        "probe_d2h": [C.c_void_p, C.c_uint64, C.c_uint64],
        "probe_occupancy": [C.c_void_p, C.c_int, C.c_int, C.POINTER(C.c_int), C.POINTER(C.c_int)],
        "probe_launch": [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.POINTER(C.c_void_p), C.c_int],
        "probe_sync": [], "probe_free": [C.c_uint64], "probe_unload": [C.c_void_p],
    }
    for name, types in signatures.items():
        getattr(lib, name).argtypes = types
        getattr(lib, name).restype = C.c_int
    lib.probe_error.argtypes = [C.c_int]
    lib.probe_error.restype = C.c_char_p

    def check(status):
        if status:
            raise RuntimeError((status, lib.probe_error(status).decode()))

    cooperative, sm_count = C.c_int(), C.c_int()
    check(lib.probe_driver_init(C.byref(cooperative), C.byref(sm_count)))
    with np.load(a.fixture) as f:
        data = {k: f[k].copy() for k in f.files}
    x = data["x"]
    assert x.shape == (5, 128, 24, 160)
    ref = x.astype("float64")
    mean = ref.mean((0, 2, 3), keepdims=True)
    variance = ((ref - mean) ** 2).mean((0, 2, 3), keepdims=True)
    ref = ((ref - mean) / np.sqrt(variance + float(data["epsilon"])) *
           data["weight"].reshape(1, -1, 1, 1) + data["bias"].reshape(1, -1, 1, 1))
    # Arguments follow the exact captured kernel signature. Welford partials
    # have 3 FP32 members; scratch is zeroed equally for every comparison.
    arrays = [x, data["mean"], data["variance"], data["weight"], data["bias"],
              np.zeros(128, "float32"), np.zeros(1, "float32"), np.zeros(128, "float32"),
              np.zeros_like(x), np.zeros(512, "float32"), np.zeros((512, 3), "float32")]
    pointers = []
    for array in arrays:
        pointer = C.c_uint64()
        check(lib.probe_alloc(array.nbytes, C.byref(pointer)))
        pointers.append(pointer)
    batch, height = C.c_int32(5), C.c_int32(24)
    args = (C.c_void_p * 13)(*[C.cast(C.byref(v), C.c_void_p) for v in pointers],
                              C.cast(C.byref(batch), C.c_void_p), C.cast(C.byref(height), C.c_void_p))
    cases = [("ordinary-original", "original", 0, 4, 1024),
             ("cooperative-original", "original", 1, 4, 1024),
             ("cooperative-sync", "sync", 1, 4, 1024),
             ("ordinary-retile", "retile", 0, 2, 512),
             ("cooperative-retile", "retile", 1, 2, 512),
             ("cooperative-retile-sync", "retile-sync", 1, 2, 512)]
    results = []
    for name, variant_name, coop, blocks_y, threads in cases:
        module, function = C.c_void_p(), C.c_void_p()
        check(lib.probe_load(str(a.output / (variant_name + ".co")).encode(), selected.group(1).encode(), C.byref(module), C.byref(function)))
        active, registers = C.c_int(), C.c_int()
        check(lib.probe_occupancy(function, threads, 512, C.byref(active), C.byref(registers)))
        row = {"case": name, "grid": [128, blocks_y, 1], "threads": threads,
               "registers": registers.value, "active_blocks_per_sm": active.value,
               "resident_limit": active.value * sm_count.value, "steps": []}
        for repeat in range(5):
            for pointer, array in zip(pointers, arrays):
                check(lib.probe_h2d(pointer, array.ctypes.data, array.nbytes))
            status = lib.probe_launch(function, 128, blocks_y, threads, 512, args, coop)
            step = {"repeat": repeat + 1, "launch_status": status,
                    "launch_error": lib.probe_error(status).decode(), "relative_l2": None}
            if status == 0:
                check(lib.probe_sync())
                out = np.empty_like(x)
                check(lib.probe_d2h(out.ctypes.data, pointers[8], out.nbytes))
                finite = bool(np.isfinite(out).all())
                step.update(finite=finite, nonfinite=int((~np.isfinite(out)).sum()),
                            sha256=hashlib.sha256(out.tobytes()).hexdigest())
                if finite:
                    step["relative_l2"] = float(np.linalg.norm(out.astype("float64") - ref) / np.linalg.norm(ref))
                    step["max_abs"] = float(np.max(np.abs(out.astype("float64") - ref)))
            row["steps"].append(step)
            print(name, json.dumps(step), flush=True)
            if status: break
        results.append(row)
        check(lib.probe_unload(module))
    for pointer in pointers:
        check(lib.probe_free(pointer))
    result = {"driver_cooperative_attribute": cooperative.value, "sm_count": sm_count.value,
              "fixture_sha256": hashlib.sha256(a.fixture.read_bytes()).hexdigest(),
              "original_source_sha256": hashlib.sha256(a.source.read_bytes()).hexdigest(),
              "kernel": selected.group(1), "cases": results,
              "scope": "Isolated captured BN forward kernel, manually retiled; not a framework patch or backward/full-training test."}
    (a.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
