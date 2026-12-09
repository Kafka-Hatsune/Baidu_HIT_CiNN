#!/usr/bin/env python3
"""Summarize the archived BN controls and check evidence consistency."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    records = {
        path.parent.name: json.loads(path.read_text())
        for path in sorted(root.glob("*/result.json"))
    }
    baseline = records["eager"]
    scripts = {
        hashlib.sha256((root / name).read_bytes()).hexdigest(): name
        for name in ["initial-probe.py", "explicit-backend-probe.py"]
    }
    invalid_controls = {"pir-dynamic", "prim-dynamic"}
    rows = {}
    metrics = ("before_backward", "input_gradient", "weight_gradient", "bias_gradient")
    for name, record in records.items():
        assert record["fixture_sha256"] == baseline["fixture_sha256"], name
        assert record["entry_sha256"] in scripts, name
        if record["input"] == "real":
            assert record["input_sha256"] == baseline["input_sha256"], name
            assert record["upstream_gradient_sha256"] == baseline["upstream_gradient_sha256"], name
        assert len(record["steps"]) == 3, name
        assert all(step["input_unchanged_after_forward"] for step in record["steps"]), name
        assert all(step.get("output_unchanged_after_backward", True) for step in record["steps"]), name
        log = (root / (name + ".log")).read_text()
        compiled = "Compiling subgraph with CINN backend" in log
        if name in ["pir-explicit", "prim-explicit", "pir-centered", "eager"]:
            assert not compiled, name
        else:
            assert compiled, name
        rows[name] = {
            "script": scripts[record["entry_sha256"]],
            "cinn_pass_observed": compiled,
            "valid_as_named_backend_control": name not in invalid_controls,
            "grid_reduce_environment": record["flags"].get("FLAGS_cinn_enable_grid_reduce", "default"),
            "relative_l2": {
                key: [step[key]["relative_l2"] for step in record["steps"]]
                for key in metrics if key in record["steps"][0]
            },
            "forward_nonfinite": [step["before_backward"]["nonfinite"] for step in record["steps"]],
        }
    controls = [
        "eager", "pir-explicit", "prim-explicit", "pir-centered",
        "cinn-fixed", "cinn-fixed-code", "cinn-native-bn",
        "cinn-no-grid-1", "cinn-no-grid-2", "cinn-no-grid-3", "cinn-centered-no-grid",
    ]
    for name in controls:
        for values in rows[name]["relative_l2"].values():
            assert all(value is not None and value < 1e-6 for value in values), name
    for name in ["cinn-no-grid-1", "cinn-no-grid-2", "cinn-no-grid-3"]:
        assert records[name]["flags"]["FLAGS_cinn_enable_grid_reduce"] == "0", name
        for step in records[name]["steps"]:
            for key in metrics:
                assert step[key]["sha256"] == records["cinn-fixed-code"]["steps"][0][key]["sha256"], (name, key)
    assert rows["cinn-explicit"]["relative_l2"]["before_backward"][0] > 0.2
    assert max(rows["cinn-explicit"]["forward_nonfinite"]) > 0
    assert all(value > 0.01 for value in rows["cinn-explicit-forward-only"]["relative_l2"]["before_backward"])
    kernel_counts = {}
    for directory in sorted(root.glob("*-generated")):
        kernel_counts[directory.name] = {}
        for path in sorted(directory.glob("*.cu")):
            source = path.read_text()
            kernels = source[source.index("__global__"):]
            kernel_counts[directory.name][path.name] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "grid_reduce_calls": kernels.count("cinn_grid_reduce_"),
                "semaphore_calls": kernels.count("cinn_grid_reduce_update_semaphore"),
                "block_y_mentions": kernels.count("blockIdx.y"),
            }
    dynamic = kernel_counts["cinn-code-generated"]
    assert any(value["grid_reduce_calls"] for value in dynamic.values())
    assert all(value["semaphore_calls"] == 0 for value in dynamic.values())
    assert all(value["grid_reduce_calls"] == 0 for value in kernel_counts["cinn-no-grid-1-generated"].values())
    result = {
        "checks_passed": True,
        "fixture_sha256": baseline["fixture_sha256"],
        "case_count": len(rows),
        "excluded_phi_controls": sorted(invalid_controls),
        "exclusion_reason": "Initial to_static calls omitted backend; installed Paddle defaults to CINN.",
        "healthy_control_relative_l2_limit": 1e-6,
        "no_grid_matches_fixed_all_tested_output_and_gradient_hashes": True,
        "cases": rows,
        "generated_kernel_counts": kernel_counts,
        "scope": "BN forward and backward fixture; no full-training claim for the grid-reduce workaround.",
    }
    (root / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"checks_passed": True, "case_count": len(rows), "healthy_controls": len(controls)}))


if __name__ == "__main__":
    main()
