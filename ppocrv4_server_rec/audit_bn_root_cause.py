#!/usr/bin/env python3
"""Check capability-gate and shape-boundary evidence without requiring Paddle."""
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
    assert len(records) == 8
    reference = json.loads((root.parent / "bn-confirmation-2026-12-09/cinn-fixed-code/result.json").read_text())
    for name in ["capability-false-1", "capability-false-2", "capability-false-3"]:
        assert records[name]["fixture_sha256"] == records["baseline-grid-on"]["fixture_sha256"]
    for key in ["fixture_sha256", "input_sha256", "upstream_gradient_sha256"]:
        assert records["above-threshold"][key] == records["above-threshold-capability-false"][key]
    assert records["below-threshold"]["shape"] == [5, 128, 20, 160]
    assert records["above-threshold"]["shape"] == [5, 128, 21, 160]
    keys = ["before_backward", "input_gradient", "weight_gradient", "bias_gradient"]
    rows = {}
    for name, record in records.items():
        launch = json.loads((root / (name + "-launch.json")).read_text())
        assert launch["exit_code"] == 0, name
        assert record["flags"]["FLAGS_cinn_enable_grid_reduce"] == "1", name
        assert record["entry_sha256"] == reference["entry_sha256"], name
        marker = "BN_CAPABILITY_PROBE:" in (root / (name + ".log")).read_text()
        assert marker == (launch["ld_preload"] is not None), name
        for step in record["steps"]:
            assert step["input_unchanged_after_forward"], name
            assert step["output_unchanged_after_backward"], name
        rows[name] = {
            "shape": record["shape"],
            "fixture_sha256": record["fixture_sha256"],
            "capability_probe_called": marker,
            "grid_reduce_flag": record["flags"]["FLAGS_cinn_enable_grid_reduce"],
            "relative_l2": {key: [step[key]["relative_l2"] for step in record["steps"]] for key in keys},
            "nonfinite_forward": [step["before_backward"]["nonfinite"] for step in record["steps"]],
        }
        if name in ["baseline-grid-on", "above-threshold"]:
            assert record["steps"][0]["before_backward"]["relative_l2"] > 0.2, name
            assert max(rows[name]["nonfinite_forward"]) > 0, name
        else:
            assert all(value is not None and value < 1e-6 for values in rows[name]["relative_l2"].values() for value in values), name
        if name.startswith("capability-false-"):
            assert record["input_sha256"] == reference["input_sha256"], name
            for step in record["steps"]:
                for key in keys:
                    assert step[key]["sha256"] == reference["steps"][0][key]["sha256"], (name, key)
    generated = {}
    for directory in sorted(root.glob("*-generated")):
        generated[directory.name] = {}
        for path in sorted(directory.glob("*.cu")):
            source = path.read_text()
            kernels = source[source.index("__global__"):]
            generated[directory.name][path.name] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "grid_reduce_calls": kernels.count("cinn_grid_reduce_"),
            }
    assert any(v["grid_reduce_calls"] > 0 for v in generated["baseline-grid-on-generated"].values())
    assert all(v["grid_reduce_calls"] == 0 for v in generated["capability-false-1-generated"].values())
    source = json.loads((root / "source-audit.json").read_text())
    assert all(v["identical_to_wheel_reported_commit"] for v in source["sources"].values())
    assert source["runtime_source_matches_captured_compiler_input"]
    shape_checks = {}
    for kind in ["stem", "backbone"]:
        path = root / (kind + "-capability-false-serial.json")
        if path.exists():
            record = json.loads(path.read_text())
            assert record["native_bn"] is False
            assert record["flags"]["FLAGS_cinn_enable_grid_reduce"] == "1"
            assert len(record["steps"]) == 6
            metrics = [value for step in record["steps"] for value in step.values() if isinstance(value, dict)]
            forwards = [value for step in record["steps"] for key, value in step.items()
                        if isinstance(value, dict) and key != "input_gradient"]
            gradients = [step["input_gradient"] for step in record["steps"]]
            shape_checks[kind] = {
                "completed": True,
                "all_finite": all(value["finite"] for value in metrics),
                "max_forward_relative_l2": max(value["relative_l2"] for value in forwards)
                if all(value["finite"] for value in forwards) else None,
                "max_input_gradient_relative_l2": max(value["relative_l2"] for value in gradients)
                if all(value["finite"] for value in gradients) else None,
            }
        else:
            shape_checks[kind] = {"completed": False}
    result = {
        "bn_capability_and_boundary_checks_passed": True,
        "capability_validation_method": "Process-local LD_PRELOAD override of Target capability query; no Paddle library replacement.",
        "framework_patch_installed": False,
        "full_training_revalidated": False,
        "cases": rows,
        "generated": generated,
        "real_multiscale_checks": shape_checks,
    }
    (root / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"bn_checks_passed": True, "case_count": len(records), "real_multiscale_checks": shape_checks}))


if __name__ == "__main__":
    main()
