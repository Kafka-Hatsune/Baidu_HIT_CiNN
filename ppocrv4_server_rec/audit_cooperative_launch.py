#!/usr/bin/env python3
"""Audit archived C500 cooperative-launch and captured BN forward experiments."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    root = parser.parse_args().results
    # MACA writes a diagnostic before the expected oversized-launch error.
    lines = (root / "probe.jsonl").read_text().splitlines()
    probe = [json.loads(line) for line in lines if line.startswith("{")]
    devices = [row for row in probe if row["kind"] == "device"]
    assert len(devices) == 1
    device = devices[0]
    assert device["cooperative_attribute"] == device["cooperative_property"] == 1
    micro = {}
    for name, synced, cooperative in [
        ("ordinary_without_sync", False, False),
        ("cooperative_without_sync", False, True),
        ("cooperative_with_sync", True, True),
    ]:
        rows = [row for row in probe if row.get("case") == name]
        assert len(rows) == 5, name
        for row in rows:
            assert row["launch_status"] == row["sync_status"] == 0, name
            assert row["valid_grid_blocks"] == (row["blocks"] if cooperative else 0), name
            assert (row["bad_sums"] == 0) if synced else (row["bad_sums"] > 0), name
        micro[name] = {"repeats": len(rows), "bad_sums": [row["bad_sums"] for row in rows]}
    oversized = [row for row in probe if row.get("case") == "bn_grid_cooperative_with_sync"]
    assert len(oversized) == 1
    assert oversized[0]["launch_status"] == 720
    assert oversized[0]["blocks"] > oversized[0]["resident_limit"]

    replay = json.loads((root / "replay-linked/result.json").read_text())
    assert replay["driver_cooperative_attribute"] == 1
    assert replay["sm_count"] == device["sm_count"] == 104
    assert replay["fixture_sha256"] == "71276a62a5ac3065320b1222f3b99dcc8dfa69e872ae4c534846beeb2da1b2a7"
    captured = root.parent / "bn-confirmation-2026-12-09/cinn-code-generated/cinn_metax_2492339_0.cu"
    original = root / "replay-linked/original.cu"
    assert captured.read_bytes() == original.read_bytes()
    assert hashlib.sha256(original.read_bytes()).hexdigest() == replay["original_source_sha256"]
    cases = {case["case"]: case for case in replay["cases"]}
    assert len(cases) == 6
    summaries = {}
    for name, case in cases.items():
        blocks = math.prod(case["grid"])
        assert case["resident_limit"] == case["active_blocks_per_sm"] * replay["sm_count"]
        steps = case["steps"]
        if name in ["cooperative-original", "cooperative-sync"]:
            assert len(steps) == 1 and steps[0]["launch_status"] == 720, name
            assert blocks == 512 and case["resident_limit"] == 208, name
            assert steps[0]["relative_l2"] is None, name
        else:
            assert len(steps) == 5, name
            assert all(step["launch_status"] == 0 and step["finite"] for step in steps), name
            errors = [step["relative_l2"] for step in steps]
            if name == "cooperative-retile-sync":
                assert max(errors) < 1e-6, name
                assert len({step["sha256"] for step in steps}) == 1, name
            else:
                assert min(errors) > 0.1, name
            if "retile" in name:
                assert blocks == 256 <= case["resident_limit"] == 416, name
        summaries[name] = {
            "blocks": blocks,
            "threads": case["threads"],
            "registers": case["registers"],
            "resident_limit": case["resident_limit"],
            "launch_status": [step["launch_status"] for step in steps],
            "relative_l2": [step["relative_l2"] for step in steps],
        }
    evidence = json.loads((root / "source-evidence.json").read_text())
    assert evidence["files"][0]["sha256"] == evidence["scheduler_reported_installed_commit_sha256"]
    assert evidence["paddle_source_status"] == ""
    model = Path(__file__).resolve().parent
    for name, sha256 in evidence["scripts_sha256"].items():
        assert hashlib.sha256((model / name).read_bytes()).hexdigest() == sha256, name
    result = {
        "checks_passed": True,
        "device": device,
        "micro": micro,
        "bn_forward": summaries,
        "scope": replay["scope"],
        "framework_patch_installed": False,
        "backward_revalidated_with_cooperative_launch": False,
        "full_training_revalidated": False,
    }
    (root / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"checks_passed": True, "bn_cases": len(cases),
                      "corrected_forward_relative_l2": summaries["cooperative-retile-sync"]["relative_l2"]}))


if __name__ == "__main__":
    main()
