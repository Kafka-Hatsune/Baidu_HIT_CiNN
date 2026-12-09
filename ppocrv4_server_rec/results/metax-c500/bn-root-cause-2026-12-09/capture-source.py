"""Capture source provenance and prepare, but do not apply, the capability fix."""
from pathlib import Path
import subprocess
import json
import hashlib
import difflib

r = Path(__file__).resolve().parent
repo = Path("/data/Paddle-Metax/Paddle")
wheel = "e104051d09bb378120fd2416a02bb4b03b0d10b7"
files = {
    "batch_norm_decomp.h": ("paddle/fluid/primitive/decomp_rule/decomp_rule/composite.h", [(270, 354)]),
    "target.cc": ("paddle/cinn/common/target.cc", [(541, 578)]),
    "op_lowering_impl.cc": ("paddle/cinn/hlir/framework/pir/op_lowering_impl.cc", [(141, 154)]),
    "group_tile_config.cc": ("paddle/cinn/ir/group_schedule/config/group_tile_config.cc", [(960, 1049)]),
    "tile_first_general_tactic.cc": ("paddle/cinn/ir/group_schedule/tactic/tile_first_general_tactic.cc", [(119, 131), (181, 241)]),
    "replace_cross_block_reduction.cc": ("paddle/cinn/optim/replace_cross_block_reduction.cc", [(186, 229), (232, 268)]),
    "codegen_device_util.cc": ("paddle/cinn/backends/codegen_device_util.cc", [(188, 195), (277, 295)]),
    "cuda-runtime.cuh": ("paddle/cinn/runtime/cuda/cinn_cuda_runtime_source.cuh", [(1019, 1033)]),
    "custom_device_util.cc": ("paddle/cinn/runtime/custom_device/custom_device_util.cc", [(23, 45), (69, 88)]),
    "cuda_util.cc": ("paddle/cinn/runtime/cuda/cuda_util.cc", [(153, 204)]),
}
evidence = {
    "wheel_reported_commit": wheel,
    "source_head": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
    "sources": {},
}
for name, (rel, ranges) in files.items():
    p = repo / rel
    lines = p.read_text().splitlines()
    text = str(p) + "\n" + "\n\n".join(
        "\n".join(f"{i+1}: {lines[i]}" for i in range(a-1, b)) for a, b in ranges
    ) + "\n"
    (r / (name + ".excerpt.txt")).write_text(text)
    old = subprocess.check_output(["git", "-C", str(repo), "show", wheel + ":" + rel])
    evidence["sources"][rel] = {
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "identical_to_wheel_reported_commit": old == p.read_bytes(),
    }
for rel, a, b in [("cinn/runtime/cinn_runtime.cc", 56, 85), ("cinn/compiler/compiler.cc", 783, 814)]:
    p = repo.parent / rel
    lines = p.read_text().splitlines()
    (r / (p.name + ".excerpt.txt")).write_text(
        str(p) + "\n" + "\n".join(f"{i+1}: {lines[i]}" for i in range(a-1, b)) + "\n"
    )
for commit in ["853a4666f44", "2cd86ea55f"]:
    data = subprocess.check_output([
        "git", "-C", str(repo), "show", commit, "--", "paddle/cinn/common/target.cc",
        "paddle/cinn/optim/replace_cross_block_reduction.cc",
        "paddle/cinn/runtime/cuda/cinn_cuda_runtime_source.cuh",
        "paddle/cinn/backends/codegen_device_util.cc",
    ])
    (r / (commit + ".diff")).write_bytes(data)
lib = Path("/opt/conda/envs/metax/lib/python3.12/site-packages/paddle/libs/libcinnapi.so")
evidence["cinn_library"] = {"path": str(lib), "sha256": hashlib.sha256(lib.read_bytes()).hexdigest()}
cmd = ["objdump", "-d", "--disassemble=_ZN4cinn6common32GetSupportsCooperativeLaunchImplENS0_16CustomDeviceArchE", str(lib)]
(r / "installed-capability-disassembly.txt").write_bytes(subprocess.check_output(cmd))
runtime = (repo.parent / "cinn/compiler/compiler.cc").read_text().split('R"MACA_SOURCE(', 1)[1].split(')MACA_SOURCE";', 1)[0]
prior = r.parent / "bn-confirmation-2026-12-09/cinn-code-generated/cinn_metax_2492339_0.cu"
evidence["runtime_source_matches_captured_compiler_input"] = prior.read_text().startswith(runtime + "\n")
(r / "source-audit.json").write_text(json.dumps(evidence, indent=2) + "\n")
old = (repo / "paddle/cinn/common/target.cc").read_text()
new = old.replace(
    "bool GetSupportsCooperativeLaunchImpl(CustomDeviceArch) { return true; }",
    "// The custom-device launch path does not yet provide cooperative dispatch\n"
    "// and matching grid synchronization. Do not schedule cross-block reductions\n"
    "// until the complete runtime contract is implemented.\n"
    "bool GetSupportsCooperativeLaunchImpl(CustomDeviceArch) { return false; }",
)
assert new != old
(r / "custom-device-cooperative-capability.patch").write_text("".join(difflib.unified_diff(
    old.splitlines(True), new.splitlines(True),
    fromfile="a/paddle/cinn/common/target.cc", tofile="b/paddle/cinn/common/target.cc",
)))
print(json.dumps(evidence, indent=2))
