"""Join Paddle's lowered PIR, emitted device code and MetaX runtime dispatches by JIT symbol."""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import islice
import json
import lzma
from pathlib import Path
import re


FUNCTION = re.compile(r"void\s+(?:__launch_bounds__\([^)]*\)\s+)?((fn_\w+?)_COND_\w+?__kernel)\(")
INTRINSIC = re.compile(r"\b(cinn_grid_reduce_(?!update_semaphore)\w+)\(")
OP = re.compile(r'^\([^)]*\) = "([^"]+)" \[id:(\d+)\]')
ORIGIN = re.compile(r'comp_op_name:"([^"]+)"')
FORWARD = {"pd_op.batch_norm", "pd_op.batch_norm_"}
PRIM = re.compile(r"\[Prim\] decomp op name (pd_op\.batch_norm_?)$")
LOWER = re.compile(r"Begin to lowering group: Group id: ([^,]+), func_name: (\w+)")
RUN = re.compile(r"\s(\d+) cinn_jit_instruction.cc:\d+\] (Start|End) Run: (\w+)")
LAUNCH = re.compile(r"\s(\d+) custom_device_util.cc:\d+\] Launching kernel on (\S+) Grid\(([^)]+)\) cooperative=([01]) Block\(([^)]+)\)")
NATIVE = re.compile(r"(Begin|End) run op ((?:pd_op\.)?batch_norm_?) kernel(?: in (.*)|\.)$")
BACKPROP = re.compile(r'comp_op_name:"pd_op\.batch_norm_+grad"')


def find_file(path):
    for suffix in ("", ".gz", ".xz"):
        candidate = Path(str(path) + suffix)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(path)


def open_bytes(path):
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    if path.suffix == ".xz":
        return lzma.open(path, "rb")
    return path.open("rb")


def source_symbols(path):
    symbols = defaultdict(list)
    current = None
    with open_bytes(path) as src:
        for n, raw in enumerate(src, 1):
            line = raw.decode().strip()
            definition = FUNCTION.search(line)
            if definition:
                symbol, host = definition.groups()
                current = dict(symbol=symbol, definition_line=n, grid_helpers={})
                symbols[host].append(current)
            elif current is not None:
                for helper in INTRINSIC.findall(line):
                    current["grid_helpers"].setdefault(helper, dict(line=n, text=line))
                if line == 'extern "C" {':
                    current = None
    if not symbols:
        raise ValueError(f"No generated device symbols in {path}")
    return symbols


def observe(path):
    lowered, dispatches = {}, defaultdict(list)
    native, prim = defaultdict(list), []
    active, group = {}, None
    with open_bytes(path) as log:
        for n, raw in enumerate(log, 1):
            if group is not None:
                if raw.startswith(b"("):
                    line = raw.decode().strip()
                    op = OP.match(line)
                    if op:
                        origin = ORIGIN.search(line)
                        if origin and origin[1] in FORWARD:
                            group["bn_forward_ops"].add(op[1])
                            group.setdefault("first_bn_forward_op", dict(line=n, text=line))
                            if op[1] == "pd_op.variance" and "axis:[0,2,3]" in line:
                                group["bn_variance"].append(dict(line=n, text=line))
                            if op[1] == "pd_op.assign_out_":
                                group.setdefault("running_stat_update", dict(line=n, text=line))
                        if BACKPROP.search(line):
                            group["bn_backward_ops"].add(op[1])
                            group.setdefault("first_bn_backward_op", dict(line=n, text=line))
                        if op[1] == "cinn_op.reduce_sum" and "axis:[0,2,3]" in line:
                            group["channel_sums"].append(dict(line=n, text=line))
                        continue
                group = None
            if b"Begin to lowering group: Group id:" in raw:
                match = LOWER.search(raw.decode())
                if not match:
                    raise ValueError(f"Unrecognized lowered group on line {n}")
                group = dict(group_id=match[1], line=n, bn_forward_ops=set(),
                             bn_backward_ops=set(), bn_variance=[], channel_sums=[])
                lowered[match[2]] = group
            elif b"cinn_jit_instruction.cc:" in raw and b" Run: " in raw:
                match = RUN.search(raw.decode())
                if not match:
                    continue
                tid, event, symbol = match.groups()
                if event == "Start":
                    if tid in active:
                        raise ValueError(f"Nested JIT launch on thread {tid} at line {n}")
                    active[tid] = dict(symbol=symbol, start=n, launches=[])
                else:
                    call = active.pop(tid)
                    if call["symbol"] != symbol or not call["launches"]:
                        raise ValueError(f"Unmatched kernel dispatch on line {n}")
                    for launch in call["launches"]:
                        launch.update(thread=tid, start_line=call["start"], end_line=n)
                        dispatches[symbol].append(launch)
            elif b"Launching kernel on " in raw and b"custom_device_util.cc:" in raw:
                match = LAUNCH.search(raw.decode())
                if not match:
                    raise ValueError(f"Unrecognized kernel launch on line {n}")
                tid, device, grid, cooperative, block = match.groups()
                active[tid]["launches"].append(dict(line=n, device=device, grid=grid, block=block,
                                                     cooperative=bool(int(cooperative))))
            elif b"phi_kernel_instruction.cc:" in raw and b"batch_norm" in raw and b" kernel" in raw:
                match = NATIVE.search(raw.decode().strip())
                if match:
                    native[match[1]].append(dict(line=n, text=raw.decode().strip()))
            elif b"[Prim] decomp op name pd_op.batch_norm" in raw and PRIM.search(raw.decode().strip()):
                prim.append(n)
    if active or not dispatches or len(native["Begin"]) != len(native["End"]):
        raise ValueError("Incomplete JIT or native BN runtime records")
    return lowered, dispatches, native, prim


def analyze(directory):
    runs = list(directory.glob("cinn-*"))
    if len(runs) != 1 or (directory / "trace.exit").read_text().strip() != "0":
        raise ValueError(f"Expected one successful trace in {directory}")
    run = runs[0]
    if not (run / "complete").is_file():
        raise ValueError(f"Incomplete run: {run}")
    log = find_file(run / "run.log")
    source = find_file(directory / "generated.cu")
    symbols = source_symbols(source)
    lowered, dispatches, native, prim = observe(log)
    info = json.loads((run / "data/run.json").read_text())
    counts, functions = Counter(), {}
    for symbol, launches in sorted(dispatches.items()):
        group = lowered[symbol]
        kernels = symbols[symbol]
        if len(kernels) != 1:
            raise ValueError(f"Device symbol ambiguous for {symbol}: {len(kernels)} candidates")
        kernel = kernels[0]
        forward_stats = bool(group["bn_variance"] and group["channel_sums"])
        has_helper = bool(kernel["grid_helpers"])
        for launch in launches:
            if launch["cooperative"] != has_helper:
                raise ValueError(f"Emitted grid helper and runtime launch disagree for {symbol}")
            counts["jit_launches"] += 1
            counts["cooperative_launches"] += int(launch["cooperative"])
            if forward_stats:
                counts["bn_forward_stats_launches"] += 1
                counts["bn_forward_stats_cooperative_launches"] += int(launch["cooperative"])
                counts["bn_forward_variances"] += len(group["bn_variance"])
            elif group["bn_backward_ops"]:
                counts["bn_backward_cooperative_launches"] += int(launch["cooperative"])
        functions[symbol] = {**group, "bn_forward_ops": sorted(group["bn_forward_ops"]),
                             "bn_backward_ops": sorted(group["bn_backward_ops"]),
                             "bn_forward_stats": forward_stats, "device_kernel": kernel, "launches": launches}
    return dict(task=info["task"], bn_forward_blacklist=info["bn_forward_blacklist"],
                run_log=str(log.relative_to(directory)), generated_source=source.name,
                jit_launches=counts["jit_launches"], cooperative_launches=counts["cooperative_launches"],
                bn_forward_stats_launches=counts["bn_forward_stats_launches"],
                bn_forward_stats_cooperative_launches=counts["bn_forward_stats_cooperative_launches"],
                bn_forward_variances=counts["bn_forward_variances"],
                bn_backward_cooperative_launches=counts["bn_backward_cooperative_launches"],
                prim_bn_forward_decomposition_lines=prim, native_bn_forward_kernel_calls=len(native["End"]),
                native_bn_forward_kernel_example={k:v[0] for k,v in native.items() if v}, functions=functions)


def quote_lines(path, numbers):
    previous = 0
    with open_bytes(path) as stream:
        for n in sorted(set(numbers)):
            line = next(islice(stream, n - previous - 1, None)).decode().rstrip()
            yield f"{n}: {line}"
            previous = n


def write_evidence(directory, result):
    functions = result["functions"].values()
    # Select the earliest actual call in each category so source and launch lines
    # refer to the same symbol, even when different layers share compiled code.
    selected = {}
    for group in functions:
        for call in group["launches"]:
            if group["bn_forward_stats"]:
                category = "BN forward statistics"
            elif group["bn_backward_ops"]:
                category = "BN backward provenance"
            elif group["bn_forward_ops"]:
                category = "Other BN forward operations"
            else:
                continue
            key = f"{category}, cooperative={int(call['cooperative'])}"
            if key not in selected or call["line"] < selected[key][1]["line"]:
                selected[key] = (group, call)
    log_lines = list(result["prim_bn_forward_decomposition_lines"][:1])
    source_lines = []
    for item in result["native_bn_forward_kernel_example"].values():
        log_lines.append(item["line"])
    notes = [f"JIT launch examples in {result['run_log']}"]
    for label, (group, call) in sorted(selected.items()):
        kernel = group["device_kernel"]
        notes.append(f"{label}: {kernel['symbol']}, launch at line {call['line']}")
        log_lines.extend((group["line"], call["start_line"], call["line"], call["end_line"]))
        for op in (group["channel_sums"][:1] + group["bn_variance"][:1]):
            log_lines.append(op["line"])
        for key in ("first_bn_forward_op", "first_bn_backward_op", "running_stat_update"):
            if key in group:
                log_lines.append(group[key]["line"])
        source_lines.append(kernel["definition_line"])
        source_lines.extend(op["line"] for op in kernel["grid_helpers"].values())
    notes += ["", result["run_log"], *quote_lines(directory / result["run_log"], log_lines)]
    notes += ["", result["generated_source"], *quote_lines(directory / result["generated_source"], source_lines)]
    (directory / "kernel-evidence.log").write_text("\n".join(notes) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = analyze(args.directory)
    (args.directory / "launch-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    write_evidence(args.directory, result)
    print(json.dumps({k:v for k,v in result.items() if isinstance(v, int)}))
