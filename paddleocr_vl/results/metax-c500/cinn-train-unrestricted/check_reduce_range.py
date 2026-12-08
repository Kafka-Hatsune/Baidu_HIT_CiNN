"""Check the archived OCR reduction's channel domain using integer IR indices."""

import argparse
import ast
import itertools
import operator
import re
import sys
from pathlib import Path


TRACE = Path(__file__).with_name("reduce-range.log")
INTEGER_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Mod: operator.mod, ast.Div: operator.floordiv, ast.Lt: operator.lt,
}


def integer(node, axes):
    if isinstance(node, ast.Name):
        return axes[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.BinOp):
        left, right = integer(node.left, axes), integer(node.right, axes)
        if isinstance(node.op, (ast.Div, ast.Mod)) and (left < 0 or right <= 0):
            raise ValueError("Expected nonnegative division with a positive divisor")
        return INTEGER_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, right = integer(node.left, axes), integer(node.comparators[0], axes)
        return INTEGER_OPS[type(node.ops[0])](left, right)
    raise ValueError("Unsupported index or predicate in OCR trace")


def loads(node, axes):
    if isinstance(node, ast.Subscript):
        indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        yield node.value.id, tuple(integer(index, axes) for index in indices)
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "float32" and all(
                isinstance(arg, ast.Constant) for arg in node.args):
            return
        if not isinstance(node.func, ast.Name) or node.func.id != "select":
            raise ValueError("Unsupported call in OCR trace")
        predicate, yes, no = node.args
        yield from loads(yes if integer(predicate, axes) else no, axes)
    else:
        for child in ast.iter_child_nodes(node):
            yield from loads(child, axes)


def accesses(block):
    """Enumerate demanded subscripts of one store in the recorded serial loop nest."""
    if re.search(r"\b(?:if|else)\b", block):
        raise ValueError("Statement guards require inspection of their enclosing blocks")
    extents = dict(re.findall(r"serial for \((\w+), 0ll, (\d+)ll\)", block))
    stores = re.findall(r"([\w, ]+) = axis\.bind\(([^)]+)\)\s*(?:\{\s*)?"
                        r"(\w+)\[([^\]]+)\] = (.+)", block)
    (axes, loops, dest, output_axes, rhs), = [s for s in stores if not s[2].endswith("__reduce_init")]
    rhs = ast.parse(re.sub(r"(?<=\d)(?:ll|f)\b", "", rhs), mode="eval").body
    ranges = [range(int(extents[loop])) for loop in loops.split(", ")]
    for values in itertools.product(*ranges):
        env = dict(zip(axes.strip().split(", "), values))
        output = tuple(env[axis] for axis in output_axes.split(", "))
        for tensor, indices in loads(rhs, env):
            yield dest, output, tensor, indices


def interval(values):
    if not values:
        return "none"
    if len(values) != max(values) - min(values) + 1:
        return str(sorted(values))
    return f"{min(values)}..{max(values)}"


def check(trace):
    blocks = re.split(r"(?m)(?=^I\d{4} )", trace.read_text())
    upstream, = (b for b in blocks if "RRTransform Upstream is" in b)
    before, = (b for b in blocks if "RRTransform Downstream is" in b)
    after, = (b for b in blocks if "RRTransform After Replace Downstream Load" in b)
    producers = [b for b in blocks if "After Tmp Transform, upstream is" in b]
    # var's channel is axis 2. var_2's corresponding channel is its last axis.
    domain = {idx[2] for _, _, tensor, idx in accesses(upstream) if tensor == "var"}
    original = {idx[-1] for _, _, tensor, idx in accesses(before) if tensor == "var_2"}
    if not original or not domain or len(producers) != 3:
        raise ValueError("Expected the archived three-use OCR reduction")
    print(f"Original producer channels: {interval(domain)}")
    print(f"Before: demanded channels {interval(original)}, outside {interval(original - domain)}")
    used = {(tensor, idx) for _, _, tensor, idx in accesses(after)}
    failed = bool(original - domain)
    for block in producers:
        reads = [(dest, output, idx[2]) for dest, output, tensor, idx in accesses(block)
                 if tensor == "var"]
        if not reads:
            raise ValueError("Expected the reduction to read var")
        channels = {c for _, _, c in reads}
        demanded = {c for dest, output, c in reads if (dest, output) in used}
        if not demanded:
            raise ValueError("Unable to match a producer to the final consumer")
        print(f"{reads[0][0]}: computed {interval(channels)}, "
              f"outside {interval(channels - domain)}, consumer uses {interval(demanded)}")
        failed |= bool(channels - domain)
    print("FAIL: reduction exceeds original channel domain" if failed else "PASS: channels in range")
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="?", type=Path, default=TRACE,
                        help="one OCR TransformReduceLoopRange invocation in the archived format")
    try:
        sys.exit(check(parser.parse_args().trace))
    except (ValueError, KeyError, IndexError, AttributeError, SyntaxError, OSError) as error:
        print(f"INCONCLUSIVE: {error}", file=sys.stderr)
        sys.exit(2)
