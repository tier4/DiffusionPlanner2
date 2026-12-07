"""Autograd gradients that the TorchScript ONNX exporter can record.

The exporter (`torch.onnx.export(..., dynamo=False)`) cannot record autograd. During an
export, `onnx_traceable_grad` runs the gradient as a graph of plain tensor operations,
traced once with symbolic sizes and rewritten so that the batch size stays free.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable

import torch
from torch._decomp import core_aten_decompositions
from torch.fx.experimental.proxy_tensor import make_fx

_GRAPHS: dict[tuple[Hashable, str, torch.dtype], torch.fx.GraphModule] = {}
# Methods the ONNX tracer records with traced sizes (the aten calls get plain ints).
_SHAPE_METHODS = {
    torch.ops.aten.view.default: "reshape",
    torch.ops.aten._unsafe_view.default: "reshape",
    torch.ops.aten.expand.default: "expand",
}
# Functions the ONNX tracer records with traced sizes, for aten calls taking sizes.
_SIZED_FUNCTIONS = {
    torch.ops.aten.full.default: torch.full,
    torch.ops.aten.arange.start_step: torch.arange,
    torch.ops.aten.arange.default: torch.arange,
}
# Example batch and step sizes for tracing; no other axis has them, so they stay free.
_TRACE_BATCH = 7
_TRACE_STEPS = 11


def onnx_traceable_grad(
    function: Callable[..., torch.Tensor],
    inputs: tuple[torch.Tensor, ...],
    batch_like: torch.Tensor,
    key: Hashable,
) -> torch.Tensor:
    """Gradient of the scalar `function` for its first input.

    Args:
        function: Scalar function of `inputs`; everything else it uses must be
            constant for a given `key`.
        inputs: Tensors with the batch on axis 0 and the steps on axis 1.
        batch_like: A model input with the batch on axis 0. During an ONNX export the
            graph reads the batch size from it, so that the size stays free.
        key: Identifies `function` and its constants; the traced graph is cached per
            key, device and dtype.

    Returns:
        The gradient, shaped like `inputs[0]`.
    """
    if not torch.onnx.is_in_onnx_export():
        return torch.func.grad(function)(*inputs)
    cache_key = (key, str(inputs[0].device), inputs[0].dtype)
    graph = _GRAPHS.get(cache_key)
    if graph is None:
        graph = _trace(function, inputs, batch_like)
        _GRAPHS[cache_key] = graph
    return graph(*inputs, batch_like)


def _trace(
    function: Callable[..., torch.Tensor],
    inputs: tuple[torch.Tensor, ...],
    batch_like: torch.Tensor,
) -> torch.fx.GraphModule:
    """Trace the gradient of `function` with symbolic batch and step sizes."""

    def gradient(*args: torch.Tensor) -> torch.Tensor:
        # The last argument only carries the batch size.
        return torch.func.grad(function)(*args[:-1])

    def example(value: torch.Tensor, *leading: int) -> torch.Tensor:
        shape = (*leading, *value.shape[len(leading) :])
        return torch.zeros(shape, device=value.device, dtype=value.dtype)

    examples = (
        *(example(value, _TRACE_BATCH, _TRACE_STEPS) for value in inputs),
        example(batch_like, _TRACE_BATCH),
    )
    decompositions = {
        op: decomposition
        for op, decomposition in core_aten_decompositions().items()
        if isinstance(op, torch._ops.OpOverload)
    }
    # The ONNX tracer must not record the tracing and the rewrite.
    tracing_state = torch._C._get_tracing_state()
    torch._C._set_tracing_state(None)  # pyright: ignore[reportAttributeAccessIssue]
    try:
        with torch.enable_grad():
            graph = make_fx(
                gradient,
                tracing_mode="symbolic",
                decomposition_table=decompositions,
            )(*examples)
        _make_onnx_traceable(graph)
    finally:
        torch._C._set_tracing_state(tracing_state)  # pyright: ignore[reportAttributeAccessIssue]
    return graph


def _make_onnx_traceable(graph: torch.fx.GraphModule) -> None:
    """Rewrite the traced gradient so that the TorchScript ONNX exporter keeps the batch
    size free: sizes via `Tensor.size`, whole-axis `slice_scatter` as `cat`, boolean or
    empty-axis sums as float sums, `_to_copy` as `Tensor.to`.
    """
    nodes = graph.graph
    placeholders = [node for node in nodes.nodes if node.op == "placeholder"]
    batch_like = placeholders[-1]
    batch_symbol = str(placeholders[0].meta["val"].shape[0])
    for node in list(nodes.nodes):
        if node.op != "call_function":
            continue
        replacement: torch.fx.Node | None = None
        with nodes.inserting_before(node):
            if node.target == torch.ops.aten.sym_size.int:
                if str(node.meta.get("val")) == batch_symbol:
                    replacement = nodes.call_method("size", (batch_like, 0))
                else:
                    replacement = nodes.call_method(
                        "size", (node.args[0], node.args[1])
                    )
            elif node.target in _SHAPE_METHODS:
                replacement = nodes.call_method(
                    _SHAPE_METHODS[node.target], (node.args[0], node.args[1])
                )
            elif node.target in _SIZED_FUNCTIONS:
                replacement = nodes.call_function(
                    _SIZED_FUNCTIONS[node.target],
                    node.args,
                    {
                        name: node.kwargs[name]
                        for name in ("dtype", "device")
                        if name in node.kwargs
                    },
                )
            elif node.target == torch.ops.aten._to_copy.default:
                replacement = nodes.call_method(
                    "to",
                    (node.args[0],),
                    {
                        name: node.kwargs[name]
                        for name in ("dtype", "device")
                        if name in node.kwargs
                    },
                )
            elif node.target == torch.ops.aten.slice_scatter.default:
                replacement = _slice_scatter_as_cat(nodes, node)
            elif node.target == torch.ops.aten.sum.dim_IntList:
                replacement = _plain_sum(nodes, node)
        if replacement is not None:
            node.replace_all_uses_with(replacement)
            nodes.erase_node(node)
    nodes.eliminate_dead_code()
    for node in nodes.nodes:
        if node.op != "call_function" or not isinstance(
            node.target, torch._ops.OpOverload
        ):
            continue
        for value in node.args:
            items = value if isinstance(value, (list, tuple)) else (value,)
            if any(_is_size(item) for item in items):
                raise RuntimeError(f"traced gradient passes a size to {node.target}")
    nodes.lint()
    graph.recompile()


def _is_size(value: object) -> bool:
    if not isinstance(value, torch.fx.Node):
        return False
    if value.op == "call_method" and value.target == "size":
        return True
    return isinstance(value.meta.get("val"), torch.SymInt)


def _slice_scatter_as_cat(nodes: torch.fx.Graph, node: torch.fx.Node) -> torch.fx.Node:
    args = node.args
    base, source = args[0], args[1]
    dim = args[2] if len(args) > 2 else 0
    start = args[3] if len(args) > 3 else None
    end = args[4] if len(args) > 4 else None
    step = args[5] if len(args) > 5 else 1
    if (
        not isinstance(base, torch.fx.Node)
        or not isinstance(source, torch.fx.Node)
        or not isinstance(dim, int)
        or not (start is None or isinstance(start, int))
        or not (end is None or isinstance(end, int))
        or step != 1
    ):
        raise RuntimeError(f"traced gradient has an unexpected slice_scatter {args}")
    parts: list[torch.fx.Node] = []
    if start not in (None, 0):
        parts.append(
            nodes.call_function(torch.ops.aten.slice.Tensor, (base, dim, 0, start))
        )
    parts.append(source)
    if end is not None and end < 2**62:
        parts.append(
            nodes.call_function(torch.ops.aten.slice.Tensor, (base, dim, end, 2**62))
        )
    if len(parts) == 1:
        return source
    return nodes.call_function(torch.ops.aten.cat.default, (parts, dim))


def _plain_sum(nodes: torch.fx.Graph, node: torch.fx.Node) -> torch.fx.Node:
    source = node.args[0]
    if not isinstance(source, torch.fx.Node):
        raise RuntimeError(f"traced gradient has an unexpected sum {node.args}")
    axes = node.args[1]
    dims = (
        [axis for axis in axes if isinstance(axis, int)]
        if isinstance(axes, (list, tuple))
        else []
    )
    if isinstance(axes, (list, tuple)) and len(dims) != len(axes):
        raise RuntimeError(f"traced gradient has an unexpected sum {node.args}")
    keep = bool(node.args[2]) if len(node.args) > 2 else False
    if source.meta["val"].dtype == torch.bool:
        source = nodes.call_function(torch.ops.aten.to.dtype, (source, torch.float32))
    if not dims:
        return nodes.call_function(torch.ops.aten.sum.default, (source,))
    return nodes.call_function(torch.ops.aten.sum.dim_IntList, (source, dims, keep))
