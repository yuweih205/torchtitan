# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Overlap independent work with asynchronous exchanges already present in FX."""

from __future__ import annotations

import logging
import operator
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial

import torch
from torch import fx

from torchtitan.experiments.graph_trainer.common_utils import (
    _get_layer_id,
    _is_backward_node,
)
from torchtitan.experiments.graph_trainer.ep_overlap_pass import (
    _is_token_exchange_launch,
)
from torchtitan.experiments.graph_trainer.ep_pass_utils import (
    _call_target,
    _op_args,
    has_compute,
    independent_nodes,
    ordered_nodes,
)
from torchtitan.experiments.graph_trainer.registry import register_graph_pass

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class ExchangeOps:
    """Bind an out-of-place async launch to its wait by the pending value.

    The launch must keep inputs alive and return one fresh handle or tensor.
    The wait consumes it at positional argument handle_arg. Both operations
    must be safe to interleave with pure compute on the caller's stream.
    """

    launch: torch._ops.OpOverload
    wait: torch._ops.OpOverload
    handle_arg: int = 0
    match_launch: Callable[[fx.Node], bool] | None = None

    def __post_init__(self) -> None:
        if self.launch is self.wait:
            raise ValueError("launch and wait must be different operators")
        for op in (self.launch, self.wait):
            if not isinstance(op, torch._ops.OpOverload) or op._schema.is_mutable:
                raise ValueError(f"Expected a functional operator overload, got {op}")
        outputs = self.launch._schema.returns
        if len(outputs) != 1 or outputs[0].alias_info is not None:
            raise ValueError("launch must return exactly one pending value")
        args = self.wait._schema.arguments
        if not 0 <= self.handle_arg < len(args) or args[self.handle_arg].kwarg_only:
            raise ValueError("handle_arg is outside the wait signature")


# A non-mutating schema alone does not rule out host synchronization, stream
# effects or random draws. Limit the first implementation to local MoE work.
_LOCAL_OPS = {
    "add",
    "addmm",
    "bmm",
    "cat",
    "clone",
    "contiguous",
    "detach",
    "div",
    "expand",
    "gelu",
    "gelu_backward",
    "index_add",
    "index_select",
    "mm",
    "mul",
    "neg",
    "permute",
    "relu",
    "reshape",
    "select",
    "sigmoid",
    "silu",
    "silu_backward",
    "slice",
    "squeeze",
    "sub",
    "sum",
    "t",
    "transpose",
    "unsqueeze",
    "view",
    "_unsafe_view",
    "_grouped_mm",
}


def _same_layer(node: fx.Node, layer: int, backward: bool) -> bool:
    node_layer = _get_layer_id(node)
    if node_layer == layer:
        return True
    # AOTAutograd can leave a dtype conversion without a module tag. Infer
    # only for this scan, without altering metadata used by later passes.
    if (
        not backward
        or layer < 0
        or node_layer != -1
        or node.target is not torch.ops.aten._to_copy.default
        or len(node.args) != 1
        or not isinstance(node.args[0], fx.Node)
    ):
        return False
    return all(
        _is_backward_node(peer) and _get_layer_id(peer) == layer
        for peer in (node.args[0], node.prev, node.next)
    )


def _local_compute(
    node: fx.Node,
    *,
    backward: bool,
    layer: int,
    boundaries: set[torch._ops.OpOverload],
) -> bool:
    op = node.target
    if (
        node.op != "call_function"
        or not isinstance(op, torch._ops.OpOverload)
        or op in boundaries
        or op.namespace != "aten"
        or _is_backward_node(node) != backward
        or not _same_layer(node, layer, backward)
        or op._schema.is_mutable
        or node.is_impure()
        or torch.Tag.nondeterministic_seeded in op.tags
    ):
        return False
    if op is torch.ops.aten.index.Tensor:
        # Boolean masks can force a data-dependent shape and a host sync.
        indices = node.args[1] if len(node.args) > 1 else node.kwargs.get("indices")
        if not isinstance(indices, (list, tuple)):
            return False
        return all(
            index is None
            or (
                isinstance(index, fx.Node)
                and getattr(index.meta.get("val"), "dtype", None)
                in (torch.int32, torch.int64)
            )
            for index in indices
        )
    if op is torch.ops.aten._to_copy.default:
        return set(node.kwargs) == {"dtype"}
    return op.overloadpacket.__name__ in _LOCAL_OPS and "device" not in node.kwargs


def _functional_input(node: fx.Node) -> bool:
    """Recognize the out-of-place scatter and allocation building a payload."""
    if len(node.args) < 2 or not isinstance(node.args[0], fx.Node):
        return False
    items = node.args[1]
    if not isinstance(items, (list, tuple)):
        return False
    if node.target is torch.ops.aten.index_put.default:
        return all(
            index is None
            or (
                isinstance(index, fx.Node)
                and getattr(index.meta.get("val"), "dtype", None)
                in (torch.int32, torch.int64, torch.bool)
            )
            for index in items
        )
    if node.target is not torch.ops.aten.new_zeros.default:
        return False
    source = node.args[0].meta.get("val")
    result = node.meta.get("val")
    return (
        isinstance(source, torch.Tensor)
        and isinstance(result, torch.Tensor)
        and source.device == result.device
        and node.kwargs.keys() <= {"dtype", "device", "layout", "pin_memory"}
        and not node.kwargs.get("pin_memory", False)
        and all(
            type(size) is int
            or (
                isinstance(size, fx.Node) and size.target is torch.ops.aten.sym_size.int
            )
            for size in items
        )
    )


def _fixed_launch_inputs(
    launch: fx.Node,
    candidates: Iterable[fx.Node],
    movable: Callable[[fx.Node], bool],
    boundaries: set[torch._ops.OpOverload],
) -> tuple[fx.Node, ...]:
    """Only cross functional producers on paths leading into this launch."""
    layer = _get_layer_id(launch)
    if layer < 0:
        return ()
    inputs = set(launch.all_input_nodes)
    fixed = []
    for node in candidates:
        if not movable(node):
            if (
                node not in inputs
                or node.op != "call_function"
                or node.target in boundaries
                or not _is_backward_node(node)
                or _get_layer_id(node) != layer
                or node.is_impure()
                or not _functional_input(node)
            ):
                break
            fixed.append(node)
        if node in inputs:
            inputs.update(node.all_input_nodes)
    return tuple(fixed)


def _matching_wait(launch: fx.Node, binding: ExchangeOps) -> fx.Node | None:
    """Pair by dataflow. Ordered operators must also share the same effect edge."""
    effects = torch.ops.higher_order.with_effects
    pending = launch
    token = None
    if launch.target is effects:
        if len(launch.users) != 2 or any(
            user.target is not operator.getitem for user in launch.users
        ):
            return None
        outputs = {user.args[1]: user for user in launch.users}
        if set(outputs) != {0, 1}:
            return None
        token, pending = outputs[0], outputs[1]

    if len(pending.users) != 1:
        return None
    (wait,) = pending.users
    if _call_target(wait) is not binding.wait:
        return None
    if token is not None and (
        wait.target is not effects or wait.args[0] is not token or len(token.users) != 1
    ):
        return None
    args = _op_args(wait)
    if len(args) <= binding.handle_arg or args[binding.handle_arg] is not pending:
        return None
    return wait


def schedule_exchange_overlap(
    gm: fx.GraphModule,
    *bindings: ExchangeOps,
    forward: bool = True,
    backward: bool = True,
) -> fx.GraphModule:
    """Fill launch/wait pairs without changing communication order.

    Forward pulls independent work ahead of the wait. Backward defers work
    independent of the launch, e.g. a weight gradient. Only cross operations
    in the same layer and direction. Preserve existing work inside the window.
    """
    by_launch = {binding.launch: binding for binding in bindings}
    if len(by_launch) != len(bindings):
        raise ValueError("Only one binding is allowed per launch operator")
    boundaries = set(by_launch) | {binding.wait for binding in bindings}
    order = ordered_nodes(gm)
    nodes = list(order)
    plans = []
    for i, launch in enumerate(nodes):
        target = _call_target(launch)
        if not isinstance(target, torch._ops.OpOverload):
            continue
        binding = by_launch.get(target)
        if binding is None:
            continue
        if binding.match_launch is not None and not binding.match_launch(launch):
            continue
        is_bwd = _is_backward_node(launch)
        if not (backward if is_bwd else forward):
            continue
        wait = _matching_wait(launch, binding)
        if wait is None or _is_backward_node(wait) != is_bwd:
            continue

        movable = partial(
            _local_compute,
            backward=is_bwd,
            layer=_get_layer_id(launch),
            boundaries=boundaries,
        )
        end = order[wait]
        # Unpacking the ordered launch is part of the exchange itself.
        if any(
            node not in launch.users and not movable(node)
            for node in nodes[i + 1 : end]
        ):
            continue
        positions = range(i - 1, -1, -1) if is_bwd else range(end + 1, len(nodes))
        fixed: tuple[fx.Node, ...] = ()
        if is_bwd:
            fixed = _fixed_launch_inputs(
                launch, (nodes[j] for j in positions), movable, boundaries
            )
        elif wait.target is torch.ops.higher_order.with_effects:
            fixed = tuple(
                user for user in wait.users if user.target is operator.getitem
            )
        filler = independent_nodes(
            (nodes[j] for j in positions),
            blocked=set(nodes[i : end + 1]),
            backward=is_bwd,
            movable=movable,
            fixed=fixed,
        )
        if has_compute(filler):
            plans.append((launch, wait, filler))

    if plans:
        for launch, wait, filler in plans:
            for node in filler:
                wait.prepend(node)
            logger.debug(
                "Scheduled %d nodes between %s and %s", len(filler), launch, wait
            )
        gm.graph.lint()
        gm.recompile()
    return gm


def _unchunked_payload(launch: fx.Node) -> bool:
    custom = launch.meta.get("custom", {})
    return (
        _is_token_exchange_launch(launch)
        and "chunked_region_role" not in launch.meta
        and "chunked_region_role" not in custom
    )


@register_graph_pass
def all_to_all_overlap_pass(gm: fx.GraphModule, example_inputs) -> fx.GraphModule:
    """Schedule unchunked native EP payload exchanges, excluding token counts."""
    del example_inputs
    c10d = torch.ops._c10d_functional
    return schedule_exchange_overlap(
        gm,
        ExchangeOps(
            launch=c10d.all_to_all_single.default,
            wait=c10d.wait_tensor.default,
            match_launch=_unchunked_payload,
        ),
    )
