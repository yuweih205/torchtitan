# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Binding and dependency tests for split exchanges without GPU libraries."""

import operator
from unittest import TestCase
from unittest.mock import patch

import torch
from torch import fx

from torchtitan.experiments.graph_trainer.exchange_overlap import (
    all_to_all_overlap_pass,
    ExchangeOps,
    schedule_exchange_overlap,
)
from torchtitan.experiments.graph_trainer.passes import resolve_registered_graph_passes
from torchtitan.experiments.graph_trainer.registry import (
    GRAPH_PASS_REGISTRY,
    register_graph_pass,
)


@torch.library.custom_op("test_ep_exchange::launch", mutates_args=())
def _launch(x: torch.Tensor) -> torch.Tensor:
    return x.clone()


@torch.library.custom_op("test_ep_exchange::wait", mutates_args=())
def _wait(bias: torch.Tensor, pending: torch.Tensor) -> torch.Tensor:
    return bias + pending


aten = torch.ops.aten
c10d = torch.ops._c10d_functional
backend = ExchangeOps(
    launch=torch.ops.test_ep_exchange.launch.default,
    wait=torch.ops.test_ep_exchange.wait.default,
    handle_arg=1,
)


class TestExchangeOverlap(TestCase):
    def test_custom_binding(self):
        g = fx.Graph()
        x, w = g.placeholder("x"), g.placeholder("w")
        call = g.call_function
        launch = call(backend.launch, (x,))
        existing = call(aten.neg.default, (x,))
        wait = call(backend.wait, (existing, launch))
        dependent = call(aten.relu.default, (wait,))
        independent = call(aten.mm.default, (x, w))
        shared = call(aten.silu.default, (independent,))
        result = call(aten.add.Tensor, (dependent, shared))
        g.output(result)
        gm = fx.GraphModule({}, g)
        inputs = (torch.randn(8, 8), torch.randn(8, 8))
        expected = gm(*inputs)

        with patch.dict(GRAPH_PASS_REGISTRY):

            @register_graph_pass
            def my_backend_overlap(gm, example_inputs):
                return schedule_exchange_overlap(gm, backend)

            (schedule,) = resolve_registered_graph_passes(["my_backend_overlap"])
            schedule(gm, inputs)

        self.assertEqual(
            list(g.nodes)[2:-1],
            [launch, existing, independent, shared, wait, dependent, result],
        )
        torch.testing.assert_close(gm(*inputs), expected, rtol=0, atol=0)
        with patch.object(gm, "recompile") as recompile:
            schedule_exchange_overlap(gm, backend)
            recompile.assert_not_called()

    def test_ordered_exchange_preserves_token_chain(self):
        g = fx.Graph()
        token, x = g.placeholder("token"), g.placeholder("x")
        call = g.call_function
        effects = torch.ops.higher_order.with_effects
        launch = call(effects, (token, backend.launch, x))
        after_launch = call(operator.getitem, (launch, 0))
        pending = call(operator.getitem, (launch, 1))
        wait = call(effects, (after_launch, backend.wait, x, pending))
        after_wait = call(operator.getitem, (wait, 0))
        received = call(operator.getitem, (wait, 1))
        mm = call(aten.mm.default, (x, x))
        g.output((after_wait, received, mm))
        gm = fx.GraphModule({}, g)
        schedule_exchange_overlap(gm, backend)
        self.assertIs(wait.prev, mm)
        self.assertEqual(wait.args, (after_launch, backend.wait, x, pending))
        self.assertIs(after_wait.args[0], wait)

    def test_backward_preserves_producers_of_both_ops(self):
        g = fx.Graph()
        x, w = g.placeholder("x"), g.placeholder("w")
        call = g.call_function
        transposed = call(aten.t.default, (x,))
        dw = call(aten.mm.default, (transposed, w))
        bias = call(aten.neg.default, (x,))
        dx = call(aten.mm.default, (x, w))
        launch = call(backend.launch, (dx,))
        wait = call(backend.wait, (bias, launch))
        g.output((wait, dw))
        for node in g.nodes:
            node.meta["autograd_backward"] = True
        gm = fx.GraphModule({}, g)
        inputs = (torch.randn(8, 8), torch.randn(8, 8))
        expected = gm(*inputs)

        original = list(g.nodes)
        schedule_exchange_overlap(gm, backend, backward=False)
        self.assertEqual(list(g.nodes), original)
        schedule_exchange_overlap(gm, backend, forward=False)
        self.assertEqual(list(g.nodes)[2:-1], [bias, dx, launch, transposed, dw, wait])
        torch.testing.assert_close(gm(*inputs), expected, rtol=0, atol=0)

    def test_backward_cast_with_missing_layer(self):
        for case in ("missing", "wrong_source", "wrong_neighbor", "forward", "device"):
            with self.subTest(case=case):
                g = fx.Graph()
                x, w = g.placeholder("x"), g.placeholder("w")
                call = g.call_function
                dx = call(aten.neg.default, (x,))
                dw = call(aten.mm.default, (x, w))
                kwargs: dict[str, fx.node.Argument] = {"dtype": torch.float32}
                if case == "device":
                    kwargs["device"] = torch.device("cpu")
                cast = call(aten._to_copy.default, (dx,), kwargs)
                launch = call(backend.launch, (cast,))
                wait = call(backend.wait, (x, launch))
                g.output((wait, dw))
                for node in (dx, dw, cast, launch, wait):
                    node.meta["autograd_backward"] = True
                    node.meta["custom"] = {"module_fqn": "layers.3.moe"}
                del cast.meta["custom"]
                if case == "wrong_source":
                    dx.meta["custom"] = {"module_fqn": "layers.2.moe"}
                elif case == "wrong_neighbor":
                    dw.meta["custom"] = {"module_fqn": "layers.2.moe"}
                elif case == "forward":
                    dx.meta["autograd_backward"] = False
                gm = fx.GraphModule({}, g)
                args = torch.randn(4, 4), torch.randn(4, 4)
                expected = gm(*args)
                original = list(g.nodes)
                schedule_exchange_overlap(gm, backend)
                if case == "missing":
                    self.assertEqual(list(g.nodes)[2:-1], [dx, cast, launch, dw, wait])
                else:
                    self.assertEqual(list(g.nodes), original)
                self.assertNotIn("custom", cast.meta)
                torch.testing.assert_close(gm(*args), expected, rtol=0, atol=0)

    def test_backward_launch_inputs_stay_before_launch(self):
        for case in (
            "compact",
            "wait_only",
            "mutable",
            "unknown_index",
            "other_device",
            "other_layer",
        ):
            with self.subTest(case=case):
                g = fx.Graph()
                x, idx = g.placeholder("x"), g.placeholder("idx")
                call = g.call_function
                dx = call(aten.neg.default, (x,))
                dw = call(aten.mm.default, (x, x))
                zeros = call(aten.new_zeros.default, (dx, [4, 4]))
                scatter = call(
                    aten.index_put_.default
                    if case == "mutable"
                    else aten.index_put.default,
                    (zeros, [idx], dx),
                )
                payload = call(aten.relu.default, (scatter,))
                launch = call(backend.launch, (x if case == "wait_only" else payload,))
                wait = call(
                    backend.wait, (payload if case == "wait_only" else x, launch)
                )
                g.output((wait, dw, payload))
                for node in (dx, dw, zeros, scatter, payload, launch, wait):
                    node.meta["autograd_backward"] = True
                    node.meta["custom"] = {"module_fqn": "layers.3.moe"}
                args = torch.randn(4, 4), torch.arange(4)
                dx.meta["val"] = args[0]
                zeros.meta["val"] = args[0]
                if case != "unknown_index":
                    idx.meta["val"] = args[1]
                if case == "other_device":
                    zeros.meta["val"] = torch.empty_like(args[0], device="meta")
                if case == "other_layer":
                    zeros.meta["custom"] = {"module_fqn": "layers.2.moe"}
                gm = fx.GraphModule({}, g)
                expected = gm(*args)
                original = list(g.nodes)
                schedule_exchange_overlap(gm, backend)
                if case == "compact":
                    self.assertEqual(
                        list(g.nodes)[2:-1],
                        [dx, zeros, scatter, payload, launch, dw, wait],
                    )
                else:
                    self.assertEqual(list(g.nodes), original)
                torch.testing.assert_close(gm(*args), expected, rtol=0, atol=0)

    def test_native_only_schedules_unchunked_payloads(self):
        (schedule,) = resolve_registered_graph_passes(
            [all_to_all_overlap_pass.__name__]
        )
        for meta, enabled in (
            ({"EP_token_exchange": "dispatch"}, True),
            ({"EP_token_exchange": "combine"}, True),
            ({"EP_token_count_exchange": "dispatch"}, False),
            ({"EP_token_exchange": "dispatch", "chunked_region_role": "body"}, False),
            ({}, False),
        ):
            with self.subTest(meta=meta):
                g = fx.Graph()
                x = g.placeholder("x")
                launch = g.call_function(
                    c10d.all_to_all_single.default, (x, [], [], "ep")
                )
                launch.meta["custom"] = meta
                wait = g.call_function(c10d.wait_tensor.default, (launch,))
                dep = g.call_function(aten.relu.default, (wait,))
                mm = g.call_function(aten.mm.default, (x, x))
                g.output((dep, mm))
                gm = fx.GraphModule({}, g)
                schedule(gm, ())
                self.assertIs(launch.next, mm if enabled else wait)
                self.assertTrue(wait < dep)

    def test_unsafe_windows_are_unchanged(self):
        for case in (
            "mutation",
            "rng",
            "copy",
            "collective",
            "second_user",
            "layer",
            "wrong_arg",
            "direction",
        ):
            with self.subTest(case=case):
                g = fx.Graph()
                call = g.call_function
                x = g.placeholder("x")
                launch = call(backend.launch, (x,))
                wait = call(
                    backend.wait, (launch, x) if case == "wrong_arg" else (x, launch)
                )
                if case == "mutation":
                    call(aten.zero_.default, (x,))
                elif case == "rng":
                    call(aten.rand_like.default, (x,))
                elif case == "copy":
                    call(aten._to_copy.default, (x,), {"device": torch.device("cpu")})
                elif case == "collective":
                    call(c10d.all_reduce.default, (x, "sum", "other"))
                elif case == "second_user":
                    call(backend.wait, (x, launch))
                independent = call(aten.mm.default, (x, x))
                if case == "layer":
                    independent.meta["custom"] = {"module_fqn": "layers.1.moe"}
                elif case == "direction":
                    independent.meta["autograd_backward"] = True
                g.output((wait, independent))
                gm = fx.GraphModule({}, g)
                original = list(g.nodes)
                schedule_exchange_overlap(gm, backend)
                self.assertEqual(list(g.nodes), original)

    def test_rejects_ambiguous_bindings(self):
        with self.assertRaisesRegex(ValueError, "functional"):
            ExchangeOps(launch=aten.zero_.default, wait=backend.wait)
        with self.assertRaisesRegex(ValueError, "handle_arg"):
            ExchangeOps(launch=backend.launch, wait=backend.wait, handle_arg=2)
        with self.assertRaisesRegex(ValueError, "one binding"):
            schedule_exchange_overlap(
                fx.symbolic_trace(torch.nn.Identity()), backend, backend
            )
