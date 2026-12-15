"""Rechecking the rewritten caller of a target call against its description.

Every expected name and value comes from the all-synthetic description. The
models under test are the rewrite's own output, tampered with one fact at a
time; each case asserts the diagnostic code, its subject and its message.
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.common.errors import stable_json_bytes
from annc_partition.communication.target import (
    TargetCallConnectedValidator,
    TargetCallTransformer,
)
from annc_partition.communication.target.plan import ControlEdgeRef, TargetCommunicationPlan
from annc_partition.communication.target.transform import plan_call_node, plan_control_ref
from annc_partition.reader import SavedModelReader

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    from tests.helpers import write_model
    from tests.op_spec_fixture import SYNTHETIC_TARGET, write_call_op_spec
    from tests.target_fixtures import (
        CALL_FIELDS,
        CALL_OP,
        IN_TYPES,
        MODE,
        ROUTE,
        SINGLE_TARGET,
        SINGLE_TARGET_SIGNATURE,
        SIZE,
        SPEC,
        cut,
        drop,
        edited,
        options,
        target_plan,
    )


class _ConnectedTestCase(unittest.TestCase):
    """One rewritten pair of models, built from the synthetic description."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        # The description sits next to the model, where the stage looks for it.
        write_call_op_spec(self.directory, SYNTHETIC_TARGET)
        self.model = SavedModelReader().read(
            write_model(self.directory, SINGLE_TARGET, signature=SINGLE_TARGET_SIGNATURE)
        )
        self.cut = cut(self.model)
        self.plan = target_plan(self.model, self.cut)
        self.call = self.plan.calls[0]
        self.call_id = self.call.id
        self.options = options(self.plan)
        self.connected = TargetCallTransformer().connect(
            self.model, self.cut, self.plan, op_spec=SPEC, options=self.options
        )

    def with_plan(self, plan):
        return replace(self.connected, plan=plan)

    def with_models(self, caller=None, callee=None, connected=None):
        base = self.connected if connected is None else connected
        models = {item.target: item for item in base.models}
        if caller is not None:
            models["cpu"] = caller
        if callee is not None:
            models["gpu"] = callee
        return replace(base, models=tuple(models[item.target] for item in base.models))

    def edited_caller(self, edit):
        return edited(self.connected.model("cpu"), edit)

    def source_node(self, name):
        return next(node for node in self.model.graph_def.node if node.name == name)

    def assert_refused(self, connected, code, subject, message, **keywords):
        """The report names ``code`` for ``subject`` with ``message`` in it."""
        keywords = {"op_spec": SPEC, "options": self.options} | keywords
        report = TargetCallConnectedValidator().validate(
            self.model, self.cut, connected, **keywords
        )
        hits = [
            error for error in report.errors
            if error.code == code and error.subject == subject
        ]
        self.assertTrue(
            hits,
            f"no {code} for {subject!r}; got {[(e.code, e.subject) for e in report.errors]}",
        )
        self.assertTrue(
            any(message in hit.message for hit in hits),
            f"{message!r} not in {[hit.message for hit in hits]}",
        )


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class TargetCallCallerValidatorTests(_ConnectedTestCase):
    def test_clean_rewrite_has_no_errors(self):
        report = TargetCallConnectedValidator().validate(
            self.model, self.cut, self.connected, op_spec=SPEC, options=self.options
        )
        self.assertEqual((report.errors, report.warnings, report.info), ((), (), ()))

    def test_plan_errors_and_environment_keys_are_reported(self):
        self.assert_refused(
            self.with_plan(replace(self.plan, graph_sha256="0" * 64)),
            "communication_contract_mismatch",
            "plan",
            "graph SHA256 does not match",
        )
        # A call id that cannot name a node is reported against the plan.
        bad = replace(self.plan, calls=(replace(self.call, id="bad id"),))
        self.assert_refused(
            self.with_plan(bad),
            "communication_call_node_mismatch",
            "bad id",
            "generated node name 'unit/call/bad id' is not a valid TensorFlow node name",
        )
        # Another description than the one the models were built from.
        other = replace(SPEC, call_op=replace(SPEC.call_op, node_name_prefix="other/call/"))
        report = TargetCallConnectedValidator().validate(
            self.model, self.cut, self.connected, op_spec=other, options=self.options
        )
        self.assertIn("communication_call_node_mismatch", {error.code for error in report.errors})
        # The caller-supplied integer is part of what is validated.
        self.assert_refused(
            self.connected, "communication_call_node_mismatch", self.call_id,
            f"{SIZE} attribute differs from the call",
            options={self.call.callee: {SIZE: 9}},
        )

        class WithEndpoint(TargetCommunicationPlan):
            def to_json_dict(self):
                return {**super().to_json_dict(), "endpoint": "dns:///gpu:50051"}

        fields = {
            field.name: getattr(self.plan, field.name)
            for field in dataclasses.fields(self.plan)
        }
        self.assert_refused(
            self.with_plan(WithEndpoint(**fields)),
            "communication_plan_environment",
            "$.endpoint",
            "must not carry endpoints",
        )

    def test_connected_models_must_decode_and_cover_targets(self):
        caller = self.connected.model("cpu")
        self.assert_refused(
            replace(self.connected, models=(caller,)),
            "communication_callee_mismatch",
            "models",
            "connected targets ['cpu'] differ from ['cpu', 'gpu']",
        )
        broken = replace(caller, saved_model_bytes=b"not a SavedModel")
        self.assert_refused(
            self.with_models(caller=broken),
            "communication_saved_model",
            "cpu",
            "does not decode",
        )

    def test_call_node_and_caller_graph_checks(self):
        node = plan_call_node(SPEC, self.call)

        def set_op(nodes, meta):
            nodes[node].op = "NoOp"

        def reorder(nodes, meta):
            nodes[node].input[0] = "w/read:0"

        def extra_attr(nodes, meta):
            nodes[node].attr["call_id"].s = b"leftover"

        def drop_attr(nodes, meta):
            del nodes[node].attr[IN_TYPES]

        def other_value(nodes, meta):
            nodes[node].attr[SIZE].i = 9

        def other_literal(nodes, meta):
            nodes[node].attr[MODE].s = b"other"

        def lost_annotation(nodes, meta):
            nodes[node].attr[CALL_FIELDS.name].list.s[0] = b"cpu/coef:0"

        def wrong_field(nodes, meta):
            del nodes[node].attr[ROUTE]
            nodes[node].attr[ROUTE].list.s.append(b"gpu_unit")

        for label, edit, message in (
            ("op", set_op, f"caller node uses op 'NoOp', the description declares '{CALL_OP}'"),
            ("inputs", reorder, "call node inputs differ from the plan order"),
            ("extra attr", extra_attr, "attributes the description does not define: ['call_id']"),
            ("missing attr", drop_attr, f"lacks the attribute(s) ['{IN_TYPES}']"),
            ("other value", other_value, f"{SIZE} attribute differs from the call"),
            ("other literal", other_literal, f"{MODE} attribute differs from the call"),
            ("lost annotation", lost_annotation,
             f"{CALL_FIELDS.name} attribute differs from the call"),
            ("wrong field", wrong_field,
             f"{ROUTE} occupies AttrValue field 'list'; the description declares 's'"),
        ):
            with self.subTest(case=label):
                self.assert_refused(
                    self.with_models(caller=self.edited_caller(edit)),
                    "communication_call_node_mismatch",
                    self.call_id,
                    message,
                )
        self.assert_refused(
            self.with_models(caller=self.edited_caller(lambda nodes, meta: drop(meta, node))),
            "communication_call_node_mismatch",
            self.call_id,
            f"caller node {node!r} is missing",
        )

        def keep_callee_node(nodes, meta):
            meta.graph_def.node.add().CopyFrom(self.source_node("gpu/gemm"))

        def stale_consumer(nodes, meta):
            nodes["cpu/post"].input[0] = "input:0"

        def ghost_ref(nodes, meta):
            added = meta.graph_def.node.add()
            added.name, added.op = "cpu/ghost", "Identity"
            added.input.append("nowhere:0")

        self.assert_refused(
            self.with_models(caller=self.edited_caller(keep_callee_node)),
            "communication_caller_graph",
            "gpu/gemm",
            "caller graph still contains 1 node(s) of call",
        )
        self.assert_refused(
            self.with_models(caller=self.edited_caller(stale_consumer)),
            "communication_caller_graph",
            "cpu/post",
            "input #0 does not read output 0 of call",
        )
        self.assert_refused(
            self.with_models(caller=self.edited_caller(ghost_ref)),
            "communication_graph_reference",
            "cpu/ghost",
            "cpu: references unresolved input 'nowhere:0'",
        )

    def test_control_edges_on_the_caller(self):
        control_ref = plan_control_ref(plan_call_node(SPEC, self.call))
        # A missing caller control target.
        lost_edge = ControlEdgeRef("gpu/out", "cpu/nowhere", 0)
        self.assert_refused(
            self.with_plan(replace(
                self.plan, calls=(replace(self.call, control_outputs=(lost_edge,)),)
            )),
            "communication_caller_graph",
            "cpu/nowhere",
            "control consumer of call",
        )
        # The plan records a control edge the caller no longer carries.
        edge = ControlEdgeRef("gpu/out", "cpu/post", 1)
        with_ctrl = self.with_plan(replace(
            self.plan, calls=(replace(self.call, control_outputs=(edge,)),)
        ))
        self.assert_refused(
            with_ctrl,
            "communication_caller_graph",
            "cpu/post",
            f"expected exactly one control dependency {control_ref!r}; found 0",
        )

        def add_stale_and_dup(nodes, meta):
            nodes["cpu/post"].input.extend(["^gpu/out", control_ref, control_ref])

        self.assert_refused(
            self.with_models(connected=with_ctrl, caller=self.edited_caller(add_stale_and_dup)),
            "communication_caller_graph",
            "cpu/post",
            "still carries original control edge ^gpu/out",
        )
        self.assert_refused(
            self.with_models(connected=with_ctrl, caller=self.edited_caller(add_stale_and_dup)),
            "communication_caller_graph",
            "cpu/post",
            f"expected exactly one control dependency {control_ref!r}; found 2",
        )

    def test_zero_signature_and_io_file_checks_on_the_caller(self):
        call_node = plan_call_node(SPEC, self.call)
        name = SPEC.io_file.filename

        def add_sig(nodes, meta):
            meta.signature_def["serving_default"].method_name = "tensorflow/serving/predict"

        self.assert_refused(
            self.with_models(caller=self.edited_caller(add_sig)),
            "communication_signature_mismatch",
            "caller cpu",
            "caller must not carry SignatureDef entries: ['serving_default']",
        )

        def document(**changes):
            # What the description prescribes for the caller.
            expected = {
                "format": 1,
                "model_tags": ["serve"],
                "feed": ["input:0"],
                "fetch": ["cpu/only:0", "cpu/post:0", f"{call_node}:1"],
            }
            return {**expected, **changes}

        def without(key):
            return {item: value for item, value in document().items() if item != key}

        def canonical(value):
            return stable_json_bytes(value)

        def with_io(io_file):
            return self.with_models(caller=replace(self.connected.model("cpu"), io_file=io_file))

        # The file must be the one the description prescribes: right name,
        # standard JSON, and every value where the template puts it.
        differs = "differs from the description at "
        for label, io_file, message in (
            ("file missing", None, f"the I/O file {name!r} is missing"),
            ("file renamed", (name + ".bak", canonical(document())),
             f"I/O file is named {name + '.bak'!r}; the description declares {name!r}"),
            ("not json", (name, b"{bad"), "is not valid JSON"),
            ("repeated key", (name, b'{"format": 1, "format": 1}'),
             "duplicate object key 'format'"),
            ("wrong tags", (name, canonical(document(model_tags=["train"]))),
             differs + "$.model_tags[0]: 'train'"),
            ("feed missing", (name, canonical(without("feed"))),
             differs + "$.feed, which is missing"),
            ("undeclared key", (name, canonical(document(extra=1))),
             differs + "$.extra, which the description does not declare"),
            ("feed names another tensor", (name, canonical(document(feed=["w/read:0"]))),
             differs + "$.feed[0]: 'w/read:0'"),
            ("a list replaced by a string", (name, canonical(document(feed="input:0"))),
             differs + "$.feed: 'input:0'"),
            ("fetch keeps the callee's tensor",
             (name, canonical(document(fetch=["cpu/only:0", "cpu/post:0", "gpu/pub:0"]))),
             differs + "$.fetch[2]: 'gpu/pub:0'"),
            ("fetch entry missing",
             (name, canonical(document(fetch=["cpu/only:0", "cpu/post:0"]))),
             differs + "$.fetch[2], which is missing"),
            ("not canonical", (name, json.dumps(document()).encode("utf-8")),
             f"{name} is not in canonical form"),
        ):
            with self.subTest(case=label):
                self.assert_refused(
                    with_io(io_file),
                    "communication_signature_mismatch",
                    "caller cpu",
                    message,
                )


if __name__ == "__main__":
    unittest.main()
