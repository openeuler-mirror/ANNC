"""Communication operator description: the planner-side JSON contract for this stage.

Upstream hands this stage an operator-independent plan plus one JSON file that
names everything this stage materialises: the caller-side operator and its
attributes, the generated node-name convention, and the callee-side entry
chain (node names, operators, devices, literal attributes and which boundary
facts feed each derived one). No code in this package spells an operator,
attribute or node name, a device, a template or a suffix rule; this module is
the description's only reader.

An attribute is described the same way on the call node and on an entry-chain
node: the AttrValue field (``proto``) it occupies and exactly one way to get
its value.

``const``
    A literal typed by ``proto``.
``source``
    A boundary role: ``input_dtypes`` / ``output_dtypes`` are the dtype names
    of the ordered call inputs / outputs, ``input_tensors`` their canonical
    ``node:port`` (optionally with a ``suffix`` appended to every entry) and
    ``input_shapes`` their shapes with ``null`` for an unknown rank. On the
    call node only, ``option`` is one 64-bit integer the caller supplies per
    target; never a default.
``template``
    A string whose ``{caller}`` and ``{callee}`` are replaced by the call's
    two targets.

The file lives at ``callcontract/target.json`` next to the SavedModel, and
``CommunicationOpSpec`` reads it. Loading is strict: every object holds
exactly its declared fields, a JSON object may not repeat a key, numbers are
standard JSON, and every name is legal where this stage writes it (TensorFlow
node names and dtype names). The file also describes, in ``io_file``, the
JSON file written next to each exported model: its name and a template of
its content, which ``io_file_document`` renders from the exported model.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from annc_partition.common.errors import (
    CommunicationContractError,
    stable_json_bytes,
)
from annc_partition.communication.tensors import canonical_tensor, tensor_shape_proto
from annc_partition.partition.finerank import FINERANK_CACHE_TENSOR, FINERANK_SCORE_TENSOR

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 4
SPEC_KIND = "target_call"
#: Conventional location of the description the planner leaves next to a model.
CALL_OP_SPEC_DIRNAME = "callcontract"
CALL_OP_SPEC_FILENAME = "target.json"

TYPE = "type"
INT = "int"
BOOL = "bool"
STRING = "string"
LIST_TYPE = "list(type)"
LIST_STRING = "list(string)"
LIST_SHAPE = "list(shape)"
#: AttrValue fields a described attribute may occupy.
PROTOS = (TYPE, INT, BOOL, STRING, LIST_TYPE, LIST_STRING, LIST_SHAPE)
#: The AttrValue field each ``proto`` names.
_PROTO_FIELDS = {
    TYPE: "type",
    INT: "i",
    BOOL: "b",
    STRING: "s",
    LIST_TYPE: "list",
    LIST_STRING: "list",
    LIST_SHAPE: "list",
}

INPUT_DTYPES = "input_dtypes"
OUTPUT_DTYPES = "output_dtypes"
INPUT_TENSORS = "input_tensors"
INPUT_SHAPES = "input_shapes"
OPTION = "option"
#: Where a sourced attribute takes its value from.
SOURCES = (INPUT_DTYPES, OUTPUT_DTYPES, INPUT_TENSORS, INPUT_SHAPES, OPTION)
#: The sources an entry-chain attribute may not use.
CALL_ONLY_SOURCES = (OPTION,)
#: The AttrValue field each source must occupy.
SOURCE_PROTOS = {
    INPUT_DTYPES: LIST_TYPE,
    OUTPUT_DTYPES: LIST_TYPE,
    INPUT_TENSORS: LIST_STRING,
    INPUT_SHAPES: LIST_SHAPE,
    OPTION: INT,
}
#: The one source a suffix may follow.
SUFFIXED_SOURCE = INPUT_TENSORS
#: The three ways an attribute gets its value; exactly one is given.
VALUE_KINDS = ("const", "source", "template")
#: Every ``int`` attribute occupies a protobuf int64.
INT64_MIN, INT64_MAX = -(2**63), 2**63 - 1
#: Reference dtypes are the value dtypes shifted by 100 in the DataType enum.
_REFERENCE_DTYPES = 100

#: The two placeholders a template may contain.
TEMPLATE_FIELDS = ("caller", "callee")
#: TensorFlow's own rule for a node name (``python/framework/ops.py``).
NODE_NAME_PATTERN = r"^[A-Za-z0-9.][A-Za-z0-9_.\\/>-]*$"
_NODE_NAME = re.compile(NODE_NAME_PATTERN)
#: A brace that is not part of one of the two placeholders.
_STRAY_BRACE = re.compile(r"\{[^{}]*\}|\{|\}")

#: The key that marks a slot in an I/O file template; no literal may use it.
SLOT = "$"
#: What a slot reads from the exported model.
TAGS = "tags"
INPUTS = "inputs"
OUTPUTS = "outputs"
TENSOR = "tensor"
#: The slots a template reads outside an ``each`` template.
MODEL_SLOTS = (TAGS, INPUTS, OUTPUTS)
#: Marks a list slot rendered once per element.
EACH = "each"
#: A plain file name: one path component of letters, digits, ``.``, ``_`` or ``-``.
_PLAIN_FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def is_node_name(value: Any) -> bool:
    """Whether ``value`` is a name TensorFlow accepts for a node."""
    return isinstance(value, str) and _NODE_NAME.fullmatch(value) is not None


def call_node_name(prefix: str, call_id: str) -> str:
    """The generated node name for one call id."""
    return f"{prefix}{call_id}"


def boundary_value(call: Any, source: str) -> Any:
    """The value one boundary-derived source carries for ``call``."""
    if source == INPUT_DTYPES:
        return tuple(item.dtype for item in call.inputs)
    if source == OUTPUT_DTYPES:
        return tuple(item.dtype for item in call.outputs)
    if source == INPUT_TENSORS:
        return tuple(item.tensor for item in call.inputs)
    if source == INPUT_SHAPES:
        return tuple(item.shape for item in call.inputs)
    raise CommunicationContractError(f"unsupported boundary source {source!r}")


def derived_value(call: Any, source: str, suffix: str | None) -> Any:
    """The boundary value of ``source`` for ``call``, suffixed when described."""
    value = boundary_value(call, source)
    if suffix is not None:
        value = tuple(append_suffix(item, suffix) for item in value)
    return value


def attribute_value(call: Any, spec: "AttributeSpec", option_value: Any) -> Any:
    """The value one described attribute takes for ``call``.

    A literal is written as described. A source reads the plan's ordered
    boundaries, a template has its placeholders replaced by the call's
    targets, and ``option`` takes its value from the caller-supplied
    integers, where a missing or out-of-range value is a contract error,
    never a default.
    """
    if spec.is_literal:
        return spec.const
    if spec.template is not None:
        return render_template(spec.template, caller=call.caller, callee=call.callee)
    if spec.source == OPTION:
        if not _is_int64(option_value):
            raise CommunicationContractError(
                f"option {spec.name!r} for target {call.callee!r} must be supplied "
                "as a 64-bit integer"
            )
        return option_value
    return derived_value(call, spec.source, spec.suffix)


def resolve_options(
    op_spec: "CommunicationOpSpec", call: Any, options: Mapping[str, Mapping[str, int]] | None
) -> dict[str, int]:
    """The caller-supplied integers of one call, nothing more or less."""
    declared = tuple(item.name for item in op_spec.call_op.attributes if item.source == OPTION)
    supplied = dict((options or {}).get(call.callee, {}))
    extras = sorted(set(options or {}) - {call.callee})
    if extras:
        raise CommunicationContractError(
            "options contain undeclared targets: " + ", ".join(extras)
        )
    unknown = sorted(set(supplied) - set(declared))
    if unknown:
        raise CommunicationContractError(
            f"options for target {call.callee!r} contain attributes the "
            "description does not source from options: " + ", ".join(unknown)
        )
    for name in declared:
        if not _is_int64(supplied.get(name)):
            raise CommunicationContractError(
                f"option {name!r} for target {call.callee!r} must be supplied "
                "as a 64-bit integer"
            )
    return supplied


def option_values_from(
    op_spec: "CommunicationOpSpec", calls: Any, values: Mapping[str, int]
) -> dict[str, dict[str, int]]:
    """One integer per target as the ``options`` of every call.

    A caller that knows a single integer per target gets, for each call,
    exactly the attributes the description sources from options.
    """
    names = tuple(item.name for item in op_spec.call_op.attributes if item.source == OPTION)
    resolved: dict[str, dict[str, int]] = {}
    for call in calls:
        if names and call.callee not in values:
            raise CommunicationContractError(
                f"target {call.callee!r} has no caller-supplied integer"
            )
        resolved[call.callee] = {name: values[call.callee] for name in names}
    return resolved


def append_suffix(tensor: str, suffix: str) -> str:
    """Append the described suffix after the complete tensor reference.

    Tensor names may already end in a port (``node:1``); the suffix is a
    separate addition, so ``node:1`` stays distinct as ``node:1<suffix>``.
    """
    return f"{tensor}{suffix}"


def render_template(template: str, *, caller: str, callee: str) -> str:
    """Replace the two placeholders of a template with the call's targets."""
    return template.replace("{caller}", caller).replace("{callee}", callee)


def io_file_document(
    spec: IoFileSpec, *, tags: tuple[str, ...], inputs: tuple[str, ...], outputs: tuple[str, ...],
    caller_outputs: tuple[str, ...] = (),
) -> Any:
    """The I/O file of one exported model, rendered from its description."""
    facts = {TAGS: list(tags), INPUTS: list(inputs), OUTPUTS: list(outputs)}
    document = _render(spec.template, facts, None)
    if caller_outputs and spec.filename == "tensor_stream.conf":
        _mark_finerank_outputs(document, dict(zip(outputs, caller_outputs, strict=True)))
    return document


def _mark_finerank_outputs(document: dict[str, Any], sources: dict[str, str]) -> None:
    """Identify caller outputs by their source tensor, even after remote call rewiring."""
    streams = document.get("tensor_stream")
    if not isinstance(streams, list):
        return
    for stream in streams:
        if not isinstance(stream, dict) or not isinstance(stream.get("outputs"), list):
            continue
        for output in stream["outputs"]:
            if not isinstance(output, dict) or not isinstance(output.get("name"), str):
                continue
            source = sources.get(output["name"])
            if source is None:
                continue
            tensor = canonical_tensor(source)
            if tensor == FINERANK_SCORE_TENSOR:
                output["rank_stage"] = 4
            elif tensor == FINERANK_CACHE_TENSOR:
                output.update(rank_stage=4, write_cache=True)


def io_file_bytes(
    spec: IoFileSpec, *, tags: tuple[str, ...], inputs: tuple[str, ...], outputs: tuple[str, ...],
    caller_outputs: tuple[str, ...] = (),
) -> bytes:
    """``io_file_document`` as deterministic JSON."""
    return stable_json_bytes(
        io_file_document(spec, tags=tags, inputs=inputs, outputs=outputs, caller_outputs=caller_outputs)
    )


def _render(template: Any, facts: dict[str, list[str]], tensor: str | None) -> Any:
    """Fill the slots of one template; ``tensor`` is the element inside ``each``."""
    if isinstance(template, dict):
        if SLOT in template:
            name = template[SLOT]
            if name == TENSOR:
                return tensor
            items = facts[name]
            if EACH in template:
                return [_render(template[EACH], facts, item) for item in items]
            return list(items)
        return {key: _render(item, facts, tensor) for key, item in template.items()}
    if isinstance(template, list):
        return [_render(item, facts, tensor) for item in template]
    return template


@dataclass(frozen=True)
class AttributeSpec:
    """One described attribute: a literal, a boundary role or a template."""

    name: str
    proto: str
    const: Any = None
    source: str | None = None
    template: str | None = None
    suffix: str | None = None

    @property
    def is_literal(self) -> bool:
        return self.source is None and self.template is None

    def to_json_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"proto": self.proto}
        if self.is_literal:
            payload["const"] = _const_to_json(self.const, self.proto)
        elif self.source is not None:
            payload["source"] = self.source
        else:
            payload["template"] = self.template
        if self.suffix is not None:
            payload["suffix"] = self.suffix
        return payload

    @classmethod
    def from_payload(
        cls, name: str, payload: Any, where: str, *, call_node: bool
    ) -> "AttributeSpec":
        """Read one attribute: ``name`` is its key and ``where`` its JSON path.

        An entry-chain node may not take a run-time option, which is why
        ``call_node`` is asked.
        """
        _keys(payload, where, ("proto",), VALUE_KINDS + ("suffix",))
        if sum(kind in payload for kind in VALUE_KINDS) != 1:
            raise CommunicationContractError(
                f"{where} takes exactly one of const, source and template"
            )
        if "suffix" in payload and payload.get("source") != SUFFIXED_SOURCE:
            raise CommunicationContractError(
                f"{where}.suffix applies to source {SUFFIXED_SOURCE!r} only"
            )
        proto = payload["proto"]
        if "const" in payload:
            if proto not in PROTOS:
                raise CommunicationContractError(
                    f"{where}.proto must be one of {list(PROTOS)}, got {proto!r}"
                )
            return cls(
                name=name, proto=proto, const=_normalise_const(payload["const"], proto, where)
            )
        if "template" in payload:
            if proto != STRING:
                raise CommunicationContractError(
                    f"{where}.proto must be 'string' for a template, got {proto!r}"
                )
            return cls(name=name, proto=proto, template=_template(payload["template"], where))
        source = payload["source"]
        if source not in SOURCES:
            raise CommunicationContractError(
                f"{where}.source must be one of {list(SOURCES)}, got {source!r}"
            )
        if source in CALL_ONLY_SOURCES and not call_node:
            raise CommunicationContractError(
                f"{where}.source {source!r} applies to the call node only"
            )
        expected = SOURCE_PROTOS[source]
        if proto != expected:
            raise CommunicationContractError(
                f"{where}.proto must be {expected!r} for source {source!r}, got {proto!r}"
            )
        return cls(
            name=name, proto=proto, source=source, suffix=_suffix(payload.get("suffix"), where)
        )


@dataclass(frozen=True)
class CallOpSpec:
    """The caller-side operator and the generated node-name convention."""

    op_type: str
    node_name_prefix: str
    attributes: tuple[AttributeSpec, ...]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "op_type": self.op_type,
            "node_name_prefix": self.node_name_prefix,
            "attributes": {item.name: item.to_json_dict() for item in self.attributes},
        }

    @classmethod
    def from_payload(cls, payload: Any, where: str) -> "CallOpSpec":
        """Read the call node; ``where`` is its JSON path."""
        _keys(payload, where, ("op_type", "node_name_prefix", "attributes"))
        return cls(
            op_type=_name(payload["op_type"], f"{where}.op_type"),
            node_name_prefix=_node_name(
                payload["node_name_prefix"], f"{where}.node_name_prefix"
            ),
            attributes=_attributes(
                payload["attributes"], f"{where}.attributes", call_node=True
            ),
        )


@dataclass(frozen=True)
class EntryNodeSpec:
    """One entry-chain node: the request carrier, a packer or the field fan-out."""

    name: str
    op: str
    device: str | None
    inputs: tuple[str, ...]
    outputs_per_input: bool
    attributes: tuple[AttributeSpec, ...]

    def to_json_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"name": self.name, "op": self.op}
        if self.device is not None:
            payload["device"] = self.device
        if self.inputs:
            payload["inputs"] = list(self.inputs)
        if self.outputs_per_input:
            payload["outputs"] = {"per": "input"}
        payload["attributes"] = {item.name: item.to_json_dict() for item in self.attributes}
        return payload


@dataclass(frozen=True)
class EntrySpec:
    """The callee-side chain in topological order."""

    nodes: tuple[EntryNodeSpec, ...]

    @property
    def head(self) -> EntryNodeSpec:
        """The node fed by the runtime; its port 0 is the callee's stream input."""
        return next(node for node in self.nodes if not node.inputs)

    @property
    def fanout(self) -> EntryNodeSpec:
        """The node whose output port ``i`` feeds ``call.inputs[i]``."""
        return next(node for node in self.nodes if node.outputs_per_input)

    def to_json_dict(self) -> dict[str, Any]:
        return {"nodes": [node.to_json_dict() for node in self.nodes]}

    @classmethod
    def from_payload(cls, payload: Any, where: str) -> "EntrySpec":
        """Read the entry chain; ``where`` is its JSON path."""
        _keys(payload, where, ("nodes",))
        nodes = payload["nodes"]
        if not isinstance(nodes, list) or not nodes:
            raise CommunicationContractError(
                f"{where}.nodes must be a non-empty list of nodes"
            )
        specs: list[EntryNodeSpec] = []
        for index, item in enumerate(nodes):
            node_where = f"{where}.nodes[{index}]"
            _keys(item, node_where, ("name", "op"), ("device", "inputs", "outputs", "attributes"))
            name = _node_name(item["name"], f"{node_where}.name")
            op = _name(item["op"], f"{node_where}.op")
            device = item.get("device")
            if device is not None and (not isinstance(device, str) or not device):
                raise CommunicationContractError(
                    f"{node_where}.device must be a non-empty string when present"
                )
            declared_inputs = item.get("inputs", [])
            if not isinstance(declared_inputs, list) or not all(
                isinstance(ref, str) and ref for ref in declared_inputs
            ):
                raise CommunicationContractError(
                    f"{node_where}.inputs must be a list of node references"
                )
            earlier = {spec.name for spec in specs}
            for ref in declared_inputs:
                base, separator, port = ref.partition(":")
                if base not in earlier:
                    raise CommunicationContractError(
                        f"{node_where}.inputs references {ref!r}, which is not an "
                        "earlier entry node"
                    )
                if separator and not port.isdigit():
                    raise CommunicationContractError(
                        f"{node_where}.inputs port {ref!r} is not a non-negative integer"
                    )
            outputs = item.get("outputs")
            if outputs is not None and outputs != {"per": "input"}:
                raise CommunicationContractError(
                    f"{node_where}.outputs must be {{\"per\": \"input\"}} when present"
                )
            specs.append(
                EntryNodeSpec(
                    name=name,
                    op=op,
                    device=device,
                    inputs=tuple(declared_inputs),
                    outputs_per_input=outputs is not None,
                    attributes=_attributes(
                        item.get("attributes", {}), f"{node_where}.attributes", call_node=False
                    ),
                )
            )
        names = [spec.name for spec in specs]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise CommunicationContractError(
                f"{where} declares entry node {repeated[0]!r} more than once"
            )
        heads = [spec for spec in specs if not spec.inputs]
        fanouts = [spec for spec in specs if spec.outputs_per_input]
        if len(heads) != 1:
            raise CommunicationContractError(
                f"{where} must have exactly one node without inputs; got {len(heads)}"
            )
        if len(fanouts) != 1:
            raise CommunicationContractError(
                f"{where} must have exactly one node with outputs.per=input; got {len(fanouts)}"
            )
        if not fanouts[0].inputs:
            raise CommunicationContractError(
                f"{where} fan-out node {fanouts[0].name!r} must read another entry node"
            )
        return cls(nodes=tuple(specs))


@dataclass(frozen=True)
class IoFileSpec:
    """The JSON file written next to each exported model.

    ``filename`` is its name; ``document`` is a JSON template held as canonical
    text. Everything in the template is written as it stands, except slots:
    objects whose only key is ``$``, filled from the exported model by
    ``io_file_document``.
    """

    filename: str
    document: str

    @property
    def template(self) -> Any:
        """The decoded template."""
        return json.loads(self.document)

    def to_json_dict(self) -> dict[str, Any]:
        return {"filename": self.filename, "document": self.template}

    @classmethod
    def from_payload(cls, payload: Any, where: str) -> "IoFileSpec":
        """Read the I/O file section; ``where`` is its JSON path."""
        _keys(payload, where, ("filename", "document"))
        document = payload["document"]
        if not isinstance(document, dict):
            raise CommunicationContractError(f"{where}.document must be a JSON object")
        read: dict[str, int] = {name: 0 for name in MODEL_SLOTS}
        _document_template(document, f"{where}.document", read, in_each=False)
        for name in (INPUTS, OUTPUTS):
            if not read[name]:
                raise CommunicationContractError(
                    f'{where}.document must describe the {name} of the model with {{"{SLOT}": "{name}"}}'
                )
        return cls(
            filename=_plain_filename(payload["filename"], f"{where}.filename"),
            document=stable_json_bytes(document).decode("utf-8"),
        )


@dataclass(frozen=True)
class CommunicationOpSpec:
    """One validated description; its identity is the hash of what this stage reads."""

    kind: str
    call_op: CallOpSpec
    entry: EntrySpec
    io_file: IoFileSpec
    path: str | None = None
    sha256: str = field(init=False, default="")

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "sha256",
            hashlib.sha256(stable_json_bytes(self.to_json_dict())).hexdigest(),
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": self.kind,
            "call_op": self.call_op.to_json_dict(),
            "entry": self.entry.to_json_dict(),
            "io_file": self.io_file.to_json_dict(),
        }

    @classmethod
    def from_payload(
        cls, payload: Any, *, path: str | None = None, source: str = ""
    ) -> "CommunicationOpSpec":
        """Validate one decoded description where this stage reads it."""
        where = f"{source}operator description"
        _keys(payload, where, ("schema_version", "kind", "call_op", "entry", "io_file"))
        version = payload["schema_version"]
        if type(version) is not int or version != SCHEMA_VERSION:
            raise CommunicationContractError(
                f"{where}.schema_version must be {SCHEMA_VERSION}, got {version!r}"
            )
        if payload["kind"] != SPEC_KIND:
            raise CommunicationContractError(
                f"{where}.kind must be {SPEC_KIND!r}, got {payload['kind']!r}"
            )
        return cls(
            kind=payload["kind"],
            call_op=CallOpSpec.from_payload(payload["call_op"], f"{source}call_op"),
            entry=EntrySpec.from_payload(payload["entry"], f"{source}entry"),
            io_file=IoFileSpec.from_payload(payload["io_file"], f"{source}io_file"),
            path=path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "CommunicationOpSpec":
        """Read one description file."""
        file_path = Path(path)
        try:
            raw = file_path.read_bytes()
        except OSError as exc:
            raise CommunicationContractError(
                f"{file_path}: cannot read the operator description ({exc})"
            ) from exc
        payload = decode_standard_json(raw, f"{file_path}: operator description")
        return cls.from_payload(payload, path=str(file_path), source=f"{file_path}: ")

    @classmethod
    def discover(
        cls, model_path: str | Path, override: Any = None
    ) -> "CommunicationOpSpec | None":
        """The description in effect, or ``None`` when nothing describes the backend.

        An already loaded spec or an explicit path wins; otherwise the file the
        planner leaves next to the SavedModel is read when present.
        """
        if isinstance(override, cls):
            return override
        if isinstance(override, (str, Path)):
            return cls.load(override)
        if override is not None:
            raise CommunicationContractError(
                f"operator description override must be a {cls.__name__} or a path, "
                f"got {type(override).__name__}"
            )
        path = cls.expected_path(model_path)
        if not path.is_file():
            logger.debug("operator description: none at %s", path)
            return None
        return cls.load(path)

    @classmethod
    def require(cls, model: Any, override: Any = None) -> "CommunicationOpSpec":
        """``discover`` for one stage entry; a missing description is an error."""
        spec = cls.discover(model.path, override)
        if spec is None:
            expected = cls.expected_path(model.path)
            raise CommunicationContractError(
                "the planner's operator description is missing: expected "
                f"{expected} next to {model.path}; materialisation and validation "
                "refuse to guess operator names"
            )
        return spec

    @staticmethod
    def expected_path(model_path: str | Path) -> Path:
        """Where the planner's description is looked up for one model."""
        return (
            Path(model_path).parent / CALL_OP_SPEC_DIRNAME / CALL_OP_SPEC_FILENAME
        )


def set_attr(attr_value: Any, proto: str, value: Any) -> None:
    """Write ``value`` into a NodeDef ``AttrValue`` following ``proto``."""
    if proto == TYPE:
        attr_value.type = _enum_of(value)
    elif proto == INT:
        attr_value.i = value
    elif proto == BOOL:
        attr_value.b = value
    elif proto == STRING:
        attr_value.s = value.encode("utf-8")
    elif proto in (LIST_TYPE, LIST_STRING, LIST_SHAPE):
        # Mark the list present even when it is empty so the attribute keeps
        # its field on the wire.
        attr_value.list.SetInParent()
        if proto == LIST_TYPE:
            attr_value.list.type.extend(_enum_of(item) for item in value)
        elif proto == LIST_STRING:
            attr_value.list.s.extend(item.encode("utf-8") for item in value)
        else:
            for shape in value:
                attr_value.list.shape.add().CopyFrom(tensor_shape_proto(shape))
    else:
        raise CommunicationContractError(f"unsupported attribute proto {proto!r}")


def read_attr(attr_value: Any, proto: str, *, label: str) -> Any:
    """Read a NodeDef attribute back in the plan's normalised form."""
    field = attr_value.WhichOneof("value")
    expected = _PROTO_FIELDS[proto]
    if field != expected:
        raise CommunicationContractError(
            f"{label} occupies AttrValue field {field!r}; the description "
            f"declares {expected!r}"
        )
    if proto == TYPE:
        return _name_of(attr_value.type)
    if proto == INT:
        return attr_value.i
    if proto == BOOL:
        return bool(attr_value.b)
    if proto == STRING:
        return attr_value.s.decode("utf-8")
    if proto == LIST_TYPE:
        return tuple(_name_of(item) for item in attr_value.list.type)
    if proto == LIST_STRING:
        return tuple(item.decode("utf-8") for item in attr_value.list.s)
    return tuple(_shape_from_proto(item) for item in attr_value.list.shape)


def _shape_from_proto(proto: Any) -> tuple[int | None, ...] | None:
    if proto.unknown_rank:
        return None
    return tuple(dim.size if dim.size >= 0 else None for dim in proto.dim)


def _enum_of(name: str) -> int:
    """The DataType enum of one dtype name."""
    from tensorflow.python.framework import dtypes

    return dtypes.as_dtype(name).as_datatype_enum


def _name_of(enum: int) -> str:
    """The dtype name of one DataType enum."""
    from tensorflow.python.framework import dtypes

    return dtypes.as_dtype(enum).name


def decode_standard_json(raw: bytes, label: str) -> Any:
    """Decode UTF-8 JSON without a repeated key, a non-standard number or
    nesting past the interpreter's recursion limit."""
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_keys,
            parse_constant=_standard_numbers_only,
        )
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise CommunicationContractError(f"{label} is not valid JSON ({exc})") from exc


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Decode a JSON object, refusing a key that appears more than once."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _standard_numbers_only(name: str) -> None:
    """Refuse the non-standard ``NaN`` and ``Infinity`` literals."""
    raise ValueError(f"{name} is not standard JSON")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_int64(value: Any) -> bool:
    return _is_int(value) and INT64_MIN <= value <= INT64_MAX


def _const_to_json(value: Any, proto: str) -> Any:
    if proto == LIST_SHAPE:
        return [None if shape is None else list(shape) for shape in value]
    if isinstance(value, tuple):
        return list(value)
    return value


def _keys(
    payload: Any, where: str, required: tuple[str, ...], optional: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Require a JSON object holding exactly ``required`` plus any of ``optional``."""
    if not isinstance(payload, dict):
        raise CommunicationContractError(f"{where} must be a JSON object")
    missing = sorted(set(required) - set(payload))
    unexpected = sorted(set(payload) - set(required) - set(optional))
    if missing or unexpected:
        allowed = ", ".join(
            item + ("?" if item in optional else "") for item in required + optional
        )
        raise CommunicationContractError(
            f"{where} must hold exactly the fields {allowed}: "
            f"missing {missing}, unexpected {unexpected}"
        )
    return payload


def _name(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise CommunicationContractError(f"{label} must be a non-empty string")
    return value


def _node_name(value: Any, label: str) -> str:
    if not is_node_name(value):
        raise CommunicationContractError(
            f"{label} {value!r} is not a valid TensorFlow node name"
        )
    return value


def _attributes(payload: Any, where: str, *, call_node: bool) -> tuple[AttributeSpec, ...]:
    """The attributes of one node, keyed by attribute name, in described order."""
    if not isinstance(payload, dict):
        raise CommunicationContractError(f"{where} must be a JSON object")
    return tuple(
        AttributeSpec.from_payload(
            _name(key, f"{where} key"), value, f"{where}.{key}", call_node=call_node
        )
        for key, value in payload.items()
    )


def _suffix(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise CommunicationContractError(f"{where}.suffix must be a non-empty string")
    return value


def _template(value: Any, where: str) -> str:
    label = f"{where}.template"
    if not isinstance(value, str) or not value:
        raise CommunicationContractError(f"{label} must be a non-empty string")
    # A misspelt placeholder is reported as such before anything else.
    rest = value
    for name in TEMPLATE_FIELDS:
        rest = rest.replace(f"{{{name}}}", "")
    stray = _STRAY_BRACE.search(rest)
    if stray:
        raise CommunicationContractError(
            f"{label} may reference {list(TEMPLATE_FIELDS)} only, got {stray.group(0)!r}"
        )
    if len(rest) == len(value):
        raise CommunicationContractError(
            f"{label} must reference {{caller}} or {{callee}}; a fixed value is a const"
        )
    return value


def _dtype_name(value: Any, label: str) -> str:
    """A canonical TensorFlow value-dtype name; references are refused."""
    from tensorflow.python.framework import dtypes

    if not isinstance(value, str) or not value:
        raise CommunicationContractError(f"{label} must be a TensorFlow dtype name")
    try:
        dtype = dtypes.as_dtype(value)
    except (TypeError, ValueError):
        raise CommunicationContractError(
            f"{label} {value!r} is not a TensorFlow dtype name"
        ) from None
    if dtype.as_datatype_enum >= _REFERENCE_DTYPES:
        raise CommunicationContractError(
            f"{label} {value!r} is a reference dtype; name the value dtype"
        )
    return dtype.name


def _normalise_const(value: Any, proto: str, where: str) -> Any:
    label = f"{where}.const"
    if proto == TYPE:
        return _dtype_name(value, label)
    if proto == INT:
        if not _is_int64(value):
            raise CommunicationContractError(f"{label} must be a 64-bit integer")
        return value
    if proto == BOOL:
        if not isinstance(value, bool):
            raise CommunicationContractError(f"{label} must be a boolean")
        return value
    if proto == STRING:
        if not isinstance(value, str):
            raise CommunicationContractError(f"{label} must be a string")
        return value
    if not isinstance(value, list):
        raise CommunicationContractError(f"{label} must be a list")
    if proto == LIST_TYPE:
        return tuple(_dtype_name(item, f"{label}[{index}]") for index, item in enumerate(value))
    if proto == LIST_STRING:
        if not all(isinstance(item, str) for item in value):
            raise CommunicationContractError(f"{label} must be a list of strings")
        return tuple(value)
    shapes = []
    for index, shape in enumerate(value):
        if shape is None:
            shapes.append(None)
            continue
        if not isinstance(shape, list) or not all(
            dim is None or (_is_int(dim) and dim >= 0) for dim in shape
        ):
            raise CommunicationContractError(
                f"{label}[{index}] must be null or a list of non-negative integers"
            )
        shapes.append(tuple(shape))
    return tuple(shapes)


def _document_template(value: Any, where: str, read: dict[str, int], *, in_each: bool) -> None:
    """Check one template and count the model facts its slots read."""
    if isinstance(value, dict):
        if SLOT in value:
            _slot(value, where, read, in_each=in_each)
            return
        for key, item in value.items():
            if not isinstance(key, str):
                raise CommunicationContractError(
                    f"{where} must be JSON: object keys must be strings"
                )
            _document_template(item, f"{where}.{key}", read, in_each=in_each)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _document_template(item, f"{where}[{index}]", read, in_each=in_each)
    elif value is None or isinstance(value, (str, bool, int)):
        return
    elif isinstance(value, float) and math.isfinite(value):
        return
    else:
        raise CommunicationContractError(f"{where} must be standard JSON")


def _slot(value: dict[str, Any], where: str, read: dict[str, int], *, in_each: bool) -> None:
    name = value[SLOT]
    if in_each:
        _keys(value, where, (SLOT,))
        if name != TENSOR:
            raise CommunicationContractError(
                f"{where} is inside an 'each' template, where only "
                f'{{"{SLOT}": "{TENSOR}"}} may appear, got {name!r}'
            )
        read[TENSOR] += 1
        return
    if name not in MODEL_SLOTS:
        raise CommunicationContractError(
            f"{where}.{SLOT} must be one of {list(MODEL_SLOTS)}, got {name!r}"
        )
    if name == TAGS:
        _keys(value, where, (SLOT,))
    else:
        _keys(value, where, (SLOT,), (EACH,))
        if EACH in value:
            inner: dict[str, int] = {TENSOR: 0}
            _document_template(value[EACH], f"{where}.{EACH}", inner, in_each=True)
            if not inner[TENSOR]:
                raise CommunicationContractError(
                    f'{where}.{EACH} must read the tensor with {{"{SLOT}": "{TENSOR}"}}'
                )
    read[name] += 1


def _plain_filename(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _PLAIN_FILENAME.fullmatch(value):
        raise CommunicationContractError(
            f"{label} {value!r} is not a plain file name: one path component of letters, "
            "digits, '.', '_' or '-', not starting with a dot"
        )
    return value
