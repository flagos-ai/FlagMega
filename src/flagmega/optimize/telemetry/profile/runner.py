# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Load an executable artifact and run repeatable profiling steps."""

from __future__ import annotations

import gc
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize.core.errors import StateError
from flagmega.optimize.telemetry.profile.schema import MIN_STEPS, _require
from flagmega.runtime.hal import device_namespace, prepare_device_io


def _slot_key(slot: Mapping[str, object], index: int) -> str:
    """The canonical key binding a value to one ``prepare`` slot."""

    for field in ("buffer", "name"):
        text = str(slot.get(field, "") or "")
        if text:
            return text
    return str(index)


def _slot_label(slot: Mapping[str, object], index: int) -> str:
    """The human-facing name of one ``prepare`` slot."""

    for field in ("name", "buffer"):
        text = str(slot.get(field, "") or "")
        if text:
            return text
    return str(index)


def _is_logits_token_state_kind(kind: object) -> bool:
    return isinstance(kind, str) and (
        kind == "logits_token_state" or kind.endswith("_logits_token_state")
    )


class _ArtifactRunner:
    """Run one artifact step at a time, mirroring ``flagmega artifact run``.

    The artifact ABI is the one the CLI already executes.  Keep the two step
    contracts in sync when a new result kind is added.
    """

    def __init__(self, torch: Any, artifact: Path, inputs: tuple[str, ...], device: str) -> None:
        from flagmega.runtime import load as load_runtime

        self.torch = torch
        self.device = device
        # Inputs are deserialized before load_runtime reaches the HAL, so the
        # accelerator extension must be initialized here first (e.g. torch_gcu
        # registers the torch.load hooks for map_location="gcu:N").
        prepare_device_io(torch, device)
        self.inputs = [torch.load(path, map_location=device, weights_only=True) for path in inputs]
        self.runtime = load_runtime(str(artifact), device=device)
        self.stateful = hasattr(self.runtime, "create_state")
        self.result_kind = getattr(self.runtime, "result_kind", None)
        self._prefill_mode = bool(
            self.stateful
            and hasattr(self.runtime, "prefill_into")
            and self.inputs
            and hasattr(self.inputs[0], "ndim")
            and self.inputs[0].ndim == 1
            and int(self.inputs[0].numel()) > 1
        )
        self._prefill_inputs = (
            [tensor.detach().cpu() for tensor in self.inputs] if self._prefill_mode else None
        )
        self.arguments: tuple[Any, ...] | None = None
        if not self.stateful:
            self.arguments = self._stateless_arguments()
            self.result_kind = "tensor"
        elif len(self.inputs) not in (1,):
            # A stateful runtime may take one reusable input or one per step;
            # the caller's step count is enforced by the cursor below.
            _require(
                len(self.inputs) >= MIN_STEPS,
                "a stateful artifact takes one reusable input tensor or one per step",
            )
            _require(
                self.result_kind == "tensor_state" or _is_logits_token_state_kind(self.result_kind),
                f"stateful runtime has unsupported result contract {self.result_kind!r}",
            )
        self.state: Any = None
        self.outputs: Any = None
        self._prepared = False
        self._cursor = 0

    def reset(self) -> None:
        self._cursor = 0
        self._prepared = False
        if not self.stateful:
            return
        reset_state = getattr(self.runtime, "reset_state", None)
        if self.state is not None and reset_state is not None:
            reset_state(self.state)
        else:
            self.state = None
            self.outputs = None
            self.state = self.runtime.create_state()
        if _is_logits_token_state_kind(self.result_kind):
            if self.outputs is None:
                self.outputs = self.runtime.create_outputs()
            if not self._prefill_mode:
                self.runtime.prepare(
                    self._input(),
                    self.state,
                    logits=self.outputs[0],
                    next_token=self.outputs[1],
                )
        elif self.result_kind == "tensor_state":
            self.outputs = self.runtime.create_outputs()
            self.runtime.prepare(self._input(), self.state, output=self.outputs)
        else:  # pragma: no cover - guarded in __init__
            raise StateError(f"stateful runtime has unsupported result contract {self.result_kind!r}")
        self._prepared = True

    def step(self) -> None:
        if not self.stateful:
            if not self._prepared:
                self.runtime.prepare(*self.arguments)
                self._prepared = True
            run = getattr(self.runtime, "run", None)
            if run is not None:
                run(*self.arguments)
            else:
                # Full-model call-graph artifacts publish ``prepare`` and
                # ``run_into`` only; the external buffers are the ABI.
                self.runtime.run_into(*self.arguments)
            return
        if self._prefill_mode:
            assert self._prefill_inputs is not None
            reset_state = getattr(self.runtime, "reset_state", None)
            if getattr(self.state, "length", 0) and reset_state is not None:
                reset_state(self.state)
            index = min(self._cursor, len(self._prefill_inputs) - 1)
            self._cursor += 1
            self.runtime.prefill_into(
                self.outputs[0], self.outputs[1], self._prefill_inputs[index], self.state
            )
            return
        if _is_logits_token_state_kind(self.result_kind):
            self.runtime.run_into(self.outputs[0], self.outputs[1], self._input(), self.state)
        else:
            self.runtime.run_into(self.outputs, self._input(), self.state)

    def close(self) -> None:
        close = getattr(self.runtime, "close", None)
        if close is not None:
            close(synchronize=False)
        self.state = None
        self.outputs = None
        self.arguments = None
        self.runtime = None
        gc.collect()
        namespace = device_namespace(self.torch, self.device)
        if namespace is not None and hasattr(namespace, "empty_cache"):
            namespace.empty_cache()

    def _stateless_arguments(self) -> tuple[Any, ...]:
        """Bind the loaded files to the runtime's published input slots.

        A stateless runtime declares the caller-owned values its ``prepare``
        takes positionally (``prepare_arguments``): the raw call-graph ABI
        publishes every external buffer, entry outputs included, while a
        narrow adapter publishes only its entry inputs and allocates the
        output itself.  Bind by that contract, never by the wider buffer
        list.  Accepted shapes: one file per slot, one sequence bundle in
        slot order, or one mapping keyed by slot buffer id or name.
        """

        slots = self._input_slots()
        if not slots:
            _require(
                len(self.inputs) == 1,
                "a stateless artifact that publishes no input slots takes one input file",
            )
            return (self.inputs[0],)
        names = self._slot_names(slots)
        arity = len(slots)
        if len(self.inputs) > 1:
            _require(
                len(self.inputs) == arity,
                f"the artifact takes {arity} input value(s) ({names}); "
                f"got {len(self.inputs)} --input file(s)",
            )
            return tuple(self.inputs)
        item = self.inputs[0]
        if isinstance(item, Mapping):
            return self._named_arguments(item, slots)
        if isinstance(item, (tuple, list)):
            _require(
                len(item) == arity,
                f"the artifact takes {arity} input value(s) ({names}); "
                f"the bundle has {len(item)}",
            )
            return tuple(item)
        _require(
            arity == 1,
            f"the artifact takes {arity} input value(s) ({names}); "
            "pass one --input per value or a single .pt bundle",
        )
        return (item,)

    def _input_slots(self) -> tuple[Mapping[str, object], ...]:
        """The values ``prepare`` takes, falling back to the published buffers."""

        slots = getattr(self.runtime, "prepare_arguments", None)
        if slots is None:
            slots = getattr(self.runtime, "external_arguments", None)
        return tuple(slots or ())

    def _slot_names(self, slots: Sequence[Mapping[str, object]]) -> str:
        names = [_slot_label(slot, index) for index, slot in enumerate(slots)]
        if len(set(names)) < len(names):
            names = [_slot_key(slot, index) for index, slot in enumerate(slots)]
        return ", ".join(names)

    def _named_arguments(
        self, bundle: Mapping[Any, Any], slots: Sequence[Mapping[str, object]]
    ) -> tuple[Any, ...]:
        keys = [_slot_key(slot, index) for index, slot in enumerate(slots)]
        known = set(keys)
        aliases: dict[str, str] = {}
        for slot, key in zip(slots, keys, strict=True):
            name = str(slot.get("name", "") or "")
            if name and name not in known:
                aliases.setdefault(name, key)
        published = {
            str(argument.get("buffer"))
            for argument in getattr(self.runtime, "external_arguments", ()) or ()
        }
        values: dict[str, Any] = {}
        for key, value in bundle.items():
            text = str(key)
            slot = text if text in known else aliases.get(text)
            if slot is None:
                if text in published:
                    raise StateError(
                        f"external buffer {text!r} is not an input this artifact binds; "
                        f"its entry input(s): {', '.join(keys)}"
                    )
                raise StateError(
                    f"unknown external buffer {text!r}; the artifact publishes: {', '.join(keys)}"
                )
            _require(slot not in values, f"external buffer {slot!r} is bound twice")
            values[slot] = value
        missing = [key for key in keys if key not in values]
        _require(
            not missing,
            f"the input bundle is missing external buffers: {', '.join(missing)}",
        )
        return tuple(values[key] for key in keys)

    def _input(self) -> Any:
        index = min(self._cursor, len(self.inputs) - 1)
        self._cursor += 1
        return self.inputs[index]
