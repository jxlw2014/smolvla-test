from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch

_ACTION_KEY = "action"
_IS_PAD_SUFFIX = "_is_pad"

_PYTHON_LIST_KEYS = frozenset({"task"})


def _is_tensor_list(values: list[Any]) -> bool:
    return all(torch.is_tensor(v) for v in values)


def _stack_or_pad(values: list[torch.Tensor]) -> tuple[torch.Tensor, list[int] | None]:
    if len(values) == 1:
        return values[0].unsqueeze(0), None

    shapes = [tuple(v.shape) for v in values]
    if len(set(shapes)) == 1:
        return torch.stack(values, dim=0), None

    time_dim = max(s[0] for s in shapes)
    rest = shapes[0][1:]
    out = torch.zeros((len(values), time_dim) + rest, dtype=values[0].dtype)
    for i, v in enumerate(values):
        out[i, : v.shape[0]] = v
    return out, [int(v.shape[0]) for v in values]


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """
    TODO(liuw50) may still have some unknown issues, needs to double check later
    """
    if not batch:
        return {}

    grouped: dict[str, list[Any]] = defaultdict(list)
    for item in batch:
        for key, value in item.items():
            grouped[key].append(value)

    out: dict[str, Any] = {}

    for key in list(grouped):
        if (
            key.endswith(_IS_PAD_SUFFIX)
            and _is_tensor_list(grouped[key])
            and len(set(tuple(v.shape) for v in grouped[key])) == 1
        ):
            out[key] = torch.stack(grouped.pop(key), dim=0)

    ragged_action_lengths: list[int] | None = None
    for key, values in grouped.items():
        first = values[0]
        if key in _PYTHON_LIST_KEYS:
            out[key] = list(values)
            continue
        if torch.is_tensor(first):
            stacked, real_lengths = _stack_or_pad(values)
            if key == _ACTION_KEY and real_lengths is not None:
                ragged_action_lengths = real_lengths
            out[key] = stacked
        else:
            out[key] = values[0] if len(values) == 1 else values

    pad_key = f"{_ACTION_KEY}{_IS_PAD_SUFFIX}"
    if pad_key not in out and ragged_action_lengths is not None:
        max_len = max(ragged_action_lengths)
        mask = torch.zeros((len(ragged_action_lengths), max_len), dtype=torch.bool)
        for i, n in enumerate(ragged_action_lengths):
            mask[i, n:] = True  # True => padding step
        out[pad_key] = mask

    return out
