# SPDX-License-Identifier: Apache-2.0
"""Host-side validation of the v1 AVSG interleaved cold-pool manifest."""

import json
from dataclasses import dataclass, field
from itertools import pairwise

PAGE_ROWS = 128
STRIPE_ROWS = 128
_BANK_WIDTHS = (("kv", 1024), ("rope", 128))
_MAX_TARGETS = 16
_INT32_MAX = (1 << 31) - 1
_INT64_MAX = (1 << 63) - 1


@dataclass(frozen=True)
class PoolBinding:
    """Immutable identity of the complete registered layout, built only at bind time."""

    rows: int
    layers: frozenset[int]
    _identity: str = field(repr=False)

    @classmethod
    def bind(cls, pool: dict) -> "PoolBinding":
        rows = validate_pool(pool)
        # Ignore object key order but preserve target order, addresses, rights and generation.
        return cls(rows, frozenset(layer["id"] for layer in pool["layers"]), json.dumps(pool, sort_keys=True))


def _fields(obj: dict, name: str, *keys: str) -> None:
    if not isinstance(obj, dict) or obj.keys() != set(keys):
        raise ValueError(f"invalid {name} fields, expected {', '.join(keys)}")


def _integer(obj: dict, key: str, minimum: int = 0) -> int:
    value = obj[key]
    # JSON booleans and integral floats compare equal to Python integers.
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return value


def _identifier(obj: dict, key: str) -> str:
    value = obj[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {key}")
    return value


def _check_layers(layers: list) -> None:
    if not isinstance(layers, list) or not layers:
        raise ValueError("missing layers")
    ids = set()
    for layer in layers:
        _fields(layer, "layer", "id", "kv_offset", "rope_offset")
        layer_id = _integer(layer, "id")
        if layer_id in ids:
            raise ValueError("duplicate layer")
        ids.add(layer_id)
        _integer(layer, "kv_offset")
        _integer(layer, "rope_offset")


def _check_regions(target: dict, layers: list, rows: int) -> None:
    # Both banks share a peer's address space. Different peers may use the same addresses.
    intervals = []
    for bank, width in _BANK_WIDTHS:
        region = target[bank]
        _fields(region, bank, "base", "bytes", "access", "channel")
        _identifier(region, "channel")
        if region["access"] != "rw":
            raise ValueError("missing read or write permission")
        base = _integer(region, "base", 1)
        limit = base + _integer(region, "bytes", 1)
        for layer in layers:
            start = base + layer[f"{bank}_offset"]
            end = start + rows * width
            if not end <= limit <= _INT64_MAX:
                raise ValueError("outside registration")
            intervals.append((start, end))
    if any(end > start for (_, end), (start, _) in pairwise(sorted(intervals))):
        raise ValueError("aliased layer or bank")


def validate_pool(pool: dict) -> int:
    """Validate the deinterleave object and return the exclusive main KV row limit.

    The transport must separately verify live registrations and generation at binding time.
    """
    _fields(
        pool,
        "deinterleave",
        "version",
        "pool_id",
        "generation",
        "row_space",
        "transport",
        "dtype",
        "page_rows",
        "stripe_rows",
        "rows_per_target",
        "banks",
        "layers",
        "targets",
    )
    if (_integer(pool, "version"), pool["row_space"], pool["transport"]) != (1, "main_physical", "kvgather_read"):
        raise ValueError("unsupported pool")
    _identifier(pool, "pool_id")
    _integer(pool, "generation", 1)
    if (pool["dtype"], _integer(pool, "page_rows"), _integer(pool, "stripe_rows")) != (
        "bfloat16",
        PAGE_ROWS,
        STRIPE_ROWS,
    ):
        raise ValueError("unsupported layout")
    rows = _integer(pool, "rows_per_target", 1)
    if rows % STRIPE_ROWS:
        raise ValueError("partial stripe")
    _fields(pool["banks"], "banks", "kv", "rope")
    for bank, width in _BANK_WIDTHS:
        layout = pool["banks"][bank]
        keys = ("row_bytes", "stride_bytes", "page_bytes")
        _fields(layout, bank, *keys)
        if tuple(_integer(layout, key) for key in keys) != (width, width, PAGE_ROWS * width):
            raise ValueError("unsupported stride or page size")

    _check_layers(pool["layers"])
    targets = pool["targets"]
    if not isinstance(targets, list) or not 1 <= len(targets) <= _MAX_TARGETS:
        raise ValueError("invalid targets")
    total_rows = rows * len(targets)
    if total_rows - 1 > _INT32_MAX:
        raise ValueError("physical row IDs must fit int32")
    peers = set()
    for target in targets:
        _fields(target, "target", "peer", "kv", "rope")
        peer = _identifier(target, "peer")
        if peer in peers:
            raise ValueError("invalid targets, duplicate peer")
        peers.add(peer)
        _check_regions(target, pool["layers"], rows)
    return total_rows
