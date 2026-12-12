# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.avsg_match_reference import cpu_avsg_match

# Loading just the carrier keeps this CPU test independent of the plugin bootstrap.
AvsgQ1Selection = run_path(str(Path(__file__).resolve().parents[3] / "vllm_ascend/attention/avsg_decode.py"))[
    "AvsgQ1Selection"
]


def test_reconstruct_shared_indices_and_translate_misses_across_decode_steps():
    block_size = 128
    capacity = 8192
    owners = torch.tensor([2, 0], dtype=torch.int32)
    hot_pages = capacity // block_size
    pages = torch.arange(128, dtype=torch.int32)
    index_table = torch.stack((1000 + pages.flip(0), 2000 + pages))
    main_table = torch.stack((3000 + pages.roll(11), 4000 + pages.flip(0)))
    batch = SimpleNamespace(
        table=owners[:, None] * hot_pages + pages[:hot_pages],
        status=torch.full((2, 2 * capacity), -1, dtype=torch.int32),
    )
    steps = [
        ([[2, 11999, 8451, -1], [12000, 71, 1, -1]], [[2, 11999, 8451], [12000, 71, 1]]),
        ([[8451, 13, 2, -1], [71, 56, 12000, -1]], [[13], [56]]),
        ([[13, 2, -1, -1], [71, 12000, 1, -1]], [[], []]),
    ]
    for selected, expected_misses in steps:
        indices = torch.tensor(selected, dtype=torch.int32).unsqueeze(1)
        slots, _, mapping, counts, batch.status = cpu_avsg_match(
            indices, batch.status, index_table, batch.table, [0, 1, 2], [16384, 16384], block_size
        )
        result = AvsgQ1Selection(slots, mapping, counts, batch)
        torch.testing.assert_close(result.logical_indices(), indices)
        actual = result.main_kv_mapping(main_table, block_size)
        expected = torch.full_like(mapping, -1)
        for row, missing in enumerate(expected_misses):
            assert counts[row, 0] == len(missing)
            for pos, token in enumerate(missing):
                expected[row, 0, pos, 0] = main_table[row, token // block_size] * block_size + token % block_size
                selected_pos = selected[row].index(token)
                expected[row, 0, pos, 1] = owners[row] * capacity + slots[row, 0, selected_pos]
        torch.testing.assert_close(actual, expected)


def test_ignore_undefined_slots_and_destinations_before_gathering():
    # A rejected G invocation leaves slot addresses undefined. Tail pairs after
    # counts are also outside the copy plan, independent of their stored values.
    batch = SimpleNamespace(
        table=torch.tensor([[0], [1]], dtype=torch.int32),
        status=torch.tensor([[7 << 24 | 1, 123, -1, 456], [-1, 0, -1, 0]], dtype=torch.int32),
    )
    slots = torch.tensor([[[0, 1, -1]], [[99999, -7, 88]]], dtype=torch.int32)
    counts = torch.tensor([[1], [-1]], dtype=torch.int32)
    mapping = torch.full((2, 1, 3, 2), 99999, dtype=torch.int32)
    mapping[0, 0, 0, 1] = 0
    result = AvsgQ1Selection(slots, mapping, counts, batch)
    expected_indices = torch.tensor([[[1, -1, -1]], [[-1, -1, -1]]], dtype=slots.dtype)
    torch.testing.assert_close(result.logical_indices(), expected_indices)
    expected = torch.full_like(mapping, -1)
    expected[0, 0, 0] = torch.tensor([11, 0])
    torch.testing.assert_close(result.main_kv_mapping(torch.tensor([[5], [6]], dtype=torch.int32), 2), expected)
