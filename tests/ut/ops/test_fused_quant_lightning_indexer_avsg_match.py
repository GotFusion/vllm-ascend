# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
import torch
from torch.utils.cpp_extension import load

from tests.e2e.nightly.single_node.ops.singlecard_ops.avsg_match_reference import cpu_avsg_match


@pytest.fixture(scope="module")
def prepare_outputs(tmp_path_factory):
    # The CPU UT job has no CANN runtime. Compile only the actual ATen Meta
    # implementation, so invalid shapes exercise the same checks as NPU launches.
    build = tmp_path_factory.mktemp("avsg_meta")
    source = build / "meta.cpp"
    source.write_text(
        '#include "avsg_match_outputs.h"\n'
        "#include <torch/library.h>\n"
        "auto ub_budget(int64_t usable, int64_t pages, int64_t capacity, int64_t q) {\n"
        "    auto budget = avsg_match::DecodeUbBudget(usable, pages, capacity, q);\n"
        "    return std::make_tuple(int64_t(budget.li), int64_t(budget.ld), int64_t(budget.match),\n"
        "                           int64_t(avsg_match::LdTrunkElements(usable, q)), budget.Fits(usable));\n"
        "}\n"
        "TORCH_LIBRARY(avsg_meta_ut, m) {\n"
        '    m.def("ub_budget", &ub_budget);\n'
        "    m.def(vllm_ascend::avsg::kFusedQuantIndexerMatchSchema, &vllm_ascend::avsg::prepare_avsg_match_outputs);\n"
        "}\n"
    )
    op_dir = Path(__file__).resolve().parents[3] / "csrc/attention/fused_quant_lightning_indexer_avsg_match"
    load(
        name="vllm_avsg_meta_ut",
        sources=[str(source)],
        extra_include_paths=[str(op_dir)],
        build_directory=str(build),
        is_python_module=False,
    )
    return torch.ops.avsg_meta_ut.npu_fused_quant_lightning_indexer_avsg_match


def meta_inputs(batch=1, queries=1, capacity=4096, device="meta"):
    rows = batch * queries
    pages = 512
    shapes = [
        (rows, 32, 128),
        (pages * batch, 128, 1, 128),
        (rows, 32),
        (rows, 32),
        (pages * batch, 128, 1),
        (batch + 1,),
        (batch,),
        (batch, pages),
        (batch, capacity // 128),
        (batch, 2 * capacity),
    ]
    dtypes = [torch.float8_e4m3fn] * 2 + [torch.float32] * 3 + [torch.int32] * 5
    return [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in zip(shapes, dtypes)]


@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.parametrize(("queries", "capacity"), [(1, 4096), (1, 8192), (4, 8192)])
def test_avsg_output_contract(prepare_outputs, batch, queries, capacity):
    rows = batch * queries
    inputs = meta_inputs(batch, queries, capacity)
    slots, hits, mapping, counts = prepare_outputs(*inputs)
    assert [x.shape for x in (slots, hits, mapping, counts)] == [
        (rows, 1, 2048),
        (batch,),
        (rows, 1, 2048, 2),
        (rows, 1),
    ]
    assert all(x.dtype == torch.int32 and x.is_meta for x in (slots, hits, mapping, counts))


@pytest.mark.parametrize(
    ("index", "change", "message"),
    [
        (0, lambda x: x.to(torch.bfloat16), "FP8"),
        (2, lambda x: x.to(torch.bfloat16), "weights"),
        (4, lambda x: x.squeeze(-1), "key_dequant_scale"),
        (5, lambda x: x.unsqueeze(0), "cu_seqlens_q"),
        (5, lambda x: x[:-1], "cu_seqlens_q"),
        (7, lambda x: x[:, :1], "full block table"),
        (9, lambda x: x[:, :-1], "status must have shape"),
        (9, lambda x: torch.empty_like(x).repeat_interleave(2, dim=1)[:, ::2], "contiguous"),
    ],
)
def test_avsg_rejects_malformed_tensors(prepare_outputs, index, change, message):
    inputs = meta_inputs()
    inputs[index] = change(inputs[index])
    with pytest.raises(RuntimeError, match=message):
        prepare_outputs(*inputs)


def test_avsg_rejects_four_queries_in_4k(prepare_outputs):
    with pytest.raises(RuntimeError, match="Q=4 with 8K"):
        prepare_outputs(*meta_inputs(1, 4, 4096))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quant_mode": 2},
        {"quant_mode": 3},
        {"quant_mode": 4},
        {"quant_mode": 5},
        {"topk": 1024},
        {"mask_mode": 0},
        {"cmp_ratio": 4},
        {"selection_topk_block_size": 2},
        {"clear_mtp_tail": False},
        {"seqused_q": torch.empty(1, dtype=torch.int32, device="meta")},
        {"cmp_residual_k": torch.empty(1, dtype=torch.int32, device="meta")},
    ],
)
def test_unavailable_modes_are_rejected(prepare_outputs, kwargs):
    with pytest.raises(RuntimeError, match="supported attributes|must be None"):
        prepare_outputs(*meta_inputs(), **kwargs)


def test_explicit_defaults_and_page_views(prepare_outputs):
    inputs = meta_inputs()
    for index in (1, 4):
        shape = inputs[index].shape
        inputs[index] = inputs[index].new_empty((2 * shape[0] + 1, *shape[1:]))[1::2]
        assert not inputs[index].is_contiguous() and inputs[index].storage_offset() > 0
    outputs = prepare_outputs(
        *inputs,
        1,
        seqused_q=None,
        cmp_residual_k=None,
        topk=2048,
        mask_mode=3,
        cmp_ratio=1,
        selection_topk_block_size=1,
        clear_mtp_tail=True,
    )
    assert outputs[0].shape == (1, 1, 2048)


@pytest.mark.parametrize("index", [1, 4])
def test_overlapping_pages(prepare_outputs, index):
    inputs = meta_inputs()
    tensor = inputs[index]
    inputs[index] = tensor.as_strided(tensor.shape, (1, *tensor.stride()[1:]))
    with pytest.raises(RuntimeError, match="non-overlapping pages"):
        prepare_outputs(*inputs)


def test_noncontiguous_inner_key(prepare_outputs):
    inputs = meta_inputs()
    inputs[1] = inputs[1].transpose(1, 3)
    with pytest.raises(RuntimeError, match="contiguous page contents"):
        prepare_outputs(*inputs)


def test_match_ub_budget(prepare_outputs):
    inputs = meta_inputs(1, 4, 8192)
    inputs[7] = inputs[7].new_empty((1, 32768))
    with pytest.raises(RuntimeError, match="UB budget"):
        prepare_outputs(*inputs)


def test_status_alias_on_paged_scale(prepare_outputs):
    inputs = meta_inputs(device="cpu")
    page_count = inputs[4].shape[0]
    state_words = inputs[9].numel()
    # A contiguous status can live in the gap after scale page 0. Moving it
    # one element left makes it overwrite that page's last FP32 scale.
    pitch = state_words + 128
    backing = torch.empty((page_count, pitch), dtype=torch.float32)
    inputs[4] = backing[:, :128].unsqueeze(-1)
    base = backing.view(torch.int32).view(-1)
    inputs[9] = base[128:pitch].view_as(inputs[9])
    assert prepare_outputs(*inputs)[0].shape == (1, 1, 2048)
    inputs[9] = base[127 : pitch - 1].view_as(inputs[9])
    with pytest.raises(RuntimeError, match="status must not overlap"):
        prepare_outputs(*inputs)


@pytest.mark.parametrize(("q", "li_peak", "ld_trunk"), [(1, 195360, 25088), (4, 219936, 22016)])
def test_actual_950dt_ub_budget(prepare_outputs, q, li_peak, ld_trunk):
    budget = torch.ops.avsg_meta_ut.ub_budget
    li, ld, match, trunk, fits = budget(253952, 512, 8192, q)
    assert li == li_peak and ld == 253728 and trunk == ld_trunk
    assert fits and match < 253952
    assert not budget(li_peak - 32, 512, 8192, q)[-1]
    assert budget(li_peak, 512, 8192, q)[-1]
    assert not budget(253952, 32768, 8192, q)[-1]
    assert budget(32768, 512, 8192, q)[3] == 0


@pytest.mark.parametrize(
    ("positions", "winner"),
    [([0, 31], 0), ([0, 32], 32), ([60, 61, 62, 63, 64, 65], 64), ([793, 1238, 1803, 1815], 1803)],
)
def test_cpu_reference_950dt_duplicate_bucket(positions, winner):
    capacity, page, residue = 4096, 128, 3072
    ids = torch.arange(2048, dtype=torch.int32)
    for i, position in enumerate(positions):
        ids[position] = residue + i * capacity
    length = 65536
    before = torch.full((1, capacity * 2), -1, dtype=torch.int32)
    full = torch.arange(length // page).int().view(1, -1)
    hot = torch.arange(capacity // page).int().view(1, -1)
    slots, hits, mapping, counts, after = cpu_avsg_match(ids.view(1, 1, -1), before, full, hot, [0, 1], [length], page)
    torch.testing.assert_close(slots.flatten(), torch.arange(len(ids), dtype=torch.int32))
    torch.testing.assert_close(mapping[0, 0, :, 0], ids)
    torch.testing.assert_close(mapping[0, 0, :, 1], slots.flatten())
    assert hits.item() == 0 and counts.item() == len(ids)
    # All inserted records stay resident; the common bucket references exactly one of the candidates.
    state = after.view(capacity, 2)
    torch.testing.assert_close(state[: len(ids), 0], (8 << 24) | ids)
    assert state[residue * 2039 % capacity, 1].item() == ((int(ids[winner]) * capacity) & 0x7FFFFF) | winner
