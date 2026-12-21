# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
import torch
from torch.utils.cpp_extension import load

from tests.e2e.nightly.single_node.ops.singlecard_ops.avsg_match_reference import assert_step_states, cpu_avsg_match


@pytest.fixture(scope="module")
def prepare_outputs(tmp_path_factory):
    # The CPU UT job has no CANN runtime. Compile only the actual ATen Meta
    # implementation, so invalid shapes exercise the same checks as NPU launches.
    build = tmp_path_factory.mktemp("avsg_meta")
    source = build / "meta.cpp"
    source.write_text(
        '#include "avsg_match_outputs.h"\n'
        '#include "../quant_lightning_indexer_v2/quant_lightning_indexer_v2_inputs.h"\n'
        "#include <torch/library.h>\n"
        "auto ub_budget(int64_t usable, int64_t pages, int64_t capacity, int64_t q, int64_t mode) {\n"
        "    auto budget = avsg_match::ModeUbBudget(usable, pages, capacity, q, mode);\n"
        "    return std::make_tuple(int64_t(budget.li), int64_t(budget.ld), int64_t(budget.match),\n"
        "                           int64_t(avsg_match::LdTrunkElements(usable, q)), budget.Fits(usable));\n"
        "}\n"
        "auto packed_layout(const at::Tensor& t) {\n"
        "    vllm_ascend::avsg::PackedFp4Tensor v(t);\n"
        "    return std::make_tuple(std::vector<int64_t>(v.sizes.begin(), v.sizes.end()),\n"
        "        std::vector<int64_t>(v.strides.begin(), v.strides.end()), v.offset, v.storageElements);\n"
        "}\n"
        "auto qli_inputs(const at::Tensor& q, const at::Tensor& k, int64_t mode) {\n"
        "    std::vector<int64_t> layout;\n"
        "    vllm_ascend::qli_v2::LaunchWithQk(q, k, mode, [&](const auto& query, const auto& key, int64_t stride) {\n"
        "        if constexpr (std::is_same_v<std::decay_t<decltype(key)>, at::Tensor>) {\n"
        "            layout = {query.size(-1), key.size(-1), stride, key.storage_offset()};\n"
        "        } else {\n"
        "            layout = {query.sizes.back(), key.sizes.back(), stride, key.offset};\n"
        "        }\n"
        "    });\n"
        "    return layout;\n"
        "}\n"
        "TORCH_LIBRARY(avsg_meta_ut, m) {\n"
        '    m.def("qli_inputs", &qli_inputs);\n'
        '    m.def("ub_budget", &ub_budget);\n'
        '    m.def("packed_layout", &packed_layout);\n'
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


def meta_inputs(batch=1, queries=1, capacity=4096, device="meta", *, pages=512, heads=32, page_size=128):
    rows = batch * queries
    shapes = [
        (rows, heads, 128),
        (pages * batch, page_size, 1, 128),
        (rows, heads),
        (rows, heads),
        (pages * batch, page_size, 1),
        (batch + 1,),
        (batch,),
        (batch, pages),
        (batch, capacity // page_size),
        (batch, 2 * capacity),
    ]
    dtypes = [torch.float8_e4m3fn] * 2 + [torch.float32] * 3 + [torch.int32] * 5
    return [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in zip(shapes, dtypes)]


@pytest.mark.parametrize("mode", [1, 3, 5])
@pytest.mark.parametrize("page_size", [16, 64, 1024], ids=["p16", "p64", "p1024"])
def test_odd_page_table_width(prepare_outputs, page_size, mode):
    kwargs = dict(batch=2, queries=2, capacity=4096, pages=2048 // page_size + 1, page_size=page_size)
    inputs = meta_inputs(**kwargs) if mode == 1 else mx_inputs(mode, **kwargs)
    assert prepare_outputs(*inputs, mode)[0].shape == (4, 1, 2048)


@pytest.mark.parametrize("mode", [1, 3, 5])
@pytest.mark.parametrize("heads", [16, 24], ids=["h16", "h24"])
def test_small_query_head_counts(prepare_outputs, mode, heads):
    kwargs = dict(batch=4, queries=3, capacity=8192, heads=heads)
    inputs = meta_inputs(**kwargs) if mode == 1 else mx_inputs(mode, **kwargs)
    assert prepare_outputs(*inputs, mode)[0].shape == (12, 1, 2048)


@pytest.mark.parametrize("page_size", [8, 48, 192, 2048])
def test_reject_nonrepresentable_pages(prepare_outputs, page_size):
    with pytest.raises(RuntimeError, match="power-of-two P"):
        prepare_outputs(*meta_inputs(page_size=page_size))


@pytest.mark.parametrize("mode", [1, 3, 5])
def test_small_pages_overflow_match_budget(prepare_outputs, mode):
    kwargs = dict(batch=4, queries=4, capacity=16384, pages=131072 // 16, page_size=16)
    inputs = meta_inputs(**kwargs) if mode == 1 else mx_inputs(mode, **kwargs)
    with pytest.raises(RuntimeError, match="UB budget exceeded"):
        prepare_outputs(*inputs, mode)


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
        (7, lambda x: x[:, :0], "full block table"),
        (9, lambda x: x[:, :-1], "status must have shape"),
        (9, lambda x: torch.empty_like(x).repeat_interleave(2, dim=1)[:, ::2], "contiguous"),
    ],
)
def test_avsg_rejects_malformed_tensors(prepare_outputs, index, change, message):
    inputs = meta_inputs()
    inputs[index] = change(inputs[index])
    with pytest.raises(RuntimeError, match=message):
        prepare_outputs(*inputs)


@pytest.mark.parametrize(("queries", "capacity"), [(4, 4096), (2, 2048), (1, 6144)])
def test_avsg_rejects_unsupported_cache_geometry(prepare_outputs, queries, capacity):
    with pytest.raises(RuntimeError, match="supported|capacity|hot cache"):
        prepare_outputs(*meta_inputs(1, queries, capacity))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quant_mode": 2},
        {"quant_mode": 4},
        {"topk": 96},
        {"mask_mode": 0},
        {"cmp_ratio": 4},
        {"selection_topk_block_size": 2},
        {"clear_mtp_tail": False},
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
    li, ld, match, trunk, fits = budget(253952, 512, 8192, q, 1)
    assert li == li_peak and ld == 253728 and trunk == ld_trunk
    assert fits and match < 253952
    assert not budget(li_peak - 32, 512, 8192, q, 1)[-1]
    assert budget(li_peak, 512, 8192, q, 1)[-1]
    assert not budget(253952, 32768, 8192, q, 1)[-1]
    assert budget(32768, 512, 8192, q, 1)[3] == 0
    # MX loads both scales on Cube. MXFP4 also halves the Fixpipe buffer.
    assert budget(253952, 512, 8192, q, 3)[0] == li_peak - 18432
    assert budget(253952, 512, 8192, q, 5)[0] == li_peak - 18432 - 32768


def mx_inputs(mode, *, carrier=None, batch=1, queries=1, capacity=8192, heads=32, pages=512, page_size=128):
    inputs = meta_inputs(batch, queries, capacity, heads=heads, pages=pages, page_size=page_size)
    rows = batch * queries
    physical_pages = inputs[1].shape[0]
    if mode == 5:
        dtype = carrier if carrier is not None else torch.uint8
        inputs[0] = torch.empty(rows, heads, 64, dtype=dtype, device="meta")
        inputs[1] = torch.empty(physical_pages, page_size, 1, 64, dtype=dtype, device="meta")
    inputs[3] = torch.empty(rows, heads, 2, 2, device="meta", dtype=torch.float8_e8m0fnu)
    inputs[4] = torch.empty(physical_pages, page_size, 1, 2, 2, device="meta", dtype=torch.float8_e8m0fnu)
    return inputs


@pytest.mark.parametrize("mode", [1, 3, 5])
@pytest.mark.parametrize(
    ("batch", "queries", "capacity", "heads", "pages"),
    [
        (1, 1, 2048, 32, 512),
        (8, 1, 2048, 32, 512),
        (8, 2, 4096, 32, 512),
        (4, 4, 16384, 32, 1024),
        (8, 1, 4096, 64, 512),
        (8, 4, 8192, 64, 512),
        (32, 4, 8192, 64, 512),
        (4, 4, 8192, 64, 1024),
    ],
)
def test_extended_decode_shapes(prepare_outputs, mode, batch, queries, capacity, heads, pages):
    if mode == 1:
        inputs = meta_inputs(batch, queries, capacity, heads=heads, pages=pages)
    else:
        inputs = mx_inputs(mode, batch=batch, queries=queries, capacity=capacity, heads=heads, pages=pages)
    slots, hits, mapping, counts = prepare_outputs(*inputs, mode)
    assert slots.shape == (batch * queries, 1, 2048)
    assert hits.shape == (batch,) and mapping.shape == (*slots.shape, 2) and counts.shape == (batch * queries, 1)


@pytest.mark.parametrize(("mode", "carrier"), [(3, None), (5, torch.uint8), (5, torch.float4_e2m1fn_x2)])
@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.parametrize(("queries", "capacity"), [(1, 4096), (1, 8192), (4, 8192)])
def test_mx_decode_shapes(prepare_outputs, mode, carrier, batch, queries, capacity):
    inputs = mx_inputs(mode, carrier=carrier, batch=batch, queries=queries, capacity=capacity)
    for index in (1, 4):
        pages, *page = inputs[index].shape
        inputs[index] = inputs[index].new_empty((pages * 2 + 1, *page))[1::2]
    slots, hits, mapping, counts = prepare_outputs(*inputs, mode)
    assert slots.shape == (batch * queries, 1, 2048) and mapping.shape == (*slots.shape, 2)
    assert hits.shape == (batch,) and counts.shape == (batch * queries, 1)
    assert all(t.dtype == torch.int32 for t in (slots, hits, mapping, counts))


@pytest.mark.parametrize(("mode", "carrier"), [(3, None), (5, torch.uint8)])
@pytest.mark.parametrize(
    ("index", "change", "error"),
    [
        (0, lambda t: t[..., :-1], "query must have shape"),
        (1, lambda t: t[..., :-1], "key must have shape"),
        (2, lambda t: t.to(torch.float16), "weights"),
        (3, lambda t: t.to(torch.float32), "E8M0 dtype"),
        (4, lambda t: t.flatten(-2), "MX scales must have shapes"),
        (3, lambda t: t.new_empty(t.numel() + 1)[1:].reshape(t.shape), "aligned to E8M0 pairs"),
        (4, lambda t: t.new_empty(t.numel() + 1)[1:].reshape(t.shape), "aligned to E8M0 pairs"),
        (
            4,
            lambda t: t.new_empty(t.shape[0] * 513).as_strided(t.shape, (513, 4, 4, 2, 1)),
            "aligned to E8M0 pairs",
        ),
    ],
)
def test_mx_invalid_layout(prepare_outputs, mode, carrier, index, change, error):
    inputs = mx_inputs(mode, carrier=carrier)
    inputs[index] = change(inputs[index])
    with pytest.raises(RuntimeError, match=error):
        prepare_outputs(*inputs, mode)


@pytest.mark.parametrize(("mode", "dtype", "error"), [(3, torch.uint8, "FP8"), (5, torch.float8_e4m3fn, "MXFP4")])
def test_mx_input_dtype(prepare_outputs, mode, dtype, error):
    inputs = mx_inputs(mode)
    inputs[0] = inputs[0].to(dtype)
    with pytest.raises(RuntimeError, match=error):
        prepare_outputs(*inputs, mode)


@pytest.mark.parametrize(
    ("mode", "dtype"),
    [(1, torch.float8_e4m3fn), (3, torch.float8_e4m3fn), (5, torch.uint8), (5, torch.float4_e2m1fn_x2)],
)
@pytest.mark.parametrize("page_step", [1, 2])
def test_standalone_qli_logical_stride(prepare_outputs, mode, dtype, page_step):
    width = 64 if mode == 5 else 128
    q = torch.empty((1, 32, width), dtype=dtype)
    k = torch.empty((7, 128, 1, width), dtype=dtype)[1::page_step]
    assert torch.ops.avsg_meta_ut.qli_inputs(q, k, mode) == [128, 128, page_step * 128 * 128, 128 * 128]


def test_standalone_qli_rejects_nonpacked_mxfp4(prepare_outputs):
    q = torch.empty((1, 32, 64), dtype=torch.uint8)
    k = torch.empty((7, 128, 1, 64), dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match="MXFP4"):
        torch.ops.avsg_meta_ut.qli_inputs(q, k, 5)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float4_e2m1fn_x2])
def test_packed_descriptor_preserves_nibbles(prepare_outputs, dtype):
    backing = torch.arange(7 * 128 * 64, dtype=torch.int32).byte().view(7, 128, 1, 64)
    view = backing.view(dtype)[1::2]
    sizes, strides, offset, storage_elements = torch.ops.avsg_meta_ut.packed_layout(view)
    assert sizes == [view.size(0), 128, 1, 128]
    assert strides == [2 * s for s in view.stride()[:-1]] + [1]
    assert offset == 2 * view.storage_offset()
    assert storage_elements == 2 * backing.untyped_storage().nbytes()
    for page in (0, view.size(0) - 1):
        for token in (0, 127):
            for d in (0, 1, 126, 127):
                nibble = offset + page * strides[0] + token * strides[1] + d
                assert 0 <= nibble < storage_elements
                byte = int(backing.view(-1)[nibble // 2])
                expected = int(view.view(torch.uint8)[page, token, 0, d // 2])
                assert ((byte >> (4 * (nibble % 2))) & 15) == ((expected >> (4 * (d % 2))) & 15)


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


@pytest.mark.parametrize("mode", [1, 3, 5])
@pytest.mark.parametrize("cmp_ratio", [1, 4])
def test_optional_decode_lengths(prepare_outputs, mode, cmp_ratio):
    kwargs = dict(batch=2, queries=5, capacity=8192, heads=64, pages=1)
    inputs = meta_inputs(**kwargs) if mode == 1 else mx_inputs(mode, **kwargs)
    used_q = torch.empty(2, dtype=torch.int32, device="meta")
    residual = used_q.clone() if cmp_ratio == 4 else None
    slots, hits, mapping, counts = prepare_outputs(
        *inputs, mode, seqused_q=used_q, cmp_ratio=cmp_ratio, cmp_residual_k=residual
    )
    assert slots.shape == (10, 1, 2048) and mapping.shape == (*slots.shape, 2)
    assert hits.shape == (2,) and counts.shape == (10, 1)


@pytest.mark.parametrize("name", ["seqused_q", "cmp_residual_k"])
@pytest.mark.parametrize("layout", ["dtype", "shape", "device", "stride"])
def test_reject_invalid_optional_lengths(prepare_outputs, name, layout):
    invalid = {
        "dtype": torch.empty(2, dtype=torch.float32, device="meta"),
        "shape": torch.empty(2, 1, dtype=torch.int32, device="meta"),
        "device": torch.empty(2, dtype=torch.int32),
        "stride": torch.empty(4, dtype=torch.int32, device="meta")[::2],
    }[layout]
    kwargs = {name: invalid, "cmp_ratio": 4 if name == "cmp_residual_k" else 1}
    with pytest.raises(RuntimeError, match="optional lengths"):
        prepare_outputs(*meta_inputs(batch=2), **kwargs)


@pytest.mark.parametrize(
    ("remainder", "valid_per_row", "committed"),
    [(0, (3, 3, 3, 4), 3), (1, (3, 3, 4, 4), 3), (3, (4, 4, 4, 4), 4)],
)
def test_cpu_short_compressed_rows_and_padding(remainder, valid_per_row, committed):
    capacity, page = 8, 4
    # The first request spans five physical rows, but only four are active.
    # The second request has zero keys, and the third request is entirely padding.
    bounds = [0, 5, 7, 9]
    ids = torch.full((bounds[-1], 1, 4), -1, dtype=torch.int32)
    for row, valid in enumerate(valid_per_row):
        ids[row, 0, :valid] = torch.arange(valid, dtype=torch.int32)
    before = torch.full((3, 2 * capacity), -1, dtype=torch.int32)
    before[1:, :4] = torch.tensor([0x08000000, 0, 0x08000001, 1])
    full = torch.tensor([[2], [0], [1]], dtype=torch.int32)
    hot = torch.tensor([[3, 1], [5, 2], [4, 0]], dtype=torch.int32)
    args = dict(used_q=[4, 2, 0], cmp_ratio=4, residual=[remainder, 0, 1])
    slots, hits, mapping, counts, after = cpu_avsg_match(ids, before, full, hot, bounds, [4, 0, 4], page, **args)
    torch.testing.assert_close(slots, ids)
    assert hits.tolist() == [sum(valid_per_row) - 4, 0, 0]
    expected_misses = [valid_per_row[0], *(b - a for a, b in zip(valid_per_row, valid_per_row[1:]))]
    assert counts.flatten().tolist() == [*expected_misses, 0, 0, 0, 0, 0]
    valid = mapping[..., 0] >= 0
    assert mapping[..., 0][valid].tolist() == [8, 9, 10, 11]
    assert mapping[..., 1][valid].tolist() == [12, 13, 14, 15]
    assert (mapping[~valid] == -1).all()
    active_tokens = after[0, ::2] & 0xFFFFFF
    assert active_tokens[active_tokens != 0xFFFFFF].tolist() == list(range(committed))
    torch.testing.assert_close(after[1:], before[1:])


@pytest.mark.parametrize("mode", [1, 3, 5])
def test_query_ub_limit_for_16k_cache(prepare_outputs, mode):
    kwargs = dict(batch=1, capacity=16384, pages=65)
    inputs = meta_inputs(queries=6, **kwargs) if mode == 1 else mx_inputs(mode, queries=6, **kwargs)
    assert prepare_outputs(*inputs, mode)[0].shape == (6, 1, 2048)
    inputs = meta_inputs(queries=8, **kwargs) if mode == 1 else mx_inputs(mode, queries=8, **kwargs)
    with pytest.raises(RuntimeError, match="UB budget"):
        prepare_outputs(*inputs, mode)
    # Physical Q8 remains legal if a supplied used length limits the working set.
    assert prepare_outputs(*inputs, mode, seqused_q=inputs[6])[0].shape == (8, 1, 2048)


@pytest.mark.parametrize("mode", [1, 3, 5])
@pytest.mark.parametrize(
    ("topk", "queries", "capacity"),
    [
        (64, 14, 2048),
        (192, 4, 2048),
        (320, 2, 2048),
        (1984, 1, 2048),
        (2048, 1, 2048),
        (2112, 1, 4096),
        (4096, 1, 4096),
    ],
)
def test_topk_decode_outputs(prepare_outputs, mode, topk, queries, capacity):
    kwargs = dict(batch=2, queries=queries, capacity=capacity, pages=65)
    inputs = meta_inputs(**kwargs) if mode == 1 else mx_inputs(mode, **kwargs)
    slots, hits, mapping, counts = prepare_outputs(*inputs, mode, topk=topk)
    assert slots.shape == (2 * queries, 1, topk) and mapping.shape == (*slots.shape, 2)
    assert hits.shape == (2,) and counts.shape == (2 * queries, 1)


@pytest.mark.parametrize("mode", [1, 3, 5])
@pytest.mark.parametrize(
    ("topk", "queries", "capacity"),
    [(0, 1, 2048), (63, 1, 2048), (65, 1, 2048), (8256, 1, 8192), (2112, 1, 2048), (8192, 1, 8192), (64, 15, 2048)],
)
def test_reject_topk_alignment_capacity_and_ub(prepare_outputs, mode, topk, queries, capacity):
    kwargs = dict(queries=queries, capacity=capacity, pages=65)
    inputs = meta_inputs(**kwargs) if mode == 1 else mx_inputs(mode, **kwargs)
    with pytest.raises(RuntimeError, match="supported|capacity|hot cache|topk|Top-K|UB budget"):
        prepare_outputs(*inputs, mode, topk=topk)


@pytest.mark.parametrize("topk", [64, 192, 320, 1984, 2048, 2112, 4096])
def test_cpu_variable_topk_and_invalid_tail(topk):
    # A sorted row containing every live key once must preserve order, physical row
    # translations, and an invalid suffix; its second invocation hits every prior insert.
    length, page = topk - 7, 128
    capacity = 1 << max(11, (topk - 1).bit_length())
    ids = torch.full((1, 1, topk), -1, dtype=torch.int32)
    keys = torch.arange(length - 1, -1, -1, dtype=torch.int32)
    ids[0, 0, :length] = keys
    full = torch.arange((length - 1) // page, -1, -1, dtype=torch.int32).unsqueeze(0)
    hot = torch.arange(capacity // page - 1, -1, -1, dtype=torch.int32).unsqueeze(0)
    state = torch.full((1, 2 * capacity), -1, dtype=torch.int32)
    for step in range(2):
        slots, hits, mapping, counts, state = cpu_avsg_match(ids, state, full, hot, [0, 1], [length], page)
        torch.testing.assert_close(slots, ids)
        assert counts.item() == (0 if step else length) and hits.item() == (length if step else 0)
        if step == 0:
            torch.testing.assert_close(mapping[0, 0, :length, 0], full[0, keys // page] * page + keys % page)
            torch.testing.assert_close(mapping[0, 0, :length, 1], hot[0, keys // page] * page + keys % page)
        assert (mapping[0, 0, counts.item() :] == -1).all()


@pytest.mark.parametrize(("topk", "lanes"), [(192, 4), (320, 2), (1984, 1)])
def test_cpu_padded_original_replay(topk, lanes):
    page, capacity, length = 128, 2048, 8192
    widths = (topk, 1 << (topk - 1).bit_length())
    full = torch.arange(length // page - 1, -1, -1, dtype=torch.int32).view(1, -1)
    hot = torch.arange(capacity // page - 1, -1, -1, dtype=torch.int32).view(1, -1)
    states = [torch.full((1, capacity * 2), -1, dtype=torch.int32) for _ in widths]
    rng = torch.Generator().manual_seed(17)
    selections = [
        torch.stack([torch.randperm(length - lanes, generator=rng)[:topk] for _ in range(lanes)]).int()
        for _ in range(2)
    ]
    for step in (0, 0, 1):
        evaluations = []
        for index, width in enumerate(widths):
            ids = torch.full((lanes, 1, width), -1, dtype=torch.int32)
            ids[:, 0, :topk] = selections[step]
            slots, hits, mapping, counts, states[index] = cpu_avsg_match(
                ids, states[index], full, hot, [0, lanes], [length], page
            )
            assert (slots[..., topk:] == -1).all() and (mapping[..., topk:, :] == -1).all()
            evaluations.append((slots[..., :topk], hits, mapping[..., :topk, :], counts, states[index]))
        for regular, padded in zip(*evaluations):
            torch.testing.assert_close(regular, padded)


def test_three_way_state_difference_reports_origin_and_coordinates():
    before = torch.full((2, 8), -1, dtype=torch.int32)
    cpu, original = before.clone(), before.clone()
    cpu[1, 6] = -(1 << 24) - 1
    with pytest.raises(AssertionError) as failure:
        assert_step_states(cpu.clone(), cpu, original, before, 2, 192)
    message = str(failure.value)
    assert "AVSG step 3 (2 prior steps verified)" in message and "request=1 slot=3 word=0" in message
    assert "fused=-16777217 (0xfeffffff)" in message and "original=-1 (0xffffffff)" in message
    assert "fused vs cpu=0, original vs cpu=1, fused vs original=1" in message
