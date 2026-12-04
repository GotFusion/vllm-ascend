# Quantized Lightning Indexer V2 with AVSG KVMatch on Ascend 950

The operator selects 2,048 tokens per query with quantized Lightning Indexer V2 and resolves them to persistent hot KV slots in one mixed Cube/Vector kernel launch. The caller applies the returned copy plan before consuming the slots. The kernel computes its schedule from the query prefix sums and used key lengths on device.

For long decode workloads, Cube groups score contiguous key stripes of a request or produce shard-local top-k candidates for a final merge. The scheduler assigns one Vector core to update all query rows of each request. When that core also owns the final Q=1 row it can pass the selected IDs in its unified buffer (UB). The default Q=4 schedule publishes all four rows to device memory before Match starts. The hot-cache capacity counts resident KV slots per request.

The matcher probes up to four hash buckets in vector registers and uses the resolved slot for both output and lifetime refresh. For a multi-query request, it protects hits in the later rows before processing row zero, so eviction cannot invalidate their resident selections. It scans packed records in slot order, preferring empty slots when enough are available, then uses expired slots and ages the table as needed. It writes each physical source and destination directly into the copy plan.

## Torch API

```python
slots, hits, mapping, counts = torch.ops._C_ascend.npu_fused_quant_lightning_indexer_avsg_match(
    query, key, weights, query_dequant_scale, key_dequant_scale,
    cu_seqlens_q, seqused_k,
    block_table, hot_block_table, status, quant_mode=1,
)
```

Use tensors on the same device. The key and key scale can be views with spacing between pages and contiguous inner dimensions. Use distinct hot pages and state for simultaneously active requests. Initialize each new request's status to `-1` and preserve it across decode steps. When recycling or reordering requests, reset or reorder their state and page tables together. Keep the page-to-physical-row mapping and KV contents consistent with the saved state.

| Input | Dtype and shape | Meaning |
|---|---|---|
| query, key (modes 1, 3) | FP8 E4M3FN `[T,H,128]`, `[pages,128,1,128]` | TND queries and paged index keys |
| query, key (mode 5) | `torch.float4_e2m1fn_x2` or packed `torch.uint8`, `[T,H,64]` and `[pages,128,1,64]` | Two E2M1 values per byte, the lower nibble is the even feature |
| weights | FP32 `[T,H]` | Per-query head weights |
| query_dequant_scale, key_dequant_scale (mode 1) | FP32 `[T,H]`, `[pages,128,1]` | Per-token, per-head scales |
| query_dequant_scale, key_dequant_scale (modes 3, 5) | `torch.float8_e8m0fnu` `[T,H,2,2]`, `[pages,128,1,2,2]` | One scale per 32 adjacent features. Both storage offsets and the K scale page stride must be even in E8M0 elements |
| cu_seqlens_q | int32 `[B+1]` | Query boundaries `[0,Q,2Q,…,T]` with `T=B*Q` |
| seqused_k | int32 `[B]` | Valid key length per request, at least `2048+Q-1` under the causal mask |
| block_table | int32 `[B,full_pages_per_request]` | Physical source page IDs in the key cache |
| hot_block_table | int32 `[B,C/128]` | Physical destination page IDs for each request's hot KV pool |
| status | int32 `[B,2*C]`, mutable | Two packed AVSG state words per persistent slot |

Choose `quant_mode=1` for FP8 (default), `5` for MXFP4 or `3` for MXFP8. All three use `topk=2048`, `mask_mode=3`, `cmp_ratio=1`, `selection_topk_block_size=1` and `clear_mtp_tail=True`. Leave the optional `seqused_q` and `cmp_residual_k` inputs unset.

Use 32 or 64 query heads (H) and 128 tokens per page. The supported pairs of query rows per request (Q) and hot slots per request (C) are listed below. The 64-head path exchanges indices through global memory to leave the Vector scratch space available for scoring.

| Q | Supported C |
|---:|---|
| 1 | 2,048, 4,096, 8,192 |
| 2 | 4,096 |
| 4 | 8,192, 16,384 |

The valid prefix must fit its block table and the 24-bit logical token field. The page IDs for referenced source and destination rows must be valid for the corresponding storage, with physical row addresses representable as int32.

| Output | Shape, all int32 | Meaning |
|---|---|---|
| slots | `[T,1,2048]` | Request-local logical hot slot per selected token |
| hits | `[B]` | Total number of AVSG lookup hits across a request's Q rows |
| mapping | `[T,1,2048,2]` | First `counts[t,0]` pairs are physical full-cache source and hot-cache destination row addresses |
| counts | `[T,1]` | Number of KV rows to copy for each query |

For example, use `hot_block_table[b,slot//128]*128 + slot%128` to translate a returned slot to the hot physical row. On invalid device sequence lengths, `hits` and `counts` are all `-1`, the operator preserves the request state, and the slots and mapping are undefined. Shape and dtype errors are reported before launch.

## Validation

The Ascend 950 package includes the operator through the normal vLLM Ascend custom-op build. The nightly test requires the upstream `cann_ops_transformer` V2 indexer and the recipes `custom::npu_avsg_match` reference. It compares slots, hits, valid copy pairs, counts and both persistent state words, then replays the physical transfers on CPU with non-identity page tables. Each mode exercises the six 4K/8K benchmark shapes and compares interleaved pages at a nonzero offset using the same views for both calls. FP8 tests also cover ragged lengths, short prefixes, more requests than Cube groups, and invalid lengths. A targeted test seeds the hash and lifetime fields to check empty-slot priority and repeated aging against the expected complete state. Run it against a built extension on an idle device.

```sh
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_fused_quant_lightning_indexer_avsg_match.py
```

The V2 scheduler has a standalone host test. From the repository root, run the following to check producer tile coverage, reduction ownership and workspace bounds:

```sh
op=csrc/attention/fused_quant_lightning_indexer_avsg_match
g++ -std=c++17 -O2 "$op/tests/test_avsg_v2_scheduler.cpp" -o /tmp/test_avsg_v2_scheduler
/tmp/test_avsg_v2_scheduler
```

The indexer sources are pinned in the [source notice](op_kernel/qli_v2/NOTICE). The AVSG implementation is based on [the recipes Match kernel](https://gitcode.com/wangzhenwu/cann-recipes-infer_sjy/blob/d107a3e106866344c05c6ba58948ab1f196c6169/ops/ascendc/src/avsg_match/op_kernel/avsg_match_split_bs_reuse_vec.h). The imported device sources carry the [CANN Open Software License 2.0](LICENSE).
