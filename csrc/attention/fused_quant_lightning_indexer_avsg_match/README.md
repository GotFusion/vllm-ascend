# Quantized Lightning Indexer V2 with AVSG KVMatch on Ascend 950

The operator selects up to `topk` tokens per active query with quantized Lightning Indexer V2 and resolves them to persistent hot KV slots in one mixed Cube/Vector kernel launch. The caller applies the returned copy plan before consuming the slots. The kernel computes its schedule from the query prefix sums and used key lengths on device.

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
| query, key (modes 1, 3) | FP8 E4M3FN `[T,H,128]`, `[pages,P,1,128]` | TND queries and paged index keys |
| query, key (mode 5) | `torch.float4_e2m1fn_x2` or packed `torch.uint8`, `[T,H,64]` and `[pages,P,1,64]` | Two E2M1 values per byte, the lower nibble is the even feature |
| weights | FP32 `[T,H]` | Per-query head weights |
| query_dequant_scale, key_dequant_scale (mode 1) | FP32 `[T,H]`, `[pages,P,1]` | Per-token, per-head scales |
| query_dequant_scale, key_dequant_scale (modes 3, 5) | `torch.float8_e8m0fnu` `[T,H,2,2]`, `[pages,P,1,2,2]` | One scale per 32 adjacent features. Both storage offsets and the K scale page stride must be even in E8M0 elements |
| cu_seqlens_q | int32 `[B+1]` | Nondecreasing physical row offsets, starting at 0 and ending at T |
| seqused_k | int32 `[B]` | Valid index KV rows per request, including zero. For fourfold compression this counts compressed rows |
| seqused_q (optional) | int32 `[B]` | Active query rows in each physical span, starting at its first row. Omit when every allocated row is active |
| cmp_residual_k | int32 `[B]` | Required at compression ratio 4. The original length is `4 * seqused_k + cmp_residual_k` with remainder 0–3. Omit at ratio 1 |
| block_table | int32 `[B,full_pages_per_request]` | Physical source page IDs in the key cache |
| hot_block_table | int32 `[B,C/P]` | Physical destination page IDs for each request's hot KV pool |
| status | int32 `[B,2*C]`, mutable | Two packed AVSG state words per persistent slot |

Choose `quant_mode=1` for FP8 (default), `5` for MXFP4 or `3` for MXFP8. The default `topk` is 2,048. Choose a multiple of 64 between 64 and 8,192 that fits the hot cache and the per-core UB budget. For example, with 32 heads, 128-token pages, 65,536 keys and one active query, 4,096 slots fit Top-K 4,096. At 8,192 slots, Top-K 8,192 would require 379,232 bytes for Match on a 950DT with 253,952 usable bytes. All three modes use `mask_mode=3`, `cmp_ratio=1` or `4`, `selection_topk_block_size=1` and `clear_mtp_tail=True`. At ratio 4, the index K, full source KV and hot KV must use the same compressed-row numbering. Each miss copies one such row.

Use 16, 24, 32 or 64 query heads (H) and a power-of-two page size P from 16 to 1,024 tokens. Source and hot page tables use the same P. The per-core UB check includes both tables, so a smaller page can limit the usable history at a given hot capacity. Each request has 2,048, 4,096, 8,192 or 16,384 hot slots (C). Its active query count must satisfy `used_q * topk <= C` and fit the per-core UB budget. T must be positive. For example, four active queries fit an 8K cache at Top-K 2,048; two disjoint queries require at least 4K slots. The 64-head path exchanges indices through global memory to leave Vector scratch available for scoring.

The valid prefix must fit its block table and the 24-bit logical token field. The page IDs for referenced source and destination rows must be valid for the corresponding storage, with physical row addresses representable as int32.

| Output | Shape, all int32 | Meaning |
|---|---|---|
| slots | `[T,1,topk]` | Request-local logical hot slot per selected token |
| hits | `[B]` | Total number of AVSG lookup hits across a request's Q rows |
| mapping | `[T,1,topk,2]` | First `counts[t,0]` pairs are physical full-cache source and hot-cache destination row addresses |
| counts | `[T,1]` | Number of KV rows to copy for each query |

For example, use `hot_block_table[b,slot//P]*P + slot%P` to translate a returned slot to the hot physical row. Padding rows have slots and mapping filled with -1 and counts of zero. Empty requests produce zero hits and preserve their complete state. In a short prefix only visible keys can produce a slot. On invalid device sequence lengths, `hits` and `counts` are all `-1`, the operator preserves the request state, and the slots and mapping are undefined. Shape and dtype errors are reported before launch.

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

The CPU deinterleaving contract test replays Q=1 with different index and main KV page tables. It reads the selected token from the candidate status, routes the main KV row to one of four simulated peers and checks both banks before publishing hot slots. The [fixture](../../../tests/ut/ops/avsg_deinterleave_v1.json) uses synthetic addresses. This test adds no runtime configuration or transport to the operator.

The [private Q1 bridge](../../../vllm_ascend/attention/avsg_deinterleave.py) is separate from the G build and schema. A missing `deinterleave` field leaves the bridge disabled with no allocation. A supplied field must pass the [v1 layout checks](../../../vllm_ascend/attention/avsg_deinterleave_layout.py). A zero batch skips the entire chain. The caller owns registration and must clear the previous publication state.

- Use `from_indexer` for raw G output. It uses the miss destination and the first candidate status word to find the main KV row. Pass the reordered owner's hot table and a main table covering the valid history.
- Use `from_main` for a validated service `main_kv_mapping` result. It takes no candidate or main page table.
- Both write the same preallocated `src_kidx:int64[D]`, `dst:int32[D]`, `error:int32[1]` and `first_i:int64[1]`. Position `i=t*2048+j` stays fixed. Unused positions and all positions on failure are -1. Check the error before consuming either bank. A successful bridge step alone cannot authorize publication. Reuse a bucket only after both consumers finish.

For consecutive steps, bind an immutable pool snapshot at registration. Pass `step=BridgeStep(current, ready, hot_regions)` to either entry point. Each tag carries the registration snapshot, layer, sequence and ordered request IDs with their generations. The scheduler supplies independent int32 hot region IDs of shape `[B]`. The bridge compares these to the hot table even for hits. Standalone CPU tests may omit the step until the first checked call. A live invocation always requires it.

The bridge marks the outputs stale before dispatch. A skipped launch or stale binding leaves error 5 and both row arrays filled with -1. An all-hit batch has the same empty arrays with error 0. A failed candidate must be discarded. Retry from committed status with a new sequence. After a host validation exception abort the chain without consuming the buffers. Drain or isolate outstanding work on asynchronous failure.

The [standalone AIV source](deinterleave/avsg_kidx_bridge.asc) uses one core for the batch. The CPU test compiles this source with scalar stubs and injects a test launcher. Its private argument list now includes the region tensor after the key lengths. The G operator is unchanged. Meta validates the tensor contract without launching. The device build, stream-aware binding and cache visibility checks are pending.

Run the replay from the repository root. The standalone host tests need the HIXL source headers from `hixl_0327_d2d_fabric` at `93dec1d`. Set the local shell variable `hixl` to that checkout. These tests run without a device.

[PrepareLaunch](avsg_hixl_kidx.h) builds the two v2 metadata records for a single bank and a nonempty batch. It accepts an explicit stream and four disjoint 32-byte-aligned device spans (auxiliary storage, indices, zero lengths and local addresses). It checks sizes without reading device memory. Target addresses already include the layer offset. The default uses the lookup table. Opting into uniform addressing still requires a checked nonnegative step that reproduces every base in order. LVA input is rejected. The helper is isolated from Torch and the existing G path. Upload, launch and device completion are separate integration steps.

```sh
python3 -m pytest --noconftest -q tests/ut/ops/test_avsg_deinterleave_contract.py tests/ut/ops/test_avsg_kidx_bridge.py tests/ut/ops/test_avsg_bridge_recovery.py
op=csrc/attention/fused_quant_lightning_indexer_avsg_match
clang++ -std=c++17 -O1 -Wno-attributes -fsanitize=address,undefined -fno-sanitize-recover=all \
    -I"$op/tests/bridge_stub" "$op/tests/test_avsg_bridge_rejection.cpp" -o /tmp/test_avsg_bridge_rejection
/tmp/test_avsg_bridge_rejection
c++ -std=c++17 -I"$hixl/include" -I"$hixl/src" "$op/tests/test_hixl_addrtrans_abi.cpp" -o /tmp/test_hixl_abi
/tmp/test_hixl_abi
c++ -std=c++17 -I"$hixl/include" -I"$hixl/src" "$op/tests/test_hixl_kidx.cpp" -o /tmp/test_hixl_kidx
/tmp/test_hixl_kidx
```

### Isolated Host launch ABI

The [C11 header](deinterleave/host/avsg_hixl_bridge.h) exposes an opaque handle, pointers and fixed-width integers. Only the [Host implementation](deinterleave/host/avsg_hixl_bridge.cpp) needs the HIXL checkout. Its standalone archive is outside the G build. The disabled path must skip loading entirely.

Build from the repository root using the same `op` and `hixl` shell variables as above. Use an absolute path for the checkout. This builds a Host archive without CANN or a device.

```sh
make -C "$op/deinterleave/host" HIXL_SOURCE_DIR="$hixl"
```

Link `build/libavsg_hixl_bridge.a` with the C++ runtime and the platform dynamic loader. For an enabled session, pass a null-initialized handle slot and an absolute library path to `AvsgHixlOpen`. The bridge resolves the launch symbol once and checks that the requested file owns it. The caller must independently verify the actual SDK and device binary versions.

After uploading the metadata, pass the same plan's stream, IO device address, Tiling device address and block count to `AvsgHixlSubmit`, in that order. Success means the Host function returned. Check stream completion and both banks before publishing. Drain all work before `AvsgHixlClose`. The [C client](tests/hixl_host/test_addrtrans_client.c) and [prepared-plan test](tests/hixl_host/test_prepared_launch.cpp) use a recording stub with synthetic addresses. Device loading, stream integration and completion checks remain pending.

### Resident translation buffers

Build the optional [metadata helper](deinterleave/host/avsg_kidx_metadata.h) separately from the G operator. Give [ResidentPool](../../../vllm_ascend/attention/avsg_deinterleave_buffers.py) the absolute path to `build/libavsg_kidx_metadata.so`. This library builds Host images without loading the HIXL runtime.

```sh
make -C "$op/deinterleave/host" HIXL_SOURCE_DIR="$hixl" metadata
python3 -m pytest --noconftest -q tests/ut/ops/test_avsg_deinterleave_buffers.py
```

Use one scheduler owner per device, context and registration snapshot. Reserve each layer, shape, quantization mode, stream and lane before capture. Each slot shares the bridge's kidx and one zero length array between KV and RoPE. Each bank keeps its own aux image, four table views and local array. Treat the metadata, lengths and storage bindings as immutable. Never retain borrowed views past release.

1. Call `acquire` with the current context and ready step, then `run_bridge` once. This clears the per-step state, local addresses and packet counts. The bridge overwrites the full padded kidx and dst.
2. Pass each bank's `launch` tuple to the stream-aware caller. Deliver `complete(ticket, bank)` only after that bank's final consumer finishes. Call `release` after both acknowledgements and after reading the batch result.
3. On partial submission, timeout or later failure call `quarantine`. Bridge exceptions already quarantine the slot. Call `drained` only after observing the failure and independently confirming that all accesses have ended. Keep the pool alive until `close()` returns true.

The CPU tests inject these notifications. Device events, visibility, READ and status publication require separate integration. Reclamation alone never authorizes publication.

The indexer sources are pinned in the [source notice](op_kernel/qli_v2/NOTICE). The AVSG implementation is based on [the recipes Match kernel](https://gitcode.com/wangzhenwu/cann-recipes-infer_sjy/blob/d107a3e106866344c05c6ba58948ab1f196c6169/ops/ascendc/src/avsg_match/op_kernel/avsg_match_split_bs_reuse_vec.h). The imported device sources carry the [CANN Open Software License 2.0](LICENSE).
