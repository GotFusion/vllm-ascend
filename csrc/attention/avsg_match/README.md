# Standalone Optimized AVSG KVMatch (`VllmAscendAvsgMatch`)

This operator packages the standalone Ascend 950 optimized AVSG KVMatch implementation (`avsg_match_vector.h` `__simd_vf__` register probing/decay/eviction/plan-packing/tail-clear, row-0 hit-probe reuse, per-miss copy-mapping writes, resolved-slot reuse, partial scratch zeroing, and `C=16K` UB support) inside `vllm-ascend` for 1-to-1 benchmarking against the original `cann-recipes-infer@42eb92c` `torch.ops.custom.npu_avsg_match`.

## Torch API

```python
hits, mapping, counts = torch.ops._C_ascend.npu_avsg_match(
    selection_kv_block_table,
    selection_kv_block_status,
    selection_topk_indices,
    full_kv_block_table,
    full_kv_actual_seq,
    full_q_actual_seq,
    selection_topk_block_size=1,
    kv_block_size=128,
)
```

Because the ACLNN operator type is `VllmAscendAvsgMatch` (`aclnnVllmAscendAvsgMatch`) and the Torch namespace is `_C_ascend`, it can be loaded in the same process alongside `cann-recipes-infer`'s `torch.ops.custom.npu_avsg_match` without symbol collision.
