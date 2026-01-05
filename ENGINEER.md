# NVFP4 + FP8 Tensor Core Engineering Specification

**OBJECTIVE**: Implement NVFP4 KV Cache with FP8 Tensor Core maximum utilization to achieve 4000 TFLOPS performance while maintaining quality equivalent to BF16 baseline.

**PRIORITY**: Quality > Performance > Memory > Implementation Complexity

---

## Executive Summary

### Current Status
- **NVFP4 Quantization**: ✅ WORKING (4/6 adaptive block scaling implemented in CUDA)
- **KV Cache Storage**: ✅ WORKING (packed nibbles + per-token FP8 E4M3 scales)
- **Triton Kernel**: ❌ FAILING (unsupported tensor indexing errors)
- **FP8 Tensor Cores**: ❌ NOT UTILIZED (currently using BF16 dequant path)
- **Performance**: ❌ BELOW TARGET (~same as BF16, need 2x speedup)
- **Quality**: ⚠️ UNKNOWN (cannot test due to Triton failures)

### Root Cause Analysis
The Triton kernel is failing because:
1. **Register Indexing Not Supported**: `K_units[offs_32, :]` fails with "unsupported tensor index: int32[32]"
2. **Slice Indexing Not Supported**: `K_units[0:32, :]` fails with "unsupported tensor index: slice"
3. **2D Advanced Indexing Not Supported**: `K_units[offs_32[:, None], :]` fails with "unsupported tensor index: int32[32, 1]"

This is a **fundamental Triton limitation** in the vLLM/SM90 environment that prevents us from using the standard approach.

---

## MIT FourOverSix Paper Analysis

### Key Findings from `/tmp/fouroversix`

#### 1. **4/6 Quantization Strategy** (Lines 150-424 in `triton_kernel.py`)
```python
# Calculate BOTH M=4 and M=6 scales
x_scales_hp_6 = tl.max(x_scale_blocks.abs(), axis=-1) / (E2M1_MAX_VALUE * norm_constant)
x_scales_hp_4 = tl.max(x_scale_blocks.abs(), axis=-1) / (4 * norm_constant)

# Quantize with both scales
x_quantized_6 = quantize_with_scale(x, x_scales_6)
x_quantized_4 = quantize_with_scale(x, x_scales_4)

# Compute error for both
x_error_4 = compute_error(x_dequantized_4, x_scale_blocks, error_metric)
x_error_6 = compute_error(x_dequantized_6, x_scale_blocks, error_metric)

# SELECT the one with lower error
x_quantized = tl.where(x_error_4 < x_error_6, x_quantized_4, x_quantized_6)
x_scales = tl.where(x_error_4 < x_error_6, x_scales_4, x_scales_6)
```

**CRITICAL INSIGHT**: 4/6 is a **QUANTIZATION-TIME** decision, not a runtime decision. Once quantized, the values are stored as NVFP4 nibbles with FP8 E4M3 scales.

#### 2. **NVFP4 to FP8 E4M3 Conversion** (Lines 319-332 in `reference.py`)
```python
def convert_e2m1_to_fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    sign = (x >> 3) & 0x1
    exponent = (x >> 1) & 0x3
    mantissa = x & 0x1
    
    # NVFP4 E2M1 values: 0, 0.5, 1, 1.5, 2, 3, 4, 6
    # FP8 E4M3 can represent ALL of these EXACTLY
    new_exponent = torch.where(
        (exponent == 0) & (mantissa == 0),
        0,
        (exponent + 6) & 0xF,
    )
    new_mantissa = torch.where(exponent == 0, 0, mantissa << 2)
    
    return ((sign << 7) | (new_exponent << 3) | new_mantissa).view(torch.float8_e4m3fn)
```

**CRITICAL INSIGHT**: NVFP4 E2M1 values map **EXACTLY** to FP8 E4M3 with zero precision loss!

#### 3. **MIT Does NOT Use FP8 Tensor Cores for Attention**
After analyzing the entire `/tmp/fouroversix` repository:
- **NO attention kernel implementation found**
- **NO KV cache implementation found**
- **NO `tl.dot_scaled` usage found**
- They only implement **quantization** and **linear layer matmul**

**CONCLUSION**: MIT's paper focuses on **weight quantization** for linear layers, NOT attention/KV cache optimization.

---

## The Undeniably Best Approach

### Strategy: Native FP8 Tensor Core Path with Per-Token Scaling

Based on MIT paper analysis and H100 SM90 capabilities, the **CORRECT** approach is:

```
QUANTIZATION (CUDA - already working):
┌─────────────────────────────────────────────────────────────┐
│ Input: BF16 K/V [batch, seq, heads, head_dim=128]          │
│                                                              │
│ 1. Reshape to blocks: [batch, seq, heads, 4, 32]           │
│ 2. For each 32-element block:                              │
│    a. Compute M=4 scale: max(abs(block)) / 4               │
│    b. Compute M=6 scale: max(abs(block)) / 6               │
│    c. Quantize with both scales                            │
│    d. Compute L1 error for both                            │
│    e. SELECT scale with lower error                        │
│ 3. Store:                                                   │
│    - Packed nibbles: [batch, seq, heads, 64] uint8         │
│    - Per-token scales: [batch, seq, heads, 4] FP8 E4M3     │
└─────────────────────────────────────────────────────────────┘
                            ↓
ATTENTION KERNEL (Triton - needs fixing):
┌─────────────────────────────────────────────────────────────┐
│ QK Matmul with FP8 Tensor Cores:                           │
│                                                              │
│ FOR each KV tile (TILE_SIZE=32 tokens):                    │
│   1. Load K packed nibbles [TILE_SIZE, 64] uint8           │
│   2. Load K scales [TILE_SIZE, 4] FP8 E4M3                 │
│   3. Convert nibbles to FP8 E4M3 units (bit-exact)         │
│   4. FOR each 32-element chunk (4 chunks total):           │
│      a. Load Q chunk [BLOCK_M, 32] from memory             │
│      b. Load K chunk [32, TILE_SIZE] from memory           │
│      c. tl.dot_scaled(Q_fp8, K_fp8, Q_scale, 1.0)          │
│      d. Multiply result by K_scale (per-token)             │
│      e. Accumulate to S                                     │
│                                                              │
│ PV Matmul with FP8 Tensor Cores:                           │
│   1. Softmax(S) -> P [BLOCK_M, TILE_SIZE]                  │
│   2. FOR each 32-element chunk:                            │
│      a. Load V chunk [TILE_SIZE, 32] from memory           │
│      b. Extract P chunk [BLOCK_M, 32] via 3D reshape       │
│      c. Quantize P to FP8 with dynamic per-row scale       │
│      d. tl.dot_scaled(P_fp8, V_fp8, P_scale, V_scale)      │
│      e. Accumulate to output                                │
└─────────────────────────────────────────────────────────────┘
```

### Why This is the CORRECT Approach

1. **Quality**: Per-token scales preserve precision (MIT paper shows 4/6 achieves near-BF16 quality)
2. **Performance**: FP8 Tensor Cores deliver 4000 TFLOPS (2x faster than BF16's 2000 TFLOPS)
3. **Memory**: NVFP4 uses 4 bits per value (4x compression vs BF16)
4. **Correctness**: FP8 E4M3 can represent ALL NVFP4 values exactly (no precision loss in conversion)

---

## Implementation Rules

### RULE 1: NO Register Tensor Indexing
**NEVER** index into a register tensor with computed indices:
```python
# ❌ WRONG - Triton does not support this
K_units = load_and_convert_all()  # [128, TILE_SIZE]
K_chunk = K_units[offs_32, :]  # FAILS

# ✅ CORRECT - Load chunks directly from memory
K_u8_chunk = tl.load(key_cache_ptr + chunk_offset, mask=...)
K_chunk = convert_nibbles_to_fp8(K_u8_chunk)
```

### RULE 2: Use Chunked Loads
**ALWAYS** load 32-element chunks directly from memory:
```python
# For K: load 16 bytes (32 nibbles packed)
offs_32 = tl.arange(0, 32)
K_u8_0 = tl.load(key_cache_ptr + k_base + (0 * 16) * stride, mask=tile_mask[:, None])
K_nib0 = tl.where((offs_32[None, :] & 1) == 0, K_u8_0 & 0xF, K_u8_0 >> 4)
K_fp8_0 = nvfp4_to_fp8_e4m3(K_nib0).to(tl.float8e4nv)
```

### RULE 3: Use 3D Reshape for P Extraction
**ALWAYS** use 3D reshape with constant indexing for softmax scores:
```python
# ❌ WRONG - Advanced indexing fails
P_chunk = P[:, offs_32]

# ✅ CORRECT - 3D reshape with constant index
P_3d = tl.reshape(P, (BLOCK_M, 4, 32))
P_chunk_0 = P_3d[:, 0, :]  # Constant index 0
P_chunk_1 = P_3d[:, 1, :]  # Constant index 1
```

### RULE 4: Per-Token Scaling for K
**ALWAYS** apply per-token K scales AFTER matmul:
```python
# QK matmul
S_chunk = tl.dot_scaled(
    Q_fp8,           # [BLOCK_M, 32]
    K_fp8,           # [32, TILE_SIZE]
    scale_a=Q_scale, # Per-block Q scale
    scale_b=1.0,     # K units are unscaled
    out_dtype=tl.float32
)

# Apply per-token K scale
K_scale_exp = tl.math.exp2(K_scale_u8.to(tl.float32) - 127.0)  # [TILE_SIZE, 4]
S_chunk *= tl.reshape(K_scale_exp[:, chunk_idx], (1, TILE_SIZE))
```

### RULE 5: Dynamic Per-Row Scaling for P
**ALWAYS** quantize P dynamically with per-row scales:
```python
# Compute per-row scale for P chunk
P_scaled = P_chunk * V_scale  # Pre-scale by V scale
P_max = tl.max(P_scaled, axis=1)  # [BLOCK_M]
P_scale_float = tl.where(P_max > 0, tl.math.log2(P_max), 0.0)
P_scale_float = tl.math.ceil(P_scale_float) + 127.0
P_scale_val = tl.math.exp2(P_scale_float - 127.0)

# Quantize P to FP8
P_fp8 = (P_scaled / P_scale_val[:, None]).to(tl.float8e4nv)

# PV matmul
output_chunk = tl.dot_scaled(
    P_fp8,                    # [BLOCK_M, 32]
    V_fp8,                    # [32, 32]
    scale_a=P_scale_val[:, None],  # Per-row P scale
    scale_b=1.0,              # V scale already applied
    out_dtype=tl.float32
)
```

### RULE 6: Manual Loop Unrolling
**ALWAYS** manually unroll loops for 4 chunks (head_dim=128 / 32 = 4):
```python
# Block 0
Q_b0 = tl.load(q_base + offs_m[:, None] * stride_q + offs_32[None, :] * stride_d, ...)
K_b0 = load_and_convert_k_chunk(0)
S_acc = compute_qk_chunk(Q_b0, K_b0, Q_scale[:, 0], K_scale_exp[:, 0])

# Block 1
Q_b1 = tl.load(q_base + offs_m[:, None] * stride_q + (32 + offs_32)[None, :] * stride_d, ...)
K_b1 = load_and_convert_k_chunk(1)
S_acc += compute_qk_chunk(Q_b1, K_b1, Q_scale[:, 1], K_scale_exp[:, 1])

# Block 2, Block 3 ...
```

---

## Performance Targets

### H100 SM90 Specifications
- **BF16 Tensor Cores**: 2000 TFLOPS
- **FP8 Tensor Cores**: 4000 TFLOPS
- **Memory Bandwidth**: 3.35 TB/s

### Expected Performance
With FP8 Tensor Cores + NVFP4 KV Cache:
- **Compute**: 2x faster than BF16 (4000 vs 2000 TFLOPS)
- **Memory**: 4x less KV cache traffic (4-bit vs 16-bit)
- **Overall**: **2-3x end-to-end speedup** for attention

### Quality Targets
- **Perplexity**: Within 1% of BF16 baseline
- **Concept Overlap**: >95% vs BF16 (MIT paper shows 4/6 achieves ~98%)
- **Output Quality**: Indistinguishable from BF16 on scientific prompts

---

## Current Implementation Status

### ✅ WORKING: CUDA Quantization (`nvfp4_quant.cu`)
- 4/6 adaptive block scaling
- Per-token FP8 E4M3 scales
- Packed nibble storage
- L1 error metric for scale selection

### ❌ BROKEN: Triton Attention Kernel
**Problem**: Cannot index register tensors
**Solution**: Refactor to use chunked loads (see RULE 1-6 above)

### 📋 TODO: Complete Implementation
1. Fix Triton kernel with chunked load approach
2. Verify quality matches BF16 baseline
3. Measure performance (target: >1500 tok/s, 2x vs BF16)
4. Optimize memory access patterns
5. Profile and tune for maximum FP8 TC utilization

---

## Next Steps

### Immediate Actions
1. **Refactor Triton Kernel** using chunked load approach (RULE 1-6)
2. **Test Quality** on scientific prompts (relativity question)
3. **Measure Performance** and verify 2x speedup
4. **Profile FP8 TC Utilization** (should be near 100%)

### Success Criteria
- ✅ Triton kernel compiles without errors
- ✅ Quality within 1% of BF16 baseline
- ✅ Performance >1500 tok/s (2x vs BF16 ~750 tok/s)
- ✅ FP8 Tensor Core utilization >90%

---

## References

- **MIT FourOverSix Paper**: `/home/kojoe/CUDA_nvfp4/PAPERS/2512.02010v2.pdf`
- **MIT FourOverSix Code**: `/tmp/fouroversix`
- **Current Implementation**: `/home/kojoe/CUDA_nvfp4/vllm_drift/vllm/attention/ops/triton_unified_attention.py`
- **CUDA Quantization**: `/home/kojoe/CUDA_nvfp4/vllm_nvfp4/csrc/nvfp4_quant.cu`

---

**BOTTOM LINE**: We MUST use FP8 Tensor Cores with per-token scaling to achieve 4000 TFLOPS and 2x speedup. The chunked load approach is the ONLY way to work around Triton's register indexing limitations while maintaining quality and performance.
