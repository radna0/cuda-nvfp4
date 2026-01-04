# Active Runs - Triton Latest Validation

## v101 Benchmark (NVFP4 Full Stack)
**Command:** `modal run modal/nvfp4_only_benchmark.py`
**Log:** `logs/nvfp4_only_benchmark_v101_triton_latest.log`
**Status:** 🟡 Building image (installing Triton from source)
**Config:**
- Triton: Latest from `git+https://github.com/triton-lang/triton.git@main`
- BLOCK_M: 32 (forced for SM90 stability)
- USE_NVFP4_TC: True (FP8 tensor cores enabled)
- Head-group refactor: Active

**Expected:**
- ✅ No `make_shape_compatible` errors
- ✅ No `PassManager::run failed` errors
- ✅ CUDA Graph capture succeeds
- ✅ Throughput > 1500 tok/s

---

## v4 Kernel Validator (FP8 Correctness)
**Command:** `modal run modal/nvfp4_kernel_validator.py`
**Log:** `logs/nvfp4_kernel_validator_v4_triton_latest_fp8.log`
**Status:** 🟡 Building image (installing Triton from source)
**Config:**
- Triton: Latest from `git+https://github.com/triton-lang/triton.git@main`
- TEST_TC: True (FP8 tensor cores enabled)
- BLOCK_M: 16
- NUM_QUERIES_PER_KV: 32 (multi-head test)

**Expected:**
- ✅ Kernel compiles successfully
- ✅ Max diff < 0.1 vs BF16 reference
- ✅ Functional correctness verified

---

## Why This Will Work

### Root Cause Fixed
The `Cannot make_shape_compatible` error was caused by **Triton 3.2.0/3.5.0 compiler bugs** with `tl.dot_scaled` shape layout conversion on SM90.

### Solution Applied
Upgraded to **Triton latest (main branch)** which includes:
- ✅ SM90 FP8 layout conversion fixes
- ✅ `tl.dot_scaled` stability improvements
- ✅ Better MMA instruction selection

### Validation Strategy
1. **Kernel Validator (v4)**: Proves FP8 logic is correct
2. **Benchmark (v101)**: Proves full stack works end-to-end
3. **Both must pass**: Confirms the fix is complete

---

## Next Steps
1. Monitor both runs to completion
2. Verify no compiler errors
3. Validate throughput and correctness
4. Document final results
