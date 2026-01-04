# Triton Upgrade Plan for FP8 Tensor Core Support

## Root Cause Analysis
- **Current**: Triton 3.2.0
- **Issue**: `tl.dot_scaled` with FP8 E4M3 crashes on SM90 (H100) with `PassManager::run failed`
- **Cause**: Known Triton compiler bug in layout conversion for SM90 FP8 operations

## Solution: Upgrade to Triton 3.6.0-dev

### Installation Steps
```bash
# Uninstall current Triton
pip uninstall -y triton

# Install Triton nightly (3.6.0-dev)
pip install git+https://github.com/triton-lang/triton.git@main --no-build-isolation

# Verify installation
python3 -c "import triton; print(f'Triton: {triton.__version__}')"
```

### Expected Outcome
- ✅ `tl.dot_scaled` with FP8 E4M3 compiles successfully on SM90
- ✅ FP8 tensor cores active for QK and PV matmuls
- ✅ Head-group refactor works with `BLOCK_M=16` or `BLOCK_M=32`
- ✅ Maximum throughput and quality

### Validation
1. Run `modal/nvfp4_kernel_validator.py` with `TEST_TC=True`
2. Verify max diff < 0.1 vs BF16 reference
3. Run `modal/nvfp4_only_benchmark.py` (v36)
4. Confirm CUDA Graph capture and throughput > 1500 tok/s

### Rollback Plan
If Triton 3.6.0-dev introduces regressions:
```bash
pip uninstall -y triton
pip install triton==3.2.0
```

## Why This is the Correct Approach
1. **Fixes root cause**: Compiler bug, not our kernel logic
2. **Enables FP8 TC**: No quality compromise
3. **Aligns with Triton development**: SM90 support is actively maintained
4. **Fast implementation**: ~10 minutes
5. **No architectural changes needed**: Head-group refactor already correct
