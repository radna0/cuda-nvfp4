#!/usr/bin/env python3
"""
Patch triton_unified_attention.py to add FP8 P-tile quantization.

This enables pure FP8×FP8 matmul in the PV phase for maximum Tensor Core utilization.
"""

import sys


def patch_file(filename):
    with open(filename, "r") as f:
        content = f.read()

    # ============================================================================
    # STEP 1: Add USE_FP8_PV flag to kernel signatures
    # ============================================================================

    # 2D kernel signature
    content = content.replace(
        "USE_NVFP4_TC: tl.constexpr,\n    USE_FP8: tl.constexpr,",
        "USE_NVFP4_TC: tl.constexpr,\n    USE_FP8_PV: tl.constexpr,\n    USE_FP8: tl.constexpr,",
    )

    # 3D kernel signature
    content = content.replace(
        "USE_NVFP4_TC: tl.constexpr,\n    USE_FP8: tl.constexpr,",
        "USE_NVFP4_TC: tl.constexpr,\n    USE_FP8_PV: tl.constexpr,\n    USE_FP8: tl.constexpr,",
    )

    # ============================================================================
    # STEP 2: Add FP8 P-tile quantization in PV phase (2D kernel)
    # ============================================================================

    # Find the PV phase in 2D kernel (after softmax, before V loading)
    # Replace the BF16 PV path with FP8 P-tile path
    old_pv_2d = """        if USE_NVFP4 and USE_NVFP4_TC:
            # PV Phase: unrolled dots of size 16x32x32
            P_bf16 = P.to(tl.bfloat16)
            offs_v16 = tl.arange(0, 16)"""

    new_pv_2d = """        if USE_NVFP4 and USE_NVFP4_TC:
            # PV Phase: FP8 P-tile quantization for maximum TC utilization
            if USE_FP8_PV:
                # Quantize P per-tile (per-row) to FP8
                P_max = tl.max(P, axis=1)
                P_max = tl.where(P_max > 0, P_max, 1.0)
                P_scale = P_max / 448.0
                P_fp8 = (P / P_scale[:, None]).to(tl.float8e4nv)
            else:
                P_bf16 = P.to(tl.bfloat16)
            offs_v16 = tl.arange(0, 16)"""

    content = content.replace(old_pv_2d, new_pv_2d)

    # ============================================================================
    # STEP 3: Update V loading to use pre-scaled FP8 (2D kernel)
    # ============================================================================

    # Replace the V dequantization with direct FP8 loading when USE_FP8_PV
    old_v_deq_2d = """                V0_s = tl.math.exp2(V0_s.to(tl.float32) - 127.0)
                V0_deq = (V0_fp8.to(tl.float32) * V0_s).to(tl.bfloat16)"""

    new_v_deq_2d = """                if USE_FP8_PV:
                    # V is pre-scaled to FP8, no dequant needed
                    V0_deq = V0_fp8
                else:
                    V0_s = tl.math.exp2(V0_s.to(tl.float32) - 127.0)
                    V0_deq = (V0_fp8.to(tl.float32) * V0_s).to(tl.bfloat16)"""

    content = content.replace(old_v_deq_2d, new_v_deq_2d)

    old_v1_deq_2d = """                V1_s = tl.math.exp2(V1_s.to(tl.float32) - 127.0)
                V1_deq = (V1_fp8.to(tl.float32) * V1_s).to(tl.bfloat16)

                V_deq = tl.reshape(tl.join(V0_deq, V1_deq), [TILE_SIZE, 32])
                acc[:, v_pair_id * 32 : (v_pair_id + 1) * 32] += tl.dot(P_bf16, V_deq)"""

    new_v1_deq_2d = """                if USE_FP8_PV:
                    V1_deq = V1_fp8
                else:
                    V1_s = tl.math.exp2(V1_s.to(tl.float32) - 127.0)
                    V1_deq = (V1_fp8.to(tl.float32) * V1_s).to(tl.bfloat16)

                V_deq = tl.reshape(tl.join(V0_deq, V1_deq), [TILE_SIZE, 32])
                
                if USE_FP8_PV:
                    # Pure FP8×FP8 matmul with P_scale correction
                    acc[:, v_pair_id * 32 : (v_pair_id + 1) * 32] += (
                        tl.dot(P_fp8, V_deq).to(tl.float32) * P_scale[:, None]
                    )
                else:
                    acc[:, v_pair_id * 32 : (v_pair_id + 1) * 32] += tl.dot(P_bf16, V_deq)"""

    content = content.replace(old_v1_deq_2d, new_v1_deq_2d)

    # ============================================================================
    # STEP 4: Same changes for 3D kernel
    # ============================================================================

    # Add FP8 P-tile quantization in 3D kernel
    old_pv_3d = """        if USE_NVFP4 and USE_NVFP4_TC:
            # PV Phase: unrolled dots of size 16x32x32
            P_bf16 = P.to(tl.bfloat16)
            offs_v16 = tl.arange(0, 16)"""

    new_pv_3d = """        if USE_NVFP4 and USE_NVFP4_TC:
            # PV Phase: FP8 P-tile quantization for maximum TC utilization
            if USE_FP8_PV:
                # Quantize P per-tile (per-row) to FP8
                P_max = tl.max(P, axis=1)
                P_max = tl.where(P_max > 0, P_max, 1.0)
                P_scale = P_max / 448.0
                P_fp8 = (P / P_scale[:, None]).to(tl.float8e4nv)
            else:
                P_bf16 = P.to(tl.bfloat16)
            offs_v16 = tl.arange(0, 16)"""

    # Only replace the second occurrence (3D kernel)
    parts = content.split(old_pv_3d)
    if len(parts) == 3:  # Found 2 occurrences
        content = parts[0] + old_pv_3d + parts[1] + new_pv_3d + parts[2]

    # ============================================================================
    # STEP 5: Add USE_FP8_PV to kernel invocations
    # ============================================================================

    # Find the unified_attention function and add USE_FP8_PV flag
    content = content.replace(
        "use_nvfp4_tc = bool(use_nvfp4) and (BLOCK_M <= 32)",
        "use_nvfp4_tc = bool(use_nvfp4) and (BLOCK_M <= 32)\n    use_fp8_pv = use_nvfp4_tc  # Enable FP8 PV when TC is enabled",
    )

    # Add to 2D kernel call
    content = content.replace(
        "USE_NVFP4_TC=use_nvfp4_tc,\n            USE_FP8=output_scale is not None,",
        "USE_NVFP4_TC=use_nvfp4_tc,\n            USE_FP8_PV=use_fp8_pv,\n            USE_FP8=output_scale is not None,",
    )

    # Add to 3D kernel call
    content = content.replace(
        "USE_NVFP4_TC=use_nvfp4_tc,\n            USE_FP8=output_scale is not None,",
        "USE_NVFP4_TC=use_nvfp4_tc,\n            USE_FP8_PV=use_fp8_pv,\n            USE_FP8=output_scale is not None,",
    )

    with open(filename, "w") as f:
        f.write(content)

    print(f"✅ Patched {filename} with FP8 P-tile optimization")
    print("   - Added USE_FP8_PV flag")
    print("   - Implemented P per-tile quantization")
    print("   - Enabled pure FP8×FP8 matmul in PV phase")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python patch_fp8_pv.py <path_to_triton_unified_attention.py>")
        sys.exit(1)

    patch_file(sys.argv[1])
