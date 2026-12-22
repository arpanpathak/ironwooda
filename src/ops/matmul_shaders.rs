//! Matrix multiplication compute shaders in GLSL 3.10 ES (Linux) and MSL (macOS).
//!
//! Covers four progressive optimization tiers:
//! 1. Naive `f32` (`0.25` FLOPs/byte)
//! 2. General `8x8` shared-memory tiled `f32` (`2.0` FLOPs/byte, arbitrary `M, K, N`)
//! 3. Register-tiled `32x32` (`4x4`/thread, `vec4`) `f32` (`8.0` FLOPs/byte)
//! 4. Register-tiled `32x32` packed `f16x2` / `half4` (`16.0` FLOPs/byte, 2 bytes/element)

/// Naive `f32` GEMM (`C = A * B`, arbitrary `M x K * K x N`) in GLSL 3.10 ES.
pub const MATMUL_F32_NAIVE_GLSL: &str = r#"#version 310 es
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(std430, binding = 0) readonly  buffer MatA { float a[]; };
layout(std430, binding = 1) readonly  buffer MatB { float b[]; };
layout(std430, binding = 2) writeonly buffer MatC { float c[]; };

layout(location = 0) uniform uint M;
layout(location = 1) uniform uint K;
layout(location = 2) uniform uint N;
layout(location = 3) uniform uint ROW_OFFSET;

void main() {
    uint col = gl_GlobalInvocationID.x;
    uint row = gl_GlobalInvocationID.y + ROW_OFFSET;
    if (row >= M || col >= N) {
        return;
    }
    float acc = 0.0;
    uint a_base = row * K;
    for (uint k = 0u; k < K; ++k) {
        acc += a[a_base + k] * b[k * N + col];
    }
    c[row * N + col] = acc;
}
"#;

/// Naive `f32` GEMM (`C = A * B`, arbitrary `M x K * K x N`) in Metal Shading Language.
pub const MATMUL_F32_NAIVE_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
struct Params { uint M; uint K; uint N; uint ROW_OFFSET; };

kernel void iron_main(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c       [[buffer(2)]],
    constant Params& p    [[buffer(3)]],
    uint3 gid             [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint row = gid.y + p.ROW_OFFSET;
    if (row >= p.M || col >= p.N) return;
    float acc = 0.0f;
    uint a_base = row * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        acc = fma(a[a_base + k], b[k * p.N + col], acc);
    }
    c[row * p.N + col] = acc;
}
"#;

/// General bounds-checked `8x8` shared-memory tiled `f32` GEMM in GLSL 3.10 ES.
pub const MATMUL_F32_TILED_GLSL: &str = r#"#version 310 es
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(std430, binding = 0) readonly  buffer MatA { float a[]; };
layout(std430, binding = 1) readonly  buffer MatB { float b[]; };
layout(std430, binding = 2) writeonly buffer MatC { float c[]; };

layout(location = 0) uniform uint M;
layout(location = 1) uniform uint K;
layout(location = 2) uniform uint N;
layout(location = 3) uniform uint ROW_OFFSET;

shared float tile_a[8][8];
shared float tile_b[8][8];

void main() {
    uint col = gl_GlobalInvocationID.x;
    uint row = gl_GlobalInvocationID.y + ROW_OFFSET;
    uint lx  = gl_LocalInvocationID.x;
    uint ly  = gl_LocalInvocationID.y;

    float acc = 0.0;
    uint num_tiles = (K + 7u) / 8u;

    for (uint t = 0u; t < num_tiles; ++t) {
        uint a_col = t * 8u + lx;
        uint b_row = t * 8u + ly;

        tile_a[ly][lx] = (row < M && a_col < K) ? a[row * K + a_col] : 0.0;
        tile_b[ly][lx] = (b_row < K && col < N) ? b[b_row * N + col] : 0.0;

        barrier();

        for (uint k = 0u; k < 8u; ++k) {
            acc += tile_a[ly][k] * tile_b[k][lx];
        }

        barrier();
    }

    if (row < M && col < N) {
        c[row * N + col] = acc;
    }
}
"#;

/// General bounds-checked `8x8` shared-memory tiled `f32` GEMM in Metal Shading Language.
pub const MATMUL_F32_TILED_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
struct Params { uint M; uint K; uint N; uint ROW_OFFSET; };

kernel void iron_main(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c       [[buffer(2)]],
    constant Params& p    [[buffer(3)]],
    uint3 gid             [[thread_position_in_grid]],
    uint3 lid             [[thread_position_in_threadgroup]])
{
    threadgroup float tile_a[8][8];
    threadgroup float tile_b[8][8];

    uint col = gid.x;
    uint row = gid.y + p.ROW_OFFSET;
    uint lx  = lid.x;
    uint ly  = lid.y;

    float acc = 0.0f;
    uint num_tiles = (p.K + 7u) / 8u;

    for (uint t = 0u; t < num_tiles; ++t) {
        uint a_col = t * 8u + lx;
        uint b_row = t * 8u + ly;

        tile_a[ly][lx] = (row < p.M && a_col < p.K) ? a[row * p.K + a_col] : 0.0f;
        tile_b[ly][lx] = (b_row < p.K && col < p.N) ? b[b_row * p.N + col] : 0.0f;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < 8u; ++k) {
            acc = fma(tile_a[ly][k], tile_b[k][lx], acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < p.M && col < p.N) {
        c[row * p.N + col] = acc;
    }
}
"#;

/// Register-tiled `32x32` workgroup (`4x4` per thread, `vec4`) `f32` GEMM in GLSL 3.10 ES.
pub const MATMUL_F32_REG32_GLSL: &str = r#"#version 310 es
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(std430, binding = 0) readonly  buffer MatA { vec4 a[]; };
layout(std430, binding = 1) readonly  buffer MatB { vec4 b[]; };
layout(std430, binding = 2) writeonly buffer MatC { vec4 c[]; };

layout(location = 0) uniform uint M;
layout(location = 1) uniform uint K;
layout(location = 2) uniform uint N;
layout(location = 3) uniform uint ROW_OFFSET;

shared vec4 tile_a[32][2];
shared vec4 tile_b[8][8];

void main() {
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint tid = (ly << 3u) | lx;

    uint k_vec = K >> 2u;
    uint n_vec = N >> 2u;

    uint wg_row = (gl_WorkGroupID.y << 5u) + ROW_OFFSET;
    uint wg_col_vec = gl_WorkGroupID.x << 3u;

    uint a_load_row = tid >> 1u;
    uint a_load_k4  = tid & 1u;

    vec4 acc0 = vec4(0.0);
    vec4 acc1 = vec4(0.0);
    vec4 acc2 = vec4(0.0);
    vec4 acc3 = vec4(0.0);

    uint num_tiles = K >> 3u;
    uint r0 = ly << 2u;

    for (uint t = 0u; t < num_tiles; ++t) {
        uint k_base_vec = t << 1u;
        tile_a[a_load_row][a_load_k4] = a[(wg_row + a_load_row) * k_vec + k_base_vec + a_load_k4];

        uint b_row = (t << 3u) + ly;
        tile_b[ly][lx] = b[b_row * n_vec + wg_col_vec + lx];

        barrier();

        vec4 a0_lo = tile_a[r0 + 0u][0];
        vec4 a1_lo = tile_a[r0 + 1u][0];
        vec4 a2_lo = tile_a[r0 + 2u][0];
        vec4 a3_lo = tile_a[r0 + 3u][0];

        vec4 b0 = tile_b[0][lx];
        acc0 += a0_lo.x * b0; acc1 += a1_lo.x * b0; acc2 += a2_lo.x * b0; acc3 += a3_lo.x * b0;
        vec4 b1 = tile_b[1][lx];
        acc0 += a0_lo.y * b1; acc1 += a1_lo.y * b1; acc2 += a2_lo.y * b1; acc3 += a3_lo.y * b1;
        vec4 b2 = tile_b[2][lx];
        acc0 += a0_lo.z * b2; acc1 += a1_lo.z * b2; acc2 += a2_lo.z * b2; acc3 += a3_lo.z * b2;
        vec4 b3 = tile_b[3][lx];
        acc0 += a0_lo.w * b3; acc1 += a1_lo.w * b3; acc2 += a2_lo.w * b3; acc3 += a3_lo.w * b3;

        vec4 a0_hi = tile_a[r0 + 0u][1];
        vec4 a1_hi = tile_a[r0 + 1u][1];
        vec4 a2_hi = tile_a[r0 + 2u][1];
        vec4 a3_hi = tile_a[r0 + 3u][1];

        vec4 b4 = tile_b[4][lx];
        acc0 += a0_hi.x * b4; acc1 += a1_hi.x * b4; acc2 += a2_hi.x * b4; acc3 += a3_hi.x * b4;
        vec4 b5 = tile_b[5][lx];
        acc0 += a0_hi.y * b5; acc1 += a1_hi.y * b5; acc2 += a2_hi.y * b5; acc3 += a3_hi.y * b5;
        vec4 b6 = tile_b[6][lx];
        acc0 += a0_hi.z * b6; acc1 += a1_hi.z * b6; acc2 += a2_hi.z * b6; acc3 += a3_hi.z * b6;
        vec4 b7 = tile_b[7][lx];
        acc0 += a0_hi.w * b7; acc1 += a1_hi.w * b7; acc2 += a2_hi.w * b7; acc3 += a3_hi.w * b7;

        barrier();
    }

    uint out_row = wg_row + r0;
    uint out_col = wg_col_vec + lx;
    c[(out_row + 0u) * n_vec + out_col] = acc0;
    c[(out_row + 1u) * n_vec + out_col] = acc1;
    c[(out_row + 2u) * n_vec + out_col] = acc2;
    c[(out_row + 3u) * n_vec + out_col] = acc3;
}
"#;

/// Register-tiled `32x32` workgroup (`4x4` per thread, `float4`) `f32` GEMM in MSL.
pub const MATMUL_F32_REG32_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
struct Params { uint M; uint K; uint N; uint ROW_OFFSET; };

kernel void iron_main(
    device const float4* a [[buffer(0)]],
    device const float4* b [[buffer(1)]],
    device float4* c       [[buffer(2)]],
    constant Params& p     [[buffer(3)]],
    uint3 lid              [[thread_position_in_threadgroup]],
    uint3 wid              [[threadgroup_position_in_grid]])
{
    threadgroup float4 tile_a[32][2];
    threadgroup float4 tile_b[8][8];

    uint lx = lid.x;
    uint ly = lid.y;
    uint tid = (ly << 3u) | lx;

    uint k_vec = p.K >> 2u;
    uint n_vec = p.N >> 2u;

    uint wg_row = (wid.y << 5u) + p.ROW_OFFSET;
    uint wg_col_vec = wid.x << 3u;

    uint a_load_row = tid >> 1u;
    uint a_load_k4  = tid & 1u;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float4 acc2 = float4(0.0f);
    float4 acc3 = float4(0.0f);

    uint num_tiles = p.K >> 3u;
    uint r0 = ly << 2u;

    for (uint t = 0u; t < num_tiles; ++t) {
        uint k_base_vec = t << 1u;
        tile_a[a_load_row][a_load_k4] = a[(wg_row + a_load_row) * k_vec + k_base_vec + a_load_k4];

        uint b_row = (t << 3u) + ly;
        tile_b[ly][lx] = b[b_row * n_vec + wg_col_vec + lx];

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 a0_lo = tile_a[r0 + 0u][0];
        float4 a1_lo = tile_a[r0 + 1u][0];
        float4 a2_lo = tile_a[r0 + 2u][0];
        float4 a3_lo = tile_a[r0 + 3u][0];

        float4 b0 = tile_b[0][lx];
        acc0 = fma(float4(a0_lo.x), b0, acc0); acc1 = fma(float4(a1_lo.x), b0, acc1);
        acc2 = fma(float4(a2_lo.x), b0, acc2); acc3 = fma(float4(a3_lo.x), b0, acc3);
        float4 b1 = tile_b[1][lx];
        acc0 = fma(float4(a0_lo.y), b1, acc0); acc1 = fma(float4(a1_lo.y), b1, acc1);
        acc2 = fma(float4(a2_lo.y), b1, acc2); acc3 = fma(float4(a3_lo.y), b1, acc3);
        float4 b2 = tile_b[2][lx];
        acc0 = fma(float4(a0_lo.z), b2, acc0); acc1 = fma(float4(a1_lo.z), b2, acc1);
        acc2 = fma(float4(a2_lo.z), b2, acc2); acc3 = fma(float4(a3_lo.z), b2, acc3);
        float4 b3 = tile_b[3][lx];
        acc0 = fma(float4(a0_lo.w), b3, acc0); acc1 = fma(float4(a1_lo.w), b3, acc1);
        acc2 = fma(float4(a2_lo.w), b3, acc2); acc3 = fma(float4(a3_lo.w), b3, acc3);

        float4 a0_hi = tile_a[r0 + 0u][1];
        float4 a1_hi = tile_a[r0 + 1u][1];
        float4 a2_hi = tile_a[r0 + 2u][1];
        float4 a3_hi = tile_a[r0 + 3u][1];

        float4 b4 = tile_b[4][lx];
        acc0 = fma(float4(a0_hi.x), b4, acc0); acc1 = fma(float4(a1_hi.x), b4, acc1);
        acc2 = fma(float4(a2_hi.x), b4, acc2); acc3 = fma(float4(a3_hi.x), b4, acc3);
        float4 b5 = tile_b[5][lx];
        acc0 = fma(float4(a0_hi.y), b5, acc0); acc1 = fma(float4(a1_hi.y), b5, acc1);
        acc2 = fma(float4(a2_hi.y), b5, acc2); acc3 = fma(float4(a3_hi.y), b5, acc3);
        float4 b6 = tile_b[6][lx];
        acc0 = fma(float4(a0_hi.z), b6, acc0); acc1 = fma(float4(a1_hi.z), b6, acc1);
        acc2 = fma(float4(a2_hi.z), b6, acc2); acc3 = fma(float4(a3_hi.z), b6, acc3);
        float4 b7 = tile_b[7][lx];
        acc0 = fma(float4(a0_hi.w), b7, acc0); acc1 = fma(float4(a1_hi.w), b7, acc1);
        acc2 = fma(float4(a2_hi.w), b7, acc2); acc3 = fma(float4(a3_hi.w), b7, acc3);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_row = wg_row + r0;
    uint out_col = wg_col_vec + lx;
    c[(out_row + 0u) * n_vec + out_col] = acc0;
    c[(out_row + 1u) * n_vec + out_col] = acc1;
    c[(out_row + 2u) * n_vec + out_col] = acc2;
    c[(out_row + 3u) * n_vec + out_col] = acc3;
}
"#;

/// Register-tiled `32x32` packed `f16x2` (`mediump vec4`) GEMM in GLSL 3.10 ES.
pub const MATMUL_F16_REG32_GLSL: &str = r#"#version 310 es
precision mediump float;

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(std430, binding = 0) readonly  buffer MatA { uvec2 a[]; };
layout(std430, binding = 1) readonly  buffer MatB { uvec2 b[]; };
layout(std430, binding = 2) writeonly buffer MatC { uvec2 c[]; };

layout(location = 0) uniform uint M;
layout(location = 1) uniform uint K;
layout(location = 2) uniform uint N;
layout(location = 3) uniform uint ROW_OFFSET;

shared mediump vec4 tile_a[32][2];
shared mediump vec4 tile_b[8][8];

mediump vec4 unpack4(uvec2 pair_words) {
    return vec4(unpackHalf2x16(pair_words.x), unpackHalf2x16(pair_words.y));
}

uvec2 pack4(mediump vec4 values) {
    return uvec2(packHalf2x16(values.xy), packHalf2x16(values.zw));
}

void main() {
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint tid = (ly << 3u) | lx;

    uint k_vec = K >> 2u;
    uint n_vec = N >> 2u;

    uint wg_row = (gl_WorkGroupID.y << 5u) + ROW_OFFSET;
    uint wg_col_vec = gl_WorkGroupID.x << 3u;

    uint a_load_row = tid >> 1u;
    uint a_load_k4  = tid & 1u;

    mediump vec4 acc0 = vec4(0.0);
    mediump vec4 acc1 = vec4(0.0);
    mediump vec4 acc2 = vec4(0.0);
    mediump vec4 acc3 = vec4(0.0);

    uint num_tiles = K >> 3u;
    uint r0 = ly << 2u;

    for (uint t = 0u; t < num_tiles; ++t) {
        uint k_base_vec = t << 1u;
        tile_a[a_load_row][a_load_k4] =
            unpack4(a[(wg_row + a_load_row) * k_vec + k_base_vec + a_load_k4]);

        uint b_row = (t << 3u) + ly;
        tile_b[ly][lx] = unpack4(b[b_row * n_vec + wg_col_vec + lx]);

        barrier();

        mediump vec4 a0_lo = tile_a[r0 + 0u][0];
        mediump vec4 a1_lo = tile_a[r0 + 1u][0];
        mediump vec4 a2_lo = tile_a[r0 + 2u][0];
        mediump vec4 a3_lo = tile_a[r0 + 3u][0];

        mediump vec4 b0 = tile_b[0][lx];
        acc0 += a0_lo.x * b0; acc1 += a1_lo.x * b0; acc2 += a2_lo.x * b0; acc3 += a3_lo.x * b0;
        mediump vec4 b1 = tile_b[1][lx];
        acc0 += a0_lo.y * b1; acc1 += a1_lo.y * b1; acc2 += a2_lo.y * b1; acc3 += a3_lo.y * b1;
        mediump vec4 b2 = tile_b[2][lx];
        acc0 += a0_lo.z * b2; acc1 += a1_lo.z * b2; acc2 += a2_lo.z * b2; acc3 += a3_lo.z * b2;
        mediump vec4 b3 = tile_b[3][lx];
        acc0 += a0_lo.w * b3; acc1 += a1_lo.w * b3; acc2 += a2_lo.w * b3; acc3 += a3_lo.w * b3;

        mediump vec4 a0_hi = tile_a[r0 + 0u][1];
        mediump vec4 a1_hi = tile_a[r0 + 1u][1];
        mediump vec4 a2_hi = tile_a[r0 + 2u][1];
        mediump vec4 a3_hi = tile_a[r0 + 3u][1];

        mediump vec4 b4 = tile_b[4][lx];
        acc0 += a0_hi.x * b4; acc1 += a1_hi.x * b4; acc2 += a2_hi.x * b4; acc3 += a3_hi.x * b4;
        mediump vec4 b5 = tile_b[5][lx];
        acc0 += a0_hi.y * b5; acc1 += a1_hi.y * b5; acc2 += a2_hi.y * b5; acc3 += a3_hi.y * b5;
        mediump vec4 b6 = tile_b[6][lx];
        acc0 += a0_hi.z * b6; acc1 += a1_hi.z * b6; acc2 += a2_hi.z * b6; acc3 += a3_hi.z * b6;
        mediump vec4 b7 = tile_b[7][lx];
        acc0 += a0_hi.w * b7; acc1 += a1_hi.w * b7; acc2 += a2_hi.w * b7; acc3 += a3_hi.w * b7;

        barrier();
    }

    uint out_row = wg_row + r0;
    uint out_col = wg_col_vec + lx;
    c[(out_row + 0u) * n_vec + out_col] = pack4(acc0);
    c[(out_row + 1u) * n_vec + out_col] = pack4(acc1);
    c[(out_row + 2u) * n_vec + out_col] = pack4(acc2);
    c[(out_row + 3u) * n_vec + out_col] = pack4(acc3);
}
"#;

/// Register-tiled `32x32` native `half4` GEMM in Metal Shading Language.
pub const MATMUL_F16_REG32_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
struct Params { uint M; uint K; uint N; uint ROW_OFFSET; };

kernel void iron_main(
    device const half4* a [[buffer(0)]],
    device const half4* b [[buffer(1)]],
    device half4* c       [[buffer(2)]],
    constant Params& p    [[buffer(3)]],
    uint3 lid             [[thread_position_in_threadgroup]],
    uint3 wid             [[threadgroup_position_in_grid]])
{
    threadgroup half4 tile_a[32][2];
    threadgroup half4 tile_b[8][8];

    uint lx = lid.x;
    uint ly = lid.y;
    uint tid = (ly << 3u) | lx;

    uint k_vec = p.K >> 2u;
    uint n_vec = p.N >> 2u;

    uint wg_row = (wid.y << 5u) + p.ROW_OFFSET;
    uint wg_col_vec = wid.x << 3u;

    uint a_load_row = tid >> 1u;
    uint a_load_k4  = tid & 1u;

    half4 acc0 = half4(0.0h);
    half4 acc1 = half4(0.0h);
    half4 acc2 = half4(0.0h);
    half4 acc3 = half4(0.0h);

    uint num_tiles = p.K >> 3u;
    uint r0 = ly << 2u;

    for (uint t = 0u; t < num_tiles; ++t) {
        uint k_base_vec = t << 1u;
        tile_a[a_load_row][a_load_k4] = a[(wg_row + a_load_row) * k_vec + k_base_vec + a_load_k4];

        uint b_row = (t << 3u) + ly;
        tile_b[ly][lx] = b[b_row * n_vec + wg_col_vec + lx];

        threadgroup_barrier(mem_flags::mem_threadgroup);

        half4 a0_lo = tile_a[r0 + 0u][0];
        half4 a1_lo = tile_a[r0 + 1u][0];
        half4 a2_lo = tile_a[r0 + 2u][0];
        half4 a3_lo = tile_a[r0 + 3u][0];

        half4 b0 = tile_b[0][lx];
        acc0 = fma(half4(a0_lo.x), b0, acc0); acc1 = fma(half4(a1_lo.x), b0, acc1);
        acc2 = fma(half4(a2_lo.x), b0, acc2); acc3 = fma(half4(a3_lo.x), b0, acc3);
        half4 b1 = tile_b[1][lx];
        acc0 = fma(half4(a0_lo.y), b1, acc0); acc1 = fma(half4(a1_lo.y), b1, acc1);
        acc2 = fma(half4(a2_lo.y), b1, acc2); acc3 = fma(half4(a3_lo.y), b1, acc3);
        half4 b2 = tile_b[2][lx];
        acc0 = fma(half4(a0_lo.z), b2, acc0); acc1 = fma(half4(a1_lo.z), b2, acc1);
        acc2 = fma(half4(a2_lo.z), b2, acc2); acc3 = fma(half4(a3_lo.z), b2, acc3);
        half4 b3 = tile_b[3][lx];
        acc0 = fma(half4(a0_lo.w), b3, acc0); acc1 = fma(half4(a1_lo.w), b3, acc1);
        acc2 = fma(half4(a2_lo.w), b3, acc2); acc3 = fma(half4(a3_lo.w), b3, acc3);

        half4 a0_hi = tile_a[r0 + 0u][1];
        half4 a1_hi = tile_a[r0 + 1u][1];
        half4 a2_hi = tile_a[r0 + 2u][1];
        half4 a3_hi = tile_a[r0 + 3u][1];

        half4 b4 = tile_b[4][lx];
        acc0 = fma(half4(a0_hi.x), b4, acc0); acc1 = fma(half4(a1_hi.x), b4, acc1);
        acc2 = fma(half4(a2_hi.x), b4, acc2); acc3 = fma(half4(a3_hi.x), b4, acc3);
        half4 b5 = tile_b[5][lx];
        acc0 = fma(half4(a0_hi.y), b5, acc0); acc1 = fma(half4(a1_hi.y), b5, acc1);
        acc2 = fma(half4(a2_hi.y), b5, acc2); acc3 = fma(half4(a3_hi.y), b5, acc3);
        half4 b6 = tile_b[6][lx];
        acc0 = fma(half4(a0_hi.z), b6, acc0); acc1 = fma(half4(a1_hi.z), b6, acc1);
        acc2 = fma(half4(a2_hi.z), b6, acc2); acc3 = fma(half4(a3_hi.z), b6, acc3);
        half4 b7 = tile_b[7][lx];
        acc0 = fma(half4(a0_hi.w), b7, acc0); acc1 = fma(half4(a1_hi.w), b7, acc1);
        acc2 = fma(half4(a2_hi.w), b7, acc2); acc3 = fma(half4(a3_hi.w), b7, acc3);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_row = wg_row + r0;
    uint out_col = wg_col_vec + lx;
    c[(out_row + 0u) * n_vec + out_col] = acc0;
    c[(out_row + 1u) * n_vec + out_col] = acc1;
    c[(out_row + 2u) * n_vec + out_col] = acc2;
    c[(out_row + 3u) * n_vec + out_col] = acc3;
}
"#;
