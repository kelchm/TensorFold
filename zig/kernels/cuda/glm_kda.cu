// GLM keeps its existing image, entry points, bounds and compiler flags.
#include "common/kda.cuh"
#include "glm_pdl.cuh"

extern "C" __global__ void __launch_bounds__(1024) tf_glm_kda_chain(
        int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off, const __nv_bfloat16* __restrict__ A,
        int a_stride, const __nv_bfloat16* __restrict__ G, int g_stride, const __nv_bfloat16* __restrict__ cs,
        const float* __restrict__ cw, const float* __restrict__ state_in, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ norm_w, float eps, float lower, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ state_out, float* __restrict__ k_save,
        __nv_bfloat16* __restrict__ v_save, float* __restrict__ g_save, float* __restrict__ b_save) {
    glm_pdl::enter();
    chain_kernel_body(
        H, P, p_stride, b_off, A, a_stride, G, g_stride, cs, cw, state_in, a_log, dt_bias, norm_w, eps, lower, rows,
        out, state_out, k_save, v_save, g_save, b_save);
}

extern "C" __global__ void __launch_bounds__(1024) tf_glm_kda_replay(
        int H, const float* __restrict__ state_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, float* __restrict__ state_out) {
    glm_pdl::enter();
    replay_kernel_body(H, state_in, k_save, v_save, g_save, b_save, rows, state_out);
}

extern "C" __global__ void __launch_bounds__(1024) tf_glm_kda_replay_layers(
        int H, const float* __restrict__ state_in, size_t state_stride, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        size_t kv_stride, size_t b_stride, int rows, float* __restrict__ state_out) {
    glm_pdl::enter();
    replay_layers_kernel_body(
        H, state_in, state_stride, k_save, v_save, g_save, b_save, kv_stride, b_stride, rows, state_out);
}

extern "C" __global__ void __launch_bounds__(512) tf_glm_kda_prep(
        int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off, const __nv_bfloat16* __restrict__ A,
        int a_stride, const __nv_bfloat16* __restrict__ cs, const float* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float lower, float* __restrict__ q_out,
        float* __restrict__ k_save, __nv_bfloat16* __restrict__ v_save, float* __restrict__ g_save,
        float* __restrict__ b_save) {
    glm_pdl::enter();
    prep_kernel_body(
        H, P, p_stride, b_off, A, a_stride, cs, cw, a_log, dt_bias, lower, q_out, k_save, v_save, g_save, b_save);
}

extern "C" __global__ void __launch_bounds__(128) tf_glm_kda_prep_tile(
        int H, int rows, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off, const __nv_bfloat16* __restrict__ A,
        int a_stride, const __nv_bfloat16* __restrict__ cs, const float* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float lower, float* __restrict__ q_out,
        float* __restrict__ k_save, __nv_bfloat16* __restrict__ v_save, float* __restrict__ g_save,
        float* __restrict__ b_save) {
    glm_pdl::enter();
    prep_tile_kernel_body<64>(
        H, rows, P, p_stride, b_off, A, a_stride, cs, cw, a_log, dt_bias, lower, q_out, k_save, v_save, g_save, b_save);
}

extern "C" __global__ void __launch_bounds__(256) tf_glm_kda_step(
        int H, const float* __restrict__ state_in, const float* __restrict__ q_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, __nv_bfloat16* __restrict__ y_out, float* __restrict__ state_out) {
    glm_pdl::enter();
    step_kernel_body<8, 8>(H, state_in, q_in, k_save, v_save, g_save, b_save, rows, y_out, state_out);
}

extern "C" __global__ void __launch_bounds__(512) tf_glm_kda_step_wide(
        int H, const float* __restrict__ state_in, const float* __restrict__ q_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, __nv_bfloat16* __restrict__ y_out, float* __restrict__ state_out) {
    glm_pdl::enter();
    step_kernel_body<16, 16, true>(H, state_in, q_in, k_save, v_save, g_save, b_save, rows, y_out, state_out);
}

extern "C" __global__ void __launch_bounds__(256) tf_glm_kda_step_lazy(
        int H, const float* __restrict__ state_in,
        const float* __restrict__ prev_k, const __nv_bfloat16* __restrict__ prev_v,
        const float* __restrict__ prev_g, const float* __restrict__ prev_b, int prev_rows,
        const float* __restrict__ q_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, __nv_bfloat16* __restrict__ y_out, float* __restrict__ state_out) {
    glm_pdl::enter();
    step_lazy_union_body<8, 16, 8>(
        H, state_in, prev_k, prev_v, prev_g, prev_b, prev_rows,
        q_in, k_save, v_save, g_save, b_save, rows, y_out, state_out);
}

struct KdaSegStep {
    const float* state_in;
    const float* prev_k;
    const __nv_bfloat16* prev_v;
    const float* prev_g;
    const float* prev_b;
    const float* q_in;
    const float* k_save;
    const __nv_bfloat16* v_save;
    const float* g_save;
    const float* b_save;
    __nv_bfloat16* y_out;
    float* state_out;
    int prev_rows;
    int rows;
};
struct KdaSegBatch {
    KdaSegStep s[4];
    int count;
    int pad;
};

// Batched multi-segment lazy decode step: grid=(4, H, count), WARPS=8/TR=8 + L2::evict_first state (-0.96 ms C=2, -1.10 ms C=4).
extern "C" __global__ void __launch_bounds__(256) tf_glm_kda_step_lazy_batched(
        int H, const __grid_constant__ KdaSegBatch batch) {
    glm_pdl::enter();
    const int seg = blockIdx.z;
    if (seg >= batch.count) return;
    const KdaSegStep d = batch.s[seg];
    step_lazy_union_body<8, 16, 8>(
        H, d.state_in, d.prev_k, d.prev_v, d.prev_g, d.prev_b, d.prev_rows,
        d.q_in, d.k_save, d.v_save, d.g_save, d.b_save, d.rows, d.y_out, d.state_out);
}

struct KdaPrepSeg {
    const __nv_bfloat16* p_src;
    __nv_bfloat16* p_dst;
    const __nv_bfloat16* a;
    const __nv_bfloat16* conv_state;
    float* q_out;
    float* k_save;
    __nv_bfloat16* v_save;
    float* g_save;
    float* b_save;
    int rows;
    int pad;
};
struct KdaPrepBatch {
    KdaPrepSeg s[4];
    int count;
    int pad;
};

// Batched multi-segment decode prep + inline q/k/v copy to st.proj (eliminates 4x cuMemcpyDtoDAsync & 4x prep/layer).
extern "C" __global__ void __launch_bounds__(512) tf_glm_kda_prep_batched(
        int H, int p_stride, int b_off, int a_stride, const float* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float lower,
        const __grid_constant__ KdaPrepBatch batch) {
    glm_pdl::enter();
    const int seg = blockIdx.z;
    if (seg >= batch.count) return;
    const KdaPrepSeg d = batch.s[seg];
    const int r = blockIdx.x;
    if (r >= d.rows) return;
    if (d.p_dst != nullptr && threadIdx.x < 3 * DK) {
        const int c = (threadIdx.x / DK) * H * DK + blockIdx.y * DK + (threadIdx.x % DK);
        d.p_dst[(size_t)r * p_stride + c] = d.p_src[(size_t)r * p_stride + c];
    }
    prep_kernel_body(
        H, d.p_src, p_stride, b_off, d.a, a_stride, d.conv_state, cw, a_log, dt_bias, lower,
        d.q_out, d.k_save, d.v_save, d.g_save, d.b_save);
}

struct KdaOutSeg {
    const __nv_bfloat16* y_in;
    const __nv_bfloat16* g;
    __nv_bfloat16* out;
    const float* k_src;
    const __nv_bfloat16* v_src;
    const float* g_src;
    const float* b_src;
    float* k_dst;
    __nv_bfloat16* v_dst;
    float* g_dst;
    float* b_dst;
    int rows;
    int has_save;
};
struct KdaOutBatch {
    KdaOutSeg s[4];
    int count;
    int pad;
};

// Batched multi-segment decode gated RMSNorm + optional lazy save copy (grid=(max_rows, H, count)).
extern "C" __global__ void __launch_bounds__(128) tf_glm_kda_out_batched(
        int H, int g_stride, const __nv_bfloat16* __restrict__ norm_w, float eps,
        const __grid_constant__ KdaOutBatch batch) {
    glm_pdl::enter();
    const int seg = blockIdx.z;
    if (seg >= batch.count) return;
    const KdaOutSeg d = batch.s[seg];
    if ((int)blockIdx.x >= d.rows) return;
    if (d.has_save) {
        out_save_kernel_body(
            H, d.y_in, d.g, g_stride, norm_w, eps, d.out,
            d.k_src, d.v_src, d.g_src, d.b_src, d.k_dst, d.v_dst, d.g_dst, d.b_dst);
    } else {
        out_kernel_body(H, d.y_in, d.g, g_stride, norm_w, eps, d.out);
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_glm_kda_out(
        int H, const __nv_bfloat16* __restrict__ y_in, const __nv_bfloat16* __restrict__ G, int g_stride,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out) {
    glm_pdl::enter();
    out_kernel_body(H, y_in, G, g_stride, norm_w, eps, out);
}

extern "C" __global__ void __launch_bounds__(128) tf_glm_kda_out_save(
        int H, const __nv_bfloat16* __restrict__ y_in, const __nv_bfloat16* __restrict__ G, int g_stride,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
        const float* __restrict__ k_src, const __nv_bfloat16* __restrict__ v_src,
        const float* __restrict__ g_src, const float* __restrict__ b_src,
        float* __restrict__ k_dst, __nv_bfloat16* __restrict__ v_dst,
        float* __restrict__ g_dst, float* __restrict__ b_dst) {
    glm_pdl::enter();
    out_save_kernel_body(H, y_in, G, g_stride, norm_w, eps, out, k_src, v_src, g_src, b_src, k_dst, v_dst, g_dst, b_dst);
}

extern "C" __global__ void __launch_bounds__(128) tf_glm_kda_prep_tile_wy(
        int H, int rows, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off, const __nv_bfloat16* __restrict__ A,
        int a_stride, const __nv_bfloat16* __restrict__ cs, const float* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float lower,
        __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
        __nv_bfloat16* __restrict__ log_g_out, float* __restrict__ b_out) {
    glm_pdl::enter();
    prep_tile_wy_body<64>(
        H, rows, P, p_stride, b_off, A, a_stride, cs, cw, a_log, dt_bias, lower, q_out, k_out, v_out, log_g_out, b_out);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_glm_kda_step_wy16_out(
        int H, const float* __restrict__ state_in, const __nv_bfloat16* __restrict__ q_in,
        const __nv_bfloat16* __restrict__ k_in, const __nv_bfloat16* __restrict__ v_in,
        const __nv_bfloat16* __restrict__ log_g_in, const float* __restrict__ b_in,
        const __nv_bfloat16* __restrict__ G, int g_stride, const __nv_bfloat16* __restrict__ norm_w,
        float eps, int rows, __nv_bfloat16* __restrict__ out, float* __restrict__ state_out) {
    glm_pdl::enter();
    step_wy16_out_kernel_body(H, state_in, q_in, k_in, v_in, log_g_in, b_in, G, g_stride, norm_w, eps, rows, out, state_out);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_glm_kda_prep_wy16_out(
        int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off,
        const __nv_bfloat16* __restrict__ A, int a_stride, const __nv_bfloat16* __restrict__ cs,
        const float* __restrict__ cw, const float* __restrict__ state_in,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        const __nv_bfloat16* __restrict__ G, int g_stride, const __nv_bfloat16* __restrict__ norm_w,
        float eps, float lower, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ state_out) {
    glm_pdl::enter();
    prep_wy16_out_kernel_body(
        H, P, p_stride, b_off, A, a_stride, cs, cw, state_in, a_log, dt_bias,
        G, g_stride, norm_w, eps, lower, rows, out, state_out);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_glm_kda_prep_wy16_phase1(
        int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off,
        const __nv_bfloat16* __restrict__ A, int a_stride, const __nv_bfloat16* __restrict__ cs,
        const float* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        float lower, int rows,
        __nv_bfloat16* __restrict__ Q_out, __nv_bfloat16* __restrict__ K_out,
        __nv_bfloat16* __restrict__ W_out, __nv_bfloat16* __restrict__ U_out,
        __nv_bfloat16* __restrict__ M_out, float* __restrict__ G_last_out) {
    glm_pdl::enter();
    prep_wy16_phase1_kernel_body(
        H, P, p_stride, b_off, A, a_stride, cs, cw, a_log, dt_bias, lower, rows,
        Q_out, K_out, W_out, U_out, M_out, G_last_out);
}

extern "C" __global__ void __launch_bounds__(64, 4) tf_glm_kda_step_wy16_dv32(
        int H, const float* __restrict__ state_in,
        const __nv_bfloat16* __restrict__ Q_in, const __nv_bfloat16* __restrict__ K_in,
        const __nv_bfloat16* __restrict__ W_in, const __nv_bfloat16* __restrict__ U_in,
        const __nv_bfloat16* __restrict__ M_in, const float* __restrict__ G_last_in,
        int rows, __nv_bfloat16* __restrict__ y_out, float* __restrict__ state_out) {
    glm_pdl::enter();
    step_wy16_dv32_kernel_body(
        H, state_in, Q_in, K_in, W_in, U_in, M_in, G_last_in, rows, y_out, state_out);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_glm_kda_out_tile16(
        int H, const __nv_bfloat16* __restrict__ y_in, const __nv_bfloat16* __restrict__ G, int g_stride,
        const __nv_bfloat16* __restrict__ norm_w, float eps, int rows, __nv_bfloat16* __restrict__ out) {
    glm_pdl::enter();
    out_tile16_kernel_body(H, y_in, G, g_stride, norm_w, eps, rows, out);
}
