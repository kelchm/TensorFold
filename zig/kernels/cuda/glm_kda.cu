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

extern "C" __global__ void __launch_bounds__(512) tf_glm_kda_step_lazy(
        int H, const float* __restrict__ state_in,
        const float* __restrict__ prev_k, const __nv_bfloat16* __restrict__ prev_v,
        const float* __restrict__ prev_g, const float* __restrict__ prev_b, int prev_rows,
        const float* __restrict__ q_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, __nv_bfloat16* __restrict__ y_out, float* __restrict__ state_out) {
    glm_pdl::enter();
    step_lazy_kernel_body<16, 16, true>(
        H, state_in, prev_k, prev_v, prev_g, prev_b, prev_rows,
        q_in, k_save, v_save, g_save, b_save, rows, y_out, state_out);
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
