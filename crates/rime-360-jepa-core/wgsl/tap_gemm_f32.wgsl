// Portable FP32 64x64 tiled GEMM for the 4-layer intermediate tap Shim.

struct GemmParams {
    m_pad: u32,
    n_dim: u32,
    k_dim: u32,
    act_gelu: u32,
    a_off_v: u32,
    b_off_v: u32,
    c_off_v: u32,
    bias_off: u32,
    lambda_off: u32,
    res_scale: f32,
    use_bias: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: GemmParams;
@group(0) @binding(1) var<storage, read_write> act_v4: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> w_v4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> vec_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> hidden_v4: array<vec4<f32>>;

var<workgroup> smem_a: array<f32, 1024>;
var<workgroup> smem_b: array<f32, 1024>;

fn erf_approx(x: f32) -> f32 {
    let s = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return s * (1.0 - poly * exp(-ax * ax));
}

fn gelu_erf(x: f32) -> f32 {
    return 0.5 * x * (1.0 + erf_approx(x * 0.7071067811865475));
}

fn gemm_tile(wg: vec3<u32>, lid: vec3<u32>, apply_lambda: bool) -> array<vec4<f32>, 4> {
    let n0 = wg.x * 64u;
    let m0 = wg.y * 64u;
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let k_v4 = params.k_dim >> 2u;
    let n_v4 = params.n_dim >> 2u;
    let a_r = tid >> 2u;
    let a_c4 = tid & 3u;
    let b_r = tid >> 4u;
    let b_c4 = tid & 15u;

    for (var kt: u32 = 0u; kt < params.k_dim; kt = kt + 16u) {
        let gm = m0 + a_r;
        var av = vec4<f32>(0.0);
        if (gm < params.m_pad) {
            av = bitcast<vec4<f32>>(act_v4[params.a_off_v + gm * k_v4 + (kt >> 2u) + a_c4]);
        }
        let ab = a_r * 16u + a_c4 * 4u;
        smem_a[ab + 0u] = av.x;
        smem_a[ab + 1u] = av.y;
        smem_a[ab + 2u] = av.z;
        smem_a[ab + 3u] = av.w;

        let bv = bitcast<vec4<f32>>(w_v4[params.b_off_v + (kt + b_r) * n_v4 + (n0 >> 2u) + b_c4]);
        let bb = b_r * 64u + b_c4 * 4u;
        smem_b[bb + 0u] = bv.x;
        smem_b[bb + 1u] = bv.y;
        smem_b[bb + 2u] = bv.z;
        smem_b[bb + 3u] = bv.w;
        workgroupBarrier();

        let ar0 = ty * 4u;
        let bc0 = tx * 4u;
        for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
            let bvec = vec4<f32>(
                smem_b[kk * 64u + bc0 + 0u],
                smem_b[kk * 64u + bc0 + 1u],
                smem_b[kk * 64u + bc0 + 2u],
                smem_b[kk * 64u + bc0 + 3u],
            );
            acc0 = fma(vec4<f32>(smem_a[(ar0 + 0u) * 16u + kk]), bvec, acc0);
            acc1 = fma(vec4<f32>(smem_a[(ar0 + 1u) * 16u + kk]), bvec, acc1);
            acc2 = fma(vec4<f32>(smem_a[(ar0 + 2u) * 16u + kk]), bvec, acc2);
            acc3 = fma(vec4<f32>(smem_a[(ar0 + 3u) * 16u + kk]), bvec, acc3);
        }
        workgroupBarrier();
    }

    var bias = vec4<f32>(0.0);
    if (params.use_bias != 0u) {
        let c0 = n0 + tx * 4u;
        bias = vec4<f32>(
            vec_buf[params.bias_off + c0 + 0u],
            vec_buf[params.bias_off + c0 + 1u],
            vec_buf[params.bias_off + c0 + 2u],
            vec_buf[params.bias_off + c0 + 3u],
        );
    }
    acc0 = acc0 + bias;
    acc1 = acc1 + bias;
    acc2 = acc2 + bias;
    acc3 = acc3 + bias;

    if (apply_lambda) {
        let c0 = n0 + tx * 4u;
        let lam = vec4<f32>(
            vec_buf[params.lambda_off + c0 + 0u],
            vec_buf[params.lambda_off + c0 + 1u],
            vec_buf[params.lambda_off + c0 + 2u],
            vec_buf[params.lambda_off + c0 + 3u],
        );
        acc0 = acc0 * lam;
        acc1 = acc1 * lam;
        acc2 = acc2 * lam;
        acc3 = acc3 * lam;
    }

    return array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
}

@compute @workgroup_size(16, 16, 1)
fn gemm_f32_act(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    var rows = gemm_tile(wg, lid, false);
    if (params.act_gelu != 0u) {
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            rows[r] = vec4<f32>(
                gelu_erf(rows[r].x),
                gelu_erf(rows[r].y),
                gelu_erf(rows[r].z),
                gelu_erf(rows[r].w),
            );
        }
    }
    let n_v4 = params.n_dim >> 2u;
    let m0 = wg.y * 64u + lid.y * 4u;
    let c4 = (wg.x * 64u >> 2u) + lid.x;
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
        let gm = m0 + r;
        if (gm < params.m_pad) {
            act_v4[params.c_off_v + gm * n_v4 + c4] = bitcast<vec4<u32>>(rows[r]);
        }
    }
}

@compute @workgroup_size(16, 16, 1)
fn gemm_f32_res(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let rows = gemm_tile(wg, lid, true);
    let n_v4 = params.n_dim >> 2u;
    let m0 = wg.y * 64u + lid.y * 4u;
    let c4 = (wg.x * 64u >> 2u) + lid.x;
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
        let gm = m0 + r;
        if (gm < params.m_pad) {
            let idx = params.c_off_v + gm * n_v4 + c4;
            if (params.res_scale != 0.0) {
                hidden_v4[idx] = fma(vec4<f32>(params.res_scale), hidden_v4[idx], rows[r]);
            } else {
                hidden_v4[idx] = rows[r];
            }
        }
    }
}
