// Native FP16 64x64 tiled GEMM for the 4-layer intermediate tap Shim.

enable f16;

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
@group(0) @binding(1) var<storage, read_write> act_v8: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> w_v8: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> vec_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> hidden_v4: array<vec4<f32>>;

var<workgroup> smem_a: array<f16, 1024>;
var<workgroup> smem_b: array<f16, 1024>;
var<workgroup> smem_out: array<f16, 4096>;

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

fn unpack_u32_to_smem_a(dst: u32, v: vec4<u32>) {
    let p0 = vec2<f16>(unpack2x16float(v.x));
    let p1 = vec2<f16>(unpack2x16float(v.y));
    let p2 = vec2<f16>(unpack2x16float(v.z));
    let p3 = vec2<f16>(unpack2x16float(v.w));
    smem_a[dst + 0u] = p0.x; smem_a[dst + 1u] = p0.y;
    smem_a[dst + 2u] = p1.x; smem_a[dst + 3u] = p1.y;
    smem_a[dst + 4u] = p2.x; smem_a[dst + 5u] = p2.y;
    smem_a[dst + 6u] = p3.x; smem_a[dst + 7u] = p3.y;
}

fn unpack_u32_to_smem_b(dst: u32, v: vec4<u32>) {
    let p0 = vec2<f16>(unpack2x16float(v.x));
    let p1 = vec2<f16>(unpack2x16float(v.y));
    let p2 = vec2<f16>(unpack2x16float(v.z));
    let p3 = vec2<f16>(unpack2x16float(v.w));
    smem_b[dst + 0u] = p0.x; smem_b[dst + 1u] = p0.y;
    smem_b[dst + 2u] = p1.x; smem_b[dst + 3u] = p1.y;
    smem_b[dst + 4u] = p2.x; smem_b[dst + 5u] = p2.y;
    smem_b[dst + 6u] = p3.x; smem_b[dst + 7u] = p3.y;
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

    let k_v8 = params.k_dim >> 3u;
    let n_v8 = params.n_dim >> 3u;
    let a_r = tid >> 1u;
    let a_c8 = tid & 1u;
    let b_r = tid >> 3u;
    let b_c8 = tid & 7u;

    for (var kt: u32 = 0u; kt < params.k_dim; kt = kt + 16u) {
        if (tid < 128u) {
            let gm = m0 + a_r;
            let dst_a = a_r * 16u + a_c8 * 8u;
            if (gm < params.m_pad) {
                unpack_u32_to_smem_a(dst_a, act_v8[params.a_off_v + gm * k_v8 + (kt >> 3u) + a_c8]);
            } else {
                for (var i: u32 = 0u; i < 8u; i = i + 1u) { smem_a[dst_a + i] = 0.0h; }
            }
            let dst_b = b_r * 64u + b_c8 * 8u;
            unpack_u32_to_smem_b(dst_b, w_v8[params.b_off_v + (kt + b_r) * n_v8 + (n0 >> 3u) + b_c8]);
        }
        workgroupBarrier();

        let ar0 = ty * 4u;
        let bc0 = tx * 4u;
        for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
            let bvec = vec4<f32>(
                f32(smem_b[kk * 64u + bc0 + 0u]),
                f32(smem_b[kk * 64u + bc0 + 1u]),
                f32(smem_b[kk * 64u + bc0 + 2u]),
                f32(smem_b[kk * 64u + bc0 + 3u]),
            );
            acc0 = fma(vec4<f32>(f32(smem_a[(ar0 + 0u) * 16u + kk])), bvec, acc0);
            acc1 = fma(vec4<f32>(f32(smem_a[(ar0 + 1u) * 16u + kk])), bvec, acc1);
            acc2 = fma(vec4<f32>(f32(smem_a[(ar0 + 2u) * 16u + kk])), bvec, acc2);
            acc3 = fma(vec4<f32>(f32(smem_a[(ar0 + 3u) * 16u + kk])), bvec, acc3);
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
fn gemm_f16_act(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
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
    let lr0 = lid.y * 4u;
    let lc0 = lid.x * 4u;
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
        let dst = (lr0 + r) * 64u + lc0;
        smem_out[dst + 0u] = f16(rows[r].x);
        smem_out[dst + 1u] = f16(rows[r].y);
        smem_out[dst + 2u] = f16(rows[r].z);
        smem_out[dst + 3u] = f16(rows[r].w);
    }
    workgroupBarrier();

    let tid = lid.y * 16u + lid.x;
    let n_v8 = params.n_dim >> 3u;
    let m0 = wg.y * 64u;
    let n0 = wg.x * 64u;
    for (var p: u32 = tid; p < 512u; p = p + 256u) {
        let r = p >> 3u;
        let c8 = p & 7u;
        let gm = m0 + r;
        if (gm < params.m_pad) {
            let s = r * 64u + c8 * 8u;
            act_v8[params.c_off_v + gm * n_v8 + (n0 >> 3u) + c8] = vec4<u32>(
                pack2x16float(vec2<f32>(f32(smem_out[s + 0u]), f32(smem_out[s + 1u]))),
                pack2x16float(vec2<f32>(f32(smem_out[s + 2u]), f32(smem_out[s + 3u]))),
                pack2x16float(vec2<f32>(f32(smem_out[s + 4u]), f32(smem_out[s + 5u]))),
                pack2x16float(vec2<f32>(f32(smem_out[s + 6u]), f32(smem_out[s + 7u]))),
            );
        }
    }
}

@compute @workgroup_size(16, 16, 1)
fn gemm_f16_res(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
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
