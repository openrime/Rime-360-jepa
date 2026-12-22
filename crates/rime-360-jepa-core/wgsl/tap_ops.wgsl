// Portable WGSL compute ops for the 4-layer intermediate tap Shim of 360-JEPA / DINOv3 ViTs.
// Mirrors jepa360-core's exact math (eps=1e-5, 2D axial RoPE on patches only, tiled SDPA)
// and adds `tap_final_norm` to snapshot any layer [1..=L] into [K, D, 16, 32] without mutating hidden_f32.

struct OpsParams {
    d_model: u32,
    n_tokens: u32,
    m_pad: u32,
    n_heads: u32,
    off_a: u32,
    off_b: u32,
    off_c: u32,
    use_f16: u32,
    mode: u32,
    n_prefix: u32,
    tap_slot: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> op: OpsParams;
@group(0) @binding(1) var<storage, read_write> act_buf: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> vec_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> hidden_f32: array<f32>;
@group(0) @binding(4) var<storage, read_write> qkv_f32: array<f32>;
@group(0) @binding(5) var<storage, read> pixel_in: array<f32>;
@group(0) @binding(6) var<storage, read_write> tap_out: array<f32>;

@compute @workgroup_size(64)
fn init_prefix_and_zero(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = op.m_pad * op.d_model;
    if (idx >= total) {
        return;
    }
    let tok = idx / op.d_model;
    let d = idx % op.d_model;
    if (tok < op.n_prefix) {
        hidden_f32[idx] = vec_buf[op.off_a + tok * op.d_model + d];
    } else if (tok >= op.n_tokens) {
        hidden_f32[idx] = 0.0;
    }
}

var<workgroup> pe_px: array<f32, 768>;

@compute @workgroup_size(256)
fn patch_embed(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let p = wg.y;
    if (p >= 512u) {
        return;
    }
    let ph = p / 32u;
    let pw = p % 32u;
    let y0 = ph * 16u;
    let x0 = pw * 16u;

    for (var k: u32 = tid; k < 768u; k = k + 256u) {
        let c = k >> 8u;
        let rem = k & 255u;
        let ky = rem >> 4u;
        let kx = rem & 15u;
        pe_px[k] = pixel_in[(c * 256u + (y0 + ky)) * 512u + (x0 + kx)];
    }
    workgroupBarrier();

    for (var d: u32 = tid; d < op.d_model; d = d + 256u) {
        var acc: f32 = vec_buf[op.off_b + d];
        for (var k: u32 = 0u; k < 768u; k = k + 1u) {
            acc = fma(pe_px[k], vec_buf[op.off_a + k * op.d_model + d], acc);
        }
        hidden_f32[(op.n_prefix + p) * op.d_model + d] = acc;
    }
}

var<workgroup> ln_red: array<f32, 256>;
var<workgroup> ln_vals: array<f32, 1024>;

@compute @workgroup_size(256)
fn layernorm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m = wg.x;
    let tid = lid.x;
    let d_model = op.d_model;

    if (m >= op.n_tokens) {
        if (op.mode == 0u && m < op.m_pad) {
            if (op.use_f16 != 0u) {
                let n_v8 = d_model >> 3u;
                for (var i: u32 = tid; i < n_v8; i = i + 256u) {
                    act_buf[op.off_c + m * n_v8 + i] = vec4<u32>(0u);
                }
            } else {
                let n_v4 = d_model >> 2u;
                for (var i: u32 = tid; i < n_v4; i = i + 256u) {
                    act_buf[op.off_c + m * n_v4 + i] = vec4<u32>(0u);
                }
            }
        }
        return;
    }

    let row_base = m * d_model;
    var s: f32 = 0.0;
    for (var d: u32 = tid; d < d_model; d = d + 256u) {
        s = s + hidden_f32[row_base + d];
    }
    ln_red[tid] = s;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            ln_red[tid] = ln_red[tid] + ln_red[tid + stride];
        }
        workgroupBarrier();
    }
    let mean = ln_red[0] / f32(d_model);
    workgroupBarrier();

    var vsq: f32 = 0.0;
    for (var d: u32 = tid; d < d_model; d = d + 256u) {
        let diff = hidden_f32[row_base + d] - mean;
        vsq = fma(diff, diff, vsq);
    }
    ln_red[tid] = vsq;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            ln_red[tid] = ln_red[tid] + ln_red[tid + stride];
        }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(ln_red[0] / f32(d_model) + 1.0e-5);

    for (var d: u32 = tid; d < d_model; d = d + 256u) {
        let norm_x = (hidden_f32[row_base + d] - mean) * inv_std;
        let out_val = fma(norm_x, vec_buf[op.off_a + d], vec_buf[op.off_b + d]);
        if (op.mode == 1u) {
            hidden_f32[row_base + d] = out_val;
        } else {
            ln_vals[d] = out_val;
        }
    }

    if (op.mode == 1u) {
        return;
    }
    workgroupBarrier();

    if (op.use_f16 != 0u) {
        let n_v8 = d_model >> 3u;
        for (var i: u32 = tid; i < n_v8; i = i + 256u) {
            let b = i * 8u;
            act_buf[op.off_c + m * n_v8 + i] = vec4<u32>(
                pack2x16float(vec2<f32>(ln_vals[b + 0u], ln_vals[b + 1u])),
                pack2x16float(vec2<f32>(ln_vals[b + 2u], ln_vals[b + 3u])),
                pack2x16float(vec2<f32>(ln_vals[b + 4u], ln_vals[b + 5u])),
                pack2x16float(vec2<f32>(ln_vals[b + 6u], ln_vals[b + 7u])),
            );
        }
    } else {
        let n_v4 = d_model >> 2u;
        for (var i: u32 = tid; i < n_v4; i = i + 256u) {
            let b = i * 4u;
            act_buf[op.off_c + m * n_v4 + i] = vec4<u32>(
                bitcast<u32>(ln_vals[b + 0u]),
                bitcast<u32>(ln_vals[b + 1u]),
                bitcast<u32>(ln_vals[b + 2u]),
                bitcast<u32>(ln_vals[b + 3u]),
            );
        }
    }
}

/// Snapshots patch tokens `5..517` through `final_norm` into `tap_out` in `[slot, D, 512]` CHW order
/// without mutating `hidden_f32` so subsequent transformer layers proceed untouched.
@compute @workgroup_size(256)
fn tap_final_norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let p = wg.x;
    if (p >= 512u) {
        return;
    }
    let tid = lid.x;
    let d_model = op.d_model;
    let m = op.n_prefix + p;
    let row_base = m * d_model;

    var s: f32 = 0.0;
    for (var d: u32 = tid; d < d_model; d = d + 256u) {
        s = s + hidden_f32[row_base + d];
    }
    ln_red[tid] = s;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            ln_red[tid] = ln_red[tid] + ln_red[tid + stride];
        }
        workgroupBarrier();
    }
    let mean = ln_red[0] / f32(d_model);
    workgroupBarrier();

    var vsq: f32 = 0.0;
    for (var d: u32 = tid; d < d_model; d = d + 256u) {
        let diff = hidden_f32[row_base + d] - mean;
        vsq = fma(diff, diff, vsq);
    }
    ln_red[tid] = vsq;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            ln_red[tid] = ln_red[tid] + ln_red[tid + stride];
        }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(ln_red[0] / f32(d_model) + 1.0e-5);
    let slot_base = op.tap_slot * d_model * 512u;
    for (var d: u32 = tid; d < d_model; d = d + 256u) {
        let norm_x = (hidden_f32[row_base + d] - mean) * inv_std;
        tap_out[slot_base + d * 512u + p] = fma(norm_x, vec_buf[op.off_a + d], vec_buf[op.off_b + d]);
    }
}

fn read_act_scalar(row: u32, col: u32, row_elems: u32) -> f32 {
    if (op.use_f16 != 0u) {
        let row_v8 = row_elems >> 3u;
        let v = act_buf[op.off_a + row * row_v8 + (col >> 3u)];
        let w_idx = (col & 7u) >> 1u;
        var word: u32 = v.x;
        if (w_idx == 1u) { word = v.y; }
        else if (w_idx == 2u) { word = v.z; }
        else if (w_idx == 3u) { word = v.w; }
        let pair = unpack2x16float(word);
        return select(pair.x, pair.y, (col & 1u) != 0u);
    } else {
        let row_v4 = row_elems >> 2u;
        let v = act_buf[op.off_a + row * row_v4 + (col >> 2u)];
        let lane = col & 3u;
        var word: u32 = v.x;
        if (lane == 1u) { word = v.y; }
        else if (lane == 2u) { word = v.z; }
        else if (lane == 3u) { word = v.w; }
        return bitcast<f32>(word);
    }
}

@compute @workgroup_size(32)
fn qkv_rope(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    let t = wg.y;
    let d0 = lid.x;
    let d1 = d0 + 32u;
    if (h >= op.n_heads || t >= op.n_tokens) {
        return;
    }

    let d_model = op.d_model;
    let row_elems = 3u * d_model;
    let h_off = h * 64u;

    let q0 = read_act_scalar(t, h_off + d0, row_elems);
    let q1 = read_act_scalar(t, h_off + d1, row_elems);
    let k0 = read_act_scalar(t, d_model + h_off + d0, row_elems);
    let k1 = read_act_scalar(t, d_model + h_off + d1, row_elems);
    let v0 = read_act_scalar(t, 2u * d_model + h_off + d0, row_elems);
    let v1 = read_act_scalar(t, 2u * d_model + h_off + d1, row_elems);

    var qr0: f32 = q0;
    var qr1: f32 = q1;
    var kr0: f32 = k0;
    var kr1: f32 = k1;

    if (t >= op.n_prefix) {
        let p = t - op.n_prefix;
        let cos_base = op.off_b + p * 64u;
        let sin_base = op.off_c + p * 64u;
        let c0 = vec_buf[cos_base + d0];
        let c1 = vec_buf[cos_base + d1];
        let s0 = vec_buf[sin_base + d0];
        let s1 = vec_buf[sin_base + d1];
        qr0 = q0 * c0 - q1 * s0;
        qr1 = q1 * c1 + q0 * s1;
        kr0 = k0 * c0 - k1 * s0;
        kr1 = k1 * c1 + k0 * s1;
    }

    let plane_stride = op.n_heads * op.n_tokens * 64u;
    let tok_base = (h * op.n_tokens + t) * 64u;
    qkv_f32[0u * plane_stride + tok_base + d0] = qr0;
    qkv_f32[0u * plane_stride + tok_base + d1] = qr1;
    qkv_f32[1u * plane_stride + tok_base + d0] = kr0;
    qkv_f32[1u * plane_stride + tok_base + d1] = kr1;
    qkv_f32[2u * plane_stride + tok_base + d0] = v0;
    qkv_f32[2u * plane_stride + tok_base + d1] = v1;
}

var<workgroup> sdpa_k: array<vec4<f32>, 256>;
var<workgroup> sdpa_v: array<vec4<f32>, 256>;
var<workgroup> sdpa_part: array<f32, 1024>;

@compute @workgroup_size(64)
fn sdpa(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let q_block = wg.x;
    let h = wg.y;
    if (h >= op.n_heads) {
        return;
    }

    let n_tok = op.n_tokens;
    let d_model = op.d_model;
    let plane_stride = op.n_heads * n_tok * 64u;
    let head_base = h * n_tok * 64u;

    let q_local = tid >> 2u;
    let q_grp = tid & 3u;
    let d_start = q_grp * 16u;
    let d_v4 = q_grp * 4u;
    let q_idx = q_block * 16u + q_local;
    let q_valid = q_idx < n_tok;

    var q0 = vec4<f32>(0.0);
    var q1 = vec4<f32>(0.0);
    var q2 = vec4<f32>(0.0);
    var q3 = vec4<f32>(0.0);
    if (q_valid) {
        let qb = head_base + q_idx * 64u + d_start;
        q0 = vec4<f32>(qkv_f32[qb + 0u], qkv_f32[qb + 1u], qkv_f32[qb + 2u], qkv_f32[qb + 3u]);
        q1 = vec4<f32>(qkv_f32[qb + 4u], qkv_f32[qb + 5u], qkv_f32[qb + 6u], qkv_f32[qb + 7u]);
        q2 = vec4<f32>(qkv_f32[qb + 8u], qkv_f32[qb + 9u], qkv_f32[qb + 10u], qkv_f32[qb + 11u]);
        q3 = vec4<f32>(qkv_f32[qb + 12u], qkv_f32[qb + 13u], qkv_f32[qb + 14u], qkv_f32[qb + 15u]);
    }

    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    var m_i: f32 = -1.0e30;
    var l_i: f32 = 0.0;
    let scale: f32 = 0.125;

    let k_plane = 1u * plane_stride + head_base;
    let v_plane = 2u * plane_stride + head_base;

    for (var k0: u32 = 0u; k0 < n_tok; k0 = k0 + 16u) {
        for (var elem: u32 = tid; elem < 256u; elem = elem + 64u) {
            let kr = elem >> 4u;
            let kd4 = elem & 15u;
            let kg = k0 + kr;
            if (kg < n_tok) {
                let kb = k_plane + kg * 64u + kd4 * 4u;
                let vb = v_plane + kg * 64u + kd4 * 4u;
                sdpa_k[elem] = vec4<f32>(qkv_f32[kb + 0u], qkv_f32[kb + 1u], qkv_f32[kb + 2u], qkv_f32[kb + 3u]);
                sdpa_v[elem] = vec4<f32>(qkv_f32[vb + 0u], qkv_f32[vb + 1u], qkv_f32[vb + 2u], qkv_f32[vb + 3u]);
            } else {
                sdpa_k[elem] = vec4<f32>(0.0);
                sdpa_v[elem] = vec4<f32>(0.0);
            }
        }
        workgroupBarrier();

        for (var kr: u32 = 0u; kr < 16u; kr = kr + 1u) {
            let kb = kr * 16u + d_v4;
            let psum = dot(q0, sdpa_k[kb + 0u])
                     + dot(q1, sdpa_k[kb + 1u])
                     + dot(q2, sdpa_k[kb + 2u])
                     + dot(q3, sdpa_k[kb + 3u]);
            sdpa_part[(q_local * 16u + kr) * 4u + q_grp] = psum;
        }
        workgroupBarrier();

        if (q_valid) {
            let k_lim = min(16u, n_tok - k0);
            for (var kr: u32 = 0u; kr < k_lim; kr = kr + 1u) {
                let pb = (q_local * 16u + kr) * 4u;
                let score = (sdpa_part[pb + 0u] + sdpa_part[pb + 1u] + sdpa_part[pb + 2u] + sdpa_part[pb + 3u]) * scale;
                let m_new = max(m_i, score);
                let alpha = exp(m_i - m_new);
                let p = exp(score - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;
                let vb = kr * 16u + d_v4;
                a0 = fma(vec4<f32>(p), sdpa_v[vb + 0u], a0 * alpha);
                a1 = fma(vec4<f32>(p), sdpa_v[vb + 1u], a1 * alpha);
                a2 = fma(vec4<f32>(p), sdpa_v[vb + 2u], a2 * alpha);
                a3 = fma(vec4<f32>(p), sdpa_v[vb + 3u], a3 * alpha);
            }
        }
        workgroupBarrier();
    }

    let inv_l = select(0.0, 1.0 / l_i, q_valid && l_i > 0.0);
    let out_b = q_local * 16u + d_v4;
    sdpa_k[out_b + 0u] = a0 * inv_l;
    sdpa_k[out_b + 1u] = a1 * inv_l;
    sdpa_k[out_b + 2u] = a2 * inv_l;
    sdpa_k[out_b + 3u] = a3 * inv_l;
    workgroupBarrier();

    if (op.use_f16 != 0u) {
        let d_v8 = d_model >> 3u;
        let h_v8 = h * 8u;
        for (var idx: u32 = tid; idx < 128u; idx = idx + 64u) {
            let r = idx >> 3u;
            let c8 = idx & 7u;
            let gm = q_block * 16u + r;
            if (gm < op.m_pad) {
                let s = r * 16u + c8 * 2u;
                var packed = vec4<u32>(0u);
                if (gm < n_tok) {
                    let v0 = sdpa_k[s + 0u];
                    let v1 = sdpa_k[s + 1u];
                    packed = vec4<u32>(
                        pack2x16float(v0.xy),
                        pack2x16float(v0.zw),
                        pack2x16float(v1.xy),
                        pack2x16float(v1.zw),
                    );
                }
                act_buf[op.off_c + gm * d_v8 + h_v8 + c8] = packed;
            }
        }
    } else {
        let d_v4_row = d_model >> 2u;
        let h_v4 = h * 16u;
        for (var idx: u32 = tid; idx < 256u; idx = idx + 64u) {
            let r = idx >> 4u;
            let c4 = idx & 15u;
            let gm = q_block * 16u + r;
            if (gm < op.m_pad) {
                var packed = vec4<u32>(0u);
                if (gm < n_tok) {
                    let v = sdpa_k[r * 16u + c4];
                    packed = vec4<u32>(
                        bitcast<u32>(v.x),
                        bitcast<u32>(v.y),
                        bitcast<u32>(v.z),
                        bitcast<u32>(v.w),
                    );
                }
                act_buf[op.off_c + gm * d_v4_row + h_v4 + c4] = packed;
            }
        }
    }
}
