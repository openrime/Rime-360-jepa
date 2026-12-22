//! Stage 1: Direct Stitch (102+12 float calibration buffer) -> Neutral 2:1 ERP Intermediate Tap.
//!
//! Provides both a `wgpu` GPU render pipeline (`DirectStitchGpu`) for 60fps real-time stitching
//! and an exact pure-Rust CPU reference stitcher (`stitch_erp_cpu`) for headless CLI & unit tests.

use std::f32::consts::PI;

use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::calibration::DirectCalibration;
use crate::media::DecodedSourceFrame;

/// Standard ImageNet normalization used by DINOv3 / 360-JEPA planar ViT encoders.
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Neutral 2:1 Equirectangular RGB8 image (row-major `height × width × 3`).
#[derive(Clone, Debug)]
pub struct ErpImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl ErpImage {
    pub fn new(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self> {
        ensure!(
            width > 0 && height > 0 && rgb.len() == (width as usize) * (height as usize) * 3,
            "invalid ERP RGB8 buffer for {width}x{height}"
        );
        Ok(Self { width, height, rgb })
    }

    /// Converts RGB8 ERP into an RGBA8 buffer suitable for `wgpu::TextureFormat::Rgba8Unorm`.
    pub fn to_rgba8(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity((self.width as usize) * (self.height as usize) * 4);
        for px in self.rgb.as_chunks::<3>().0 {
            out.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        out
    }

    /// Resizes using bilinear interpolation with periodic horizontal wrap (longitude) and clamped latitude.
    pub fn resize_erp(&self, dst_w: u32, dst_h: u32) -> Self {
        if self.width == dst_w && self.height == dst_h {
            return self.clone();
        }
        let sw = self.width as usize;
        let sh = self.height as usize;
        let dw = dst_w as usize;
        let dh = dst_h as usize;
        let mut out = vec![0u8; dw * dh * 3];
        for y in 0..dh {
            let fy = ((y as f32 + 0.5) * (sh as f32 / dh as f32) - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;
            for x in 0..dw {
                let fx = (x as f32 + 0.5) * (sw as f32 / dw as f32) - 0.5;
                let x0_i = fx.floor() as isize;
                let wx = fx - x0_i as f32;
                let x0 = x0_i.rem_euclid(sw as isize) as usize;
                let x1 = (x0 + 1) % sw;
                let dst = (y * dw + x) * 3;
                for c in 0..3 {
                    let p00 = self.rgb[(y0 * sw + x0) * 3 + c] as f32;
                    let p01 = self.rgb[(y0 * sw + x1) * 3 + c] as f32;
                    let p10 = self.rgb[(y1 * sw + x0) * 3 + c] as f32;
                    let p11 = self.rgb[(y1 * sw + x1) * 3 + c] as f32;
                    let v = (1.0 - wy) * ((1.0 - wx) * p00 + wx * p01)
                        + wy * ((1.0 - wx) * p10 + wx * p11);
                    out[dst + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Self {
            width: dst_w,
            height: dst_h,
            rgb: out,
        }
    }

    /// Downsamples to `256 × 512` and packs `[3, 256, 512]` CHW `f32` normalized for `jepa360-vk`.
    pub fn to_jepa_chw_f32(&self) -> Vec<f32> {
        let erp = self.resize_erp(512, 256);
        let hw = 256 * 512;
        let mut out = vec![0.0f32; 3 * hw];
        for i in 0..hw {
            for c in 0..3 {
                let v = erp.rgb[i * 3 + c] as f32 / 255.0;
                out[c * hw + i] = (v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
        out
    }

    /// Converts unnormalized `[3, H, W]` RGB `[0, 1]` CHW tensor back to `ErpImage`.
    pub fn from_rgb01_chw(chw: &[f32], width: u32, height: u32) -> Result<Self> {
        let hw = width as usize * height as usize;
        ensure!(chw.len() == 3 * hw, "CHW length mismatch");
        let mut rgb = vec![0u8; hw * 3];
        for i in 0..hw {
            for c in 0..3 {
                rgb[i * 3 + c] = (chw[c * hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        Ok(Self { width, height, rgb })
    }

    /// Samples the RGB8 pixel at normalized ERP UV `(u, v) in [0, 1]^2`.
    pub fn sample_uv(&self, u: f64, v: f64) -> [u8; 3] {
        let x =
            ((u.rem_euclid(1.0) * self.width as f64).floor() as usize).min(self.width as usize - 1);
        let y = ((v.clamp(0.0, 0.999999) * self.height as f64).floor() as usize)
            .min(self.height as usize - 1);
        let idx = (y * self.width as usize + x) * 3;
        [self.rgb[idx], self.rgb[idx + 1], self.rgb[idx + 2]]
    }
}

/// Parameters controlling Stage-1 Direct Stitch into Neutral 2:1 ERP.
#[derive(Clone, Copy, Debug)]
pub struct StitchParams {
    pub seam_width: f32,
    pub swap_eyes: bool,
    pub stabilization_quat: Option<[f64; 4]>,
    pub packed_side_by_side: bool,
}

impl Default for StitchParams {
    fn default() -> Self {
        Self {
            seam_width: 0.07,
            swap_eyes: false,
            stabilization_quat: None,
            packed_side_by_side: false,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct StitchUniformsGpu {
    stab_quat: [f32; 4],
    has_stab: u32,
    packed_sbs: u32,
    swap_eyes: u32,
    _pad: u32,
}

/// WGSL Stage-1 Direct Stitch shader emitting a canonical Neutral 2:1 ERP Intermediate Tap.
pub const DIRECT_STITCH_WGSL: &str = r#"
const PI: f32 = 3.141592653589793;

struct StitchUniforms {
    stab_quat: vec4<f32>,
    has_stab: u32,
    packed_sbs: u32,
    swap_eyes: u32,
    _pad: u32,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

struct Lens {
    fx: f32, fy: f32, cx: f32, cy: f32, xi: f32, alpha: f32,
    k1: f32, k2: f32, k3: f32, k4: f32, k5: f32,
    k6: f32, k7: f32, k8: f32, k9: f32, p1: f32, p2: f32,
}

struct LensProjection {
    uv: vec2<f32>,
    valid: bool,
    optical_z: f32,
}

@group(0) @binding(0) var primary_tex: texture_2d<f32>;
@group(0) @binding(1) var secondary_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<uniform> u: StitchUniforms;
@group(0) @binding(4) var<storage, read> calibration: array<f32>;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0),
    );
    var out: VertexOutput;
    let p = pos[vid];
    out.position = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn read_mat3(offset: u32) -> mat3x3<f32> {
    return mat3x3<f32>(
        vec3<f32>(calibration[offset], calibration[offset + 1u], calibration[offset + 2u]),
        vec3<f32>(calibration[offset + 3u], calibration[offset + 4u], calibration[offset + 5u]),
        vec3<f32>(calibration[offset + 6u], calibration[offset + 7u], calibration[offset + 8u]),
    );
}

fn read_lens(offset: u32) -> Lens {
    return Lens(
        calibration[offset], calibration[offset + 1u], calibration[offset + 2u],
        calibration[offset + 3u], calibration[offset + 4u], calibration[offset + 5u],
        calibration[offset + 6u], calibration[offset + 7u], calibration[offset + 8u],
        calibration[offset + 9u], calibration[offset + 10u], calibration[offset + 11u],
        calibration[offset + 12u], calibration[offset + 13u], calibration[offset + 14u],
        calibration[offset + 15u], calibration[offset + 16u],
    );
}

fn quat_rotate(v: vec3<f32>, q: vec4<f32>) -> vec3<f32> {
    let qv = vec3<f32>(q.y, q.z, q.w);
    let t = 2.0 * cross(qv, v);
    return v + q.x * t + cross(qv, t);
}

fn distort_lens(xy: vec2<f32>, lens: Lens) -> vec2<f32> {
    let r2 = dot(xy, xy);
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let r8 = r4 * r4;
    let r10 = r8 * r2;
    let radial = 1.0 + lens.k1 * r2 + lens.k2 * r4 + lens.k3 * r6 + lens.k4 * r8 + lens.k5 * r10;
    if (u32(calibration[0]) == 6u) {
        let offset = u32(lens.alpha);
        let a = lens.p2 + calibration[offset] * r2;
        let b = lens.p1 + calibration[offset + 1u] * r2;
        let prism = vec2<f32>(calibration[offset + 2u], calibration[offset + 3u]) * r2
                  + vec2<f32>(calibration[offset + 4u], calibration[offset + 5u]) * r4;
        return xy * radial
             + vec2<f32>(a, b) * (vec2<f32>(r2) + 2.0 * xy * xy)
             + vec2<f32>(b, a) * (2.0 * xy.x * xy.y)
             + prism;
    }
    return vec2<f32>(
        xy.x * radial + 2.0 * lens.p1 * xy.x * xy.y + lens.p2 * (r2 + 2.0 * xy.x * xy.x),
        xy.y * radial + lens.p1 * (r2 + 2.0 * xy.y * xy.y) + 2.0 * lens.p2 * xy.x * xy.y,
    );
}

fn project_fisheye(dir_camera: vec3<f32>, lens: Lens, crop_radius: f32, mei: bool) -> LensProjection {
    let radial_xy = length(dir_camera.xy);
    var xy: vec2<f32>;
    if (mei) {
        let denom = dir_camera.z + lens.xi * length(dir_camera);
        if (denom <= 0.0) { return LensProjection(vec2<f32>(0.0), false, dir_camera.z); }
        xy = dir_camera.xy / denom;
    } else {
        let theta = acos(clamp(dir_camera.z, -1.0, 1.0));
        xy = select(vec2<f32>(0.0), dir_camera.xy * (theta / radial_xy), radial_xy > 0.000001);
    }
    let distorted = distort_lens(xy, lens);
    let uv = vec2<f32>(lens.cx + lens.fx * distorted.x, lens.cy + lens.fy * distorted.y);
    let in_bounds = all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
    let centered = uv - vec2<f32>(lens.cx, lens.cy);
    let in_crop = crop_radius <= 0.0 || dot(centered, centered) <= crop_radius * crop_radius;
    return LensProjection(uv, in_bounds && in_crop, dir_camera.z);
}

fn project_double_sphere(dir_camera: vec3<f32>, lens: Lens) -> LensProjection {
    let k = lens.xi + dir_camera.z;
    let d2 = sqrt(dir_camera.x * dir_camera.x + dir_camera.y * dir_camera.y + k * k);
    let denom = lens.alpha * d2 + (1.0 - lens.alpha) * k;
    if (denom <= 0.0) { return LensProjection(vec2<f32>(0.0), false, dir_camera.z); }
    let uv = vec2<f32>(
        lens.cx + lens.fx * (dir_camera.x / denom),
        lens.cy + lens.fy * (dir_camera.y / denom),
    );
    let valid = all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
    return LensProjection(uv, valid, dir_camera.z);
}

fn project_camera(dir_world: vec3<f32>, primary: bool) -> LensProjection {
    let lens_model = u32(calibration[0]);
    let matrix_offset = select(47u, 38u, primary);
    let lens_offset = select(21u, 4u, primary);
    let crop = select(calibration[3], calibration[2], primary);
    let camera_dir = read_mat3(matrix_offset) * dir_world;
    let lens = read_lens(lens_offset);
    if (lens_model == 2u) { return project_double_sphere(camera_dir, lens); }
    return project_fisheye(camera_dir, lens, crop, lens_model == 3u || lens_model == 6u);
}

fn sample_eye(uv: vec2<f32>, primary_eye: bool) -> vec3<f32> {
    let use_primary = primary_eye != (u.swap_eyes != 0u);
    if (u.packed_sbs != 0u) {
        let sbs_uv = vec2<f32>(select(0.5 + uv.x * 0.5, uv.x * 0.5, use_primary), uv.y);
        return textureSampleLevel(primary_tex, linear_sampler, sbs_uv, 0.0).rgb;
    }
    if (use_primary) {
        return textureSampleLevel(primary_tex, linear_sampler, uv, 0.0).rgb;
    }
    return textureSampleLevel(secondary_tex, linear_sampler, uv, 0.0).rgb;
}

@fragment
fn fs_direct_stitch(input: VertexOutput) -> @location(0) vec4<f32> {
    let lon = (input.uv.x - 0.5) * 2.0 * PI;
    let lat = (input.uv.y - 0.5) * PI;
    let dir_out = vec3<f32>(sin(lon) * cos(lat), sin(lat), cos(lon) * cos(lat));

    let has_stab = u.has_stab != 0u;
    var dir = read_mat3(56u) * dir_out;
    // Neutral ERP preserves pan_direction flip for DoubleSphere basis consistency.
    if (calibration[101] < 0.0) {
        dir = vec3<f32>(-dir.x, dir.y, -dir.z);
    }
    dir = read_mat3(select(83u, 65u, has_stab)) * dir;
    if (has_stab) {
        let q = u.stab_quat;
        dir = quat_rotate(dir, vec4<f32>(q.x, -q.y, -q.z, -q.w));
    }
    let dir_world = read_mat3(select(92u, 74u, has_stab)) * dir;

    if (u32(calibration[0]) == 0u) {
        let out_lon = atan2(dir_world.x, dir_world.z);
        let out_lat = asin(clamp(dir_world.y, -1.0, 1.0));
        let uv = vec2<f32>(fract(out_lon / (2.0 * PI) + 0.5), clamp(0.5 + out_lat / PI, 0.0, 1.0));
        return vec4<f32>(textureSampleLevel(primary_tex, linear_sampler, uv, 0.0).rgb, 1.0);
    }

    let primary = project_camera(dir_world, true);
    let secondary = project_camera(dir_world, false);
    var color = vec3<f32>(0.0);
    if (primary.valid && secondary.valid) {
        let seam_distance = primary.optical_z - secondary.optical_z;
        let primary_weight = smoothstep(-calibration[1], calibration[1], seam_distance);
        let a = sample_eye(primary.uv, true);
        let b = sample_eye(secondary.uv, false);
        color = mix(b, a, primary_weight);
    } else if (primary.valid) {
        color = sample_eye(primary.uv, true);
    } else if (secondary.valid) {
        color = sample_eye(secondary.uv, false);
    }
    return vec4<f32>(color, 1.0);
}
"#;

/// GPU Stage-1 Direct Stitch pipeline emitting Neutral 2:1 ERP textures.
pub struct DirectStitchGpu {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

impl DirectStitchGpu {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rime-direct-stitch-wgsl"),
            source: wgpu::ShaderSource::Wgsl(DIRECT_STITCH_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rime-direct-stitch-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rime-direct-stitch-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rime-direct-stitch-pipeline"),
            layout: Some(&pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_direct_stitch"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rime-direct-stitch-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            bgl,
            pipeline,
            sampler,
        }
    }

    /// Encodes a Stage-1 Direct Stitch pass rendering `primary_view` (+ `secondary_view`) into `target_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_pass(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        primary_view: &wgpu::TextureView,
        secondary_view: &wgpu::TextureView,
        packed_calibration: &[f32],
        params: StitchParams,
        target_view: &wgpu::TextureView,
    ) {
        let q = params.stabilization_quat.unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let uniform = StitchUniformsGpu {
            stab_quat: [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32],
            has_stab: u32::from(params.stabilization_quat.is_some()),
            packed_sbs: u32::from(params.packed_side_by_side),
            swap_eyes: u32::from(params.swap_eyes),
            _pad: 0,
        };
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stitch-uniform"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let c_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stitch-calib"),
            contents: bytemuck::cast_slice(packed_calibration),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stitch-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(primary_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(secondary_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: c_buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("stage1-direct-stitch"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Uploads an RGB8 slice into a new `Rgba8Unorm` GPU texture.
pub fn upload_rgb8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgb: &[u8],
    label: &str,
) -> wgpu::Texture {
    let mut rgba = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for px in rgb.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    upload_rgba8_texture(device, queue, width, height, &rgba, label)
}

pub fn upload_rgba8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgba: &[u8],
    label: &str,
) -> wgpu::Texture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    tex
}

// ── CPU Reference Direct Stitcher (exact parity with DIRECT_STITCH_WGSL) ───

fn cpu_read_mat3(cal: &[f32], off: usize) -> [[f32; 3]; 3] {
    [
        [cal[off], cal[off + 1], cal[off + 2]],
        [cal[off + 3], cal[off + 4], cal[off + 5]],
        [cal[off + 6], cal[off + 7], cal[off + 8]],
    ]
}

fn cpu_mat3_mul_vec(col_mat: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        col_mat[0][0] * v[0] + col_mat[1][0] * v[1] + col_mat[2][0] * v[2],
        col_mat[0][1] * v[0] + col_mat[1][1] * v[1] + col_mat[2][1] * v[2],
        col_mat[0][2] * v[0] + col_mat[1][2] * v[1] + col_mat[2][2] * v[2],
    ]
}

fn cpu_quat_rotate(v: [f32; 3], q: [f32; 4]) -> [f32; 3] {
    let qv = [q[1], q[2], q[3]];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let t = cross(qv, v).map(|c| 2.0 * c);
    let ct = cross(qv, t);
    [
        v[0] + q[0] * t[0] + ct[0],
        v[1] + q[0] * t[1] + ct[1],
        v[2] + q[0] * t[2] + ct[2],
    ]
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-7)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn sample_rgb_bilinear(rgb: &[u8], w: u32, h: u32, u: f32, v: f32) -> [f32; 3] {
    let fx = (u.clamp(0.0, 1.0) * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v.clamp(0.0, 1.0) * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w as usize - 1);
    let y1 = (y0 + 1).min(h as usize - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;
    let sw = w as usize;
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let p00 = rgb[(y0 * sw + x0) * 3 + c] as f32;
        let p01 = rgb[(y0 * sw + x1) * 3 + c] as f32;
        let p10 = rgb[(y1 * sw + x0) * 3 + c] as f32;
        let p11 = rgb[(y1 * sw + x1) * 3 + c] as f32;
        out[c] = (1.0 - wy) * ((1.0 - wx) * p00 + wx * p01) + wy * ((1.0 - wx) * p10 + wx * p11);
    }
    out
}

fn cpu_project_camera(cal: &[f32], dir_world: [f32; 3], primary: bool) -> ([f32; 2], bool, f32) {
    let lens_model = cal[0] as u32;
    let mat_off = if primary { 38 } else { 47 };
    let lo = if primary { 4 } else { 21 };
    let crop = if primary { cal[2] } else { cal[3] };
    let d = cpu_mat3_mul_vec(&cpu_read_mat3(cal, mat_off), dir_world);
    let (fx, fy, cx, cy, xi, alpha) = (
        cal[lo],
        cal[lo + 1],
        cal[lo + 2],
        cal[lo + 3],
        cal[lo + 4],
        cal[lo + 5],
    );
    if lens_model == 2 {
        let k = xi + d[2];
        let d2 = (d[0] * d[0] + d[1] * d[1] + k * k).sqrt();
        let denom = alpha * d2 + (1.0 - alpha) * k;
        if denom <= 0.0 {
            return ([0.0, 0.0], false, d[2]);
        }
        let u = cx + fx * (d[0] / denom);
        let v = cy + fy * (d[1] / denom);
        return (
            [u, v],
            (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v),
            d[2],
        );
    }
    let mei = lens_model == 3 || lens_model == 6;
    let xy = if mei {
        let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let denom = d[2] + xi * norm;
        if denom <= 0.0 {
            return ([0.0, 0.0], false, d[2]);
        }
        [d[0] / denom, d[1] / denom]
    } else {
        let rxy = d[0].hypot(d[1]);
        let theta = d[2].clamp(-1.0, 1.0).acos();
        if rxy > 1e-6 {
            [d[0] * (theta / rxy), d[1] * (theta / rxy)]
        } else {
            [0.0, 0.0]
        }
    };
    let r2 = xy[0] * xy[0] + xy[1] * xy[1];
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let r8 = r4 * r4;
    let r10 = r8 * r2;
    let (k1, k2, k3, k4, k5) = (
        cal[lo + 6],
        cal[lo + 7],
        cal[lo + 8],
        cal[lo + 9],
        cal[lo + 10],
    );
    let (p1, p2) = (cal[lo + 15], cal[lo + 16]);
    let radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6 + k4 * r8 + k5 * r10;
    let dist = if lens_model == 6 {
        let off = alpha as usize;
        let a = p2 + cal[off] * r2;
        let b = p1 + cal[off + 1] * r2;
        let prism_x = cal[off + 2] * r2 + cal[off + 4] * r4;
        let prism_y = cal[off + 3] * r2 + cal[off + 5] * r4;
        [
            xy[0] * radial + a * (r2 + 2.0 * xy[0] * xy[0]) + b * (2.0 * xy[0] * xy[1]) + prism_x,
            xy[1] * radial + b * (r2 + 2.0 * xy[1] * xy[1]) + a * (2.0 * xy[0] * xy[1]) + prism_y,
        ]
    } else {
        [
            xy[0] * radial + 2.0 * p1 * xy[0] * xy[1] + p2 * (r2 + 2.0 * xy[0] * xy[0]),
            xy[1] * radial + p1 * (r2 + 2.0 * xy[1] * xy[1]) + 2.0 * p2 * xy[0] * xy[1],
        ]
    };
    let u = cx + fx * dist[0];
    let v = cy + fy * dist[1];
    let in_bounds = (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v);
    let dx = u - cx;
    let dy = v - cy;
    let in_crop = crop <= 0.0 || dx * dx + dy * dy <= crop * crop;
    ([u, v], in_bounds && in_crop, d[2])
}

/// CPU reference Stage-1 Direct Stitch producing a Neutral 2:1 ERP RGB8 image.
pub fn stitch_erp_cpu(
    frame: &DecodedSourceFrame,
    calibration: &DirectCalibration,
    params: StitchParams,
    out_w: u32,
    out_h: u32,
) -> Result<ErpImage> {
    ensure!(out_w > 0 && out_h > 0, "invalid ERP output dimensions");

    // Fast path for unstabilized equirectangular passthrough.
    if matches!(calibration, DirectCalibration::Equirectangular)
        && params.stabilization_quat.is_none()
    {
        let src = ErpImage::new(
            frame.primary_size[0],
            frame.primary_size[1],
            frame.primary_rgb.clone(),
        )?;
        return Ok(src.resize_erp(out_w, out_h));
    }

    let cal = calibration.pack_direct_storage(Some(params.seam_width))?;
    let has_stab = params.stabilization_quat.is_some();
    let stab_q = params.stabilization_quat.unwrap_or([1.0, 0.0, 0.0, 0.0]);
    let stab_inv = [
        stab_q[0] as f32,
        -stab_q[1] as f32,
        -stab_q[2] as f32,
        -stab_q[3] as f32,
    ];
    let pre_view = cpu_read_mat3(&cal, 56);
    let mid_mat = cpu_read_mat3(&cal, if has_stab { 65 } else { 83 });
    let post_mat = cpu_read_mat3(&cal, if has_stab { 74 } else { 92 });
    let pan_dir = cal[101];
    let lens_model = cal[0] as u32;
    let seam = cal[1];
    let packed_sbs = params.packed_side_by_side || frame.packed_side_by_side;

    let sec_rgb = frame.secondary_rgb.as_deref().unwrap_or(&frame.primary_rgb);
    let sec_size = frame.secondary_size.unwrap_or(frame.primary_size);

    let sample_eye = |uv: [f32; 2], primary_eye: bool| -> [f32; 3] {
        let use_primary = primary_eye != params.swap_eyes;
        if packed_sbs {
            let su = if use_primary {
                uv[0] * 0.5
            } else {
                0.5 + uv[0] * 0.5
            };
            sample_rgb_bilinear(
                &frame.primary_rgb,
                frame.primary_size[0],
                frame.primary_size[1],
                su,
                uv[1],
            )
        } else if use_primary {
            sample_rgb_bilinear(
                &frame.primary_rgb,
                frame.primary_size[0],
                frame.primary_size[1],
                uv[0],
                uv[1],
            )
        } else {
            sample_rgb_bilinear(sec_rgb, sec_size[0], sec_size[1], uv[0], uv[1])
        }
    };

    let mut out = vec![0u8; (out_w as usize) * (out_h as usize) * 3];
    for y in 0..out_h {
        let v = (y as f32 + 0.5) / out_h as f32;
        let lat = (v - 0.5) * PI;
        let (slat, clat) = lat.sin_cos();
        for x in 0..out_w {
            let u = (x as f32 + 0.5) / out_w as f32;
            let lon = (u - 0.5) * 2.0 * PI;
            let (slon, clon) = lon.sin_cos();
            let dir_out = [slon * clat, slat, clon * clat];
            let mut dir = cpu_mat3_mul_vec(&pre_view, dir_out);
            if pan_dir < 0.0 {
                dir = [-dir[0], dir[1], -dir[2]];
            }
            dir = cpu_mat3_mul_vec(&mid_mat, dir);
            if has_stab {
                dir = cpu_quat_rotate(dir, stab_inv);
            }
            let dir_world = cpu_mat3_mul_vec(&post_mat, dir);

            let rgb = if lens_model == 0 {
                let olon = dir_world[0].atan2(dir_world[2]);
                let olat = dir_world[1].clamp(-1.0, 1.0).asin();
                let su = (olon / (2.0 * PI) + 0.5).rem_euclid(1.0);
                let sv = (0.5 + olat / PI).clamp(0.0, 1.0);
                sample_rgb_bilinear(
                    &frame.primary_rgb,
                    frame.primary_size[0],
                    frame.primary_size[1],
                    su,
                    sv,
                )
            } else {
                let (p_uv, p_ok, p_z) = cpu_project_camera(&cal, dir_world, true);
                let (s_uv, s_ok, s_z) = cpu_project_camera(&cal, dir_world, false);
                if p_ok && s_ok {
                    let w_p = smoothstep(-seam, seam, p_z - s_z);
                    let a = sample_eye(p_uv, true);
                    let b = sample_eye(s_uv, false);
                    [
                        b[0] + (a[0] - b[0]) * w_p,
                        b[1] + (a[1] - b[1]) * w_p,
                        b[2] + (a[2] - b[2]) * w_p,
                    ]
                } else if p_ok {
                    sample_eye(p_uv, true)
                } else if s_ok {
                    sample_eye(s_uv, false)
                } else {
                    [0.0, 0.0, 0.0]
                }
            };
            let idx = (y as usize * out_w as usize + x as usize) * 3;
            out[idx] = rgb[0].round().clamp(0.0, 255.0) as u8;
            out[idx + 1] = rgb[1].round().clamp(0.0, 255.0) as u8;
            out[idx + 2] = rgb[2].round().clamp(0.0, 255.0) as u8;
        }
    }

    Ok(ErpImage {
        width: out_w,
        height: out_h,
        rgb: out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{LensProjectionModel, preset_calibration};

    #[test]
    fn cpu_direct_stitch_equidistant_and_sbs_produces_full_erp() -> Result<()> {
        let mut eye0 = vec![0u8; 64 * 64 * 3];
        let mut eye1 = vec![0u8; 64 * 64 * 3];
        for px in eye0.as_chunks_mut::<3>().0 {
            px.copy_from_slice(&[220, 40, 40]);
        }
        for px in eye1.as_chunks_mut::<3>().0 {
            px.copy_from_slice(&[40, 60, 220]);
        }
        let frame = DecodedSourceFrame {
            pts_us: 0,
            label: "dual".into(),
            primary_size: [64, 64],
            primary_rgb: eye0,
            secondary_size: Some([64, 64]),
            secondary_rgb: Some(eye1),
            packed_side_by_side: false,
            precomputed_jepa_rgb: None,
        };
        let cal = DirectCalibration::Fisheye {
            model: LensProjectionModel::Equidistant,
            fisheye: preset_calibration("insta360"),
            source: None,
            omni_v6: None,
        };
        let erp = stitch_erp_cpu(&frame, &cal, StitchParams::default(), 128, 64)?;
        assert_eq!(erp.rgb.len(), 128 * 64 * 3);
        let non_black = erp
            .rgb
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|p| p[0] > 10 || p[2] > 10)
            .count();
        assert!(
            non_black > 128 * 64 * 9 / 10,
            "expected full sphere coverage, got {non_black}"
        );

        // Verify .lrp side-by-side single track matches dual-track stitch.
        let mut sbs = vec![0u8; 128 * 64 * 3];
        for y in 0..64 {
            for x in 0..64 {
                let l = (y * 128 + x) * 3;
                let r = (y * 128 + 64 + x) * 3;
                sbs[l..l + 3].copy_from_slice(&[220, 40, 40]);
                sbs[r..r + 3].copy_from_slice(&[40, 60, 220]);
            }
        }
        let sbs_frame = DecodedSourceFrame {
            pts_us: 0,
            label: "lrp".into(),
            primary_size: [128, 64],
            primary_rgb: sbs,
            secondary_size: None,
            secondary_rgb: None,
            packed_side_by_side: true,
            precomputed_jepa_rgb: None,
        };
        let erp_sbs = stitch_erp_cpu(
            &sbs_frame,
            &cal,
            StitchParams {
                packed_side_by_side: true,
                ..Default::default()
            },
            128,
            64,
        )?;
        let mean_diff: f64 = erp
            .rgb
            .iter()
            .zip(&erp_sbs.rgb)
            .map(|(a, b)| a.abs_diff(*b) as f64)
            .sum::<f64>()
            / erp.rgb.len() as f64;
        assert!(
            mean_diff < 2.0,
            "SBS stitch diverged from dual-track: mae={mean_diff}"
        );
        Ok(())
    }

    #[test]
    fn gpu_and_cpu_direct_stitch_match_when_adapter_present() {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            }))
        else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };
        let mut eye0 = vec![0u8; 64 * 64 * 3];
        let mut eye1 = vec![0u8; 64 * 64 * 3];
        for y in 0..64 {
            for x in 0..64 {
                let i = (y * 64 + x) * 3;
                eye0[i] = (x * 4) as u8;
                eye0[i + 1] = (y * 4) as u8;
                eye0[i + 2] = 60;
                eye1[i] = 40;
                eye1[i + 1] = (x * 4) as u8;
                eye1[i + 2] = (y * 4) as u8;
            }
        }
        let frame = DecodedSourceFrame {
            pts_us: 0,
            label: "gpu-check".into(),
            primary_size: [64, 64],
            primary_rgb: eye0.clone(),
            secondary_size: Some([64, 64]),
            secondary_rgb: Some(eye1.clone()),
            packed_side_by_side: false,
            precomputed_jepa_rgb: None,
        };
        let cal = DirectCalibration::Fisheye {
            model: LensProjectionModel::Equidistant,
            fisheye: preset_calibration("dji"),
            source: None,
            omni_v6: None,
        };
        let cpu = stitch_erp_cpu(&frame, &cal, StitchParams::default(), 64, 32).unwrap();
        let packed = cal.pack_direct_storage(Some(0.07)).unwrap();
        let gpu_pipe = DirectStitchGpu::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let t0 = upload_rgb8_texture(&device, &queue, 64, 64, &eye0, "eye0");
        let t1 = upload_rgb8_texture(&device, &queue, 64, 64, &eye1, "eye1");
        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("out-erp"),
            size: wgpu::Extent3d {
                width: 64,
                height: 32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: 256 * 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        gpu_pipe.encode_pass(
            &device,
            &mut enc,
            &t0.create_view(&Default::default()),
            &t1.create_view(&Default::default()),
            &packed,
            StitchParams::default(),
            &out_tex.create_view(&Default::default()),
        );
        enc.copy_texture_to_buffer(
            out_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(32),
                },
            },
            wgpu::Extent3d {
                width: 64,
                height: 32,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let mut sum_err = 0.0f64;
        for y in 0..32 {
            for x in 0..64 {
                let gi = y * 256 + x * 4;
                let ci = (y * 64 + x) * 3;
                for c in 0..3 {
                    sum_err += data[gi + c].abs_diff(cpu.rgb[ci + c]) as f64;
                }
            }
        }
        let mae = sum_err / (64.0 * 32.0 * 3.0);
        assert!(mae < 2.5, "GPU vs CPU Direct Stitch MAE too large: {mae}");
    }
}
