//! Stage 2: Unified Multi-Projection & 5-Mode Dual-Channel Composite WGSL renderer.
//!
//! Consumes the Neutral 2:1 ERP RGB texture alongside the JEPA360 output ERP texture
//! (or raw dual-eye textures in `RawDualEye` mode) and projects both through the exact same
//! spherical ray so RGB <-> JEPA360 Wipe / Split / Overlay remain 100% locked in every projection.

use bytemuck::{Pod, Zeroable};

use crate::camera::{CameraState, CompareMode, ProjectionPreset, pose_to_matrix};

/// Uniform block uploaded per frame to Stage-2 projection & composite shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ProjectionUniformsGpu {
    /// `[width, height, sphere_plane_scale_or_avm_rad, distortion]`
    pub view_params: [f32; 4],
    /// `[mode_id (0=sphere, 1=erp, 2=avm, 3=raw), compare_mode, wipe_pos, overlay_alpha]`
    pub mode_params: [f32; 4],
    /// `[avm_distance, show_grid, has_jepa, packed_sbs_raw]`
    pub extra_params: [f32; 4],
    /// View rotation matrix rows (row-major `pose_to_matrix`, padded to `vec4<f32>`).
    pub view_r0: [f32; 4],
    pub view_r1: [f32; 4],
    pub view_r2: [f32; 4],
}

impl ProjectionUniformsGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn from_state(
        state: &CameraState,
        viewport_size: [f32; 2],
        compare: CompareMode,
        wipe_pos: f32,
        overlay_alpha: f32,
        show_grid: bool,
        has_jepa: bool,
        packed_sbs_raw: bool,
    ) -> Self {
        let mode_id = match state.preset {
            ProjectionPreset::RawDualEye => 3.0,
            ProjectionPreset::Erp => 1.0,
            ProjectionPreset::Avm => 2.0,
            _ => 0.0,
        };
        let scale_or_fov = state.camera.sphere_plane_scale() as f32;
        let m = pose_to_matrix(state.pose, 1.0);
        Self {
            view_params: [
                viewport_size[0].max(1.0),
                viewport_size[1].max(1.0),
                scale_or_fov,
                state.camera.distortion as f32,
            ],
            mode_params: [
                mode_id,
                compare.gpu_id() as f32,
                wipe_pos.clamp(0.0, 1.0),
                overlay_alpha.clamp(0.0, 1.0),
            ],
            extra_params: [
                state.camera.avm_distance as f32,
                if show_grid { 1.0 } else { 0.0 },
                if has_jepa { 1.0 } else { 0.0 },
                if packed_sbs_raw { 1.0 } else { 0.0 },
            ],
            view_r0: [m[0] as f32, m[1] as f32, m[2] as f32, 0.0],
            view_r1: [m[3] as f32, m[4] as f32, m[5] as f32, 0.0],
            view_r2: [m[6] as f32, m[7] as f32, m[8] as f32, 0.0],
        }
    }
}

/// WGSL Stage-2 multi-projection + 5-mode dual-channel composite shader.
pub const PROJECTION_COMPOSITE_WGSL: &str = r#"
const PI: f32 = 3.141592653589793;

struct ProjectionUniforms {
    view_params: vec4<f32>,
    mode_params: vec4<f32>,
    extra_params: vec4<f32>,
    view_r0: vec4<f32>,
    view_r1: vec4<f32>,
    view_r2: vec4<f32>,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@group(0) @binding(0) var rgb_erp_tex: texture_2d<f32>;
@group(0) @binding(1) var jepa_erp_tex: texture_2d<f32>;
@group(0) @binding(2) var raw_primary_tex: texture_2d<f32>;
@group(0) @binding(3) var raw_secondary_tex: texture_2d<f32>;
@group(0) @binding(4) var erp_sampler: sampler;
@group(0) @binding(5) var raw_sampler: sampler;
@group(0) @binding(6) var<uniform> u: ProjectionUniforms;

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

fn rotate_view(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(u.view_r0.xyz, v),
        dot(u.view_r1.xyz, v),
        dot(u.view_r2.xyz, v),
    );
}

fn avm_residual(eye: vec3<f32>, ray: vec3<f32>, t: f32) -> f32 {
    let pt = eye + t * ray;
    let out_r = max(length(pt.xz) - 4.0, 0.0);
    return pt.y + 0.08 * out_r * out_r;
}

fn avm_ray(ray: vec3<f32>) -> vec3<f32> {
    let eye = vec3<f32>(0.0, -2.5, -u.extra_params.x);
    var upper = 1.0;
    for (var i = 0u; i < 12u; i = i + 1u) {
        if (avm_residual(eye, ray, upper) >= 0.0) { break; }
        upper *= 2.0;
    }
    if (avm_residual(eye, ray, upper) < 0.0) { return vec3<f32>(0.0); }
    var lower = 0.0;
    for (var i = 0u; i < 24u; i = i + 1u) {
        let mid = (lower + upper) * 0.5;
        if (avm_residual(eye, ray, mid) < 0.0) { lower = mid; } else { upper = mid; }
    }
    return normalize(eye + ray * ((lower + upper) * 0.5) - vec3<f32>(0.0, -1.5, 0.0));
}

fn compute_ray(uv: vec2<f32>, aspect: f32) -> vec3<f32> {
    let mode = u32(u.mode_params.x + 0.5);
    if (mode == 1u) {
        let lon = (uv.x - 0.5) * 2.0 * PI;
        let lat = (uv.y - 0.5) * PI;
        return normalize(rotate_view(vec3<f32>(sin(lon) * cos(lat), sin(lat), cos(lon) * cos(lat))));
    }
    let p = vec2<f32>(2.0 * uv.x - 1.0, (2.0 * uv.y - 1.0) / aspect);
    if (mode == 2u) {
        let fov = u.view_params.z;
        let eff = min(fov, 150.0 * PI / 180.0) + max(fov - 150.0 * PI / 180.0, 0.0) * (2.0 / 3.0);
        let local_ray = normalize(vec3<f32>(p * tan(eff * 0.5), 1.0));
        return avm_ray(rotate_view(local_ray));
    }
    // UnifiedSphereCamera (Wide / Ultra-Wide / Dewarp / Little Planet)
    let m = p * u.view_params.z;
    let r2 = dot(m, m);
    let e = u.view_params.w;
    let lambda = (e + sqrt(max(1.0 + (1.0 - e * e) * r2, 0.0))) / (1.0 + r2);
    let local_ray = vec3<f32>(lambda * m, lambda - e);
    return normalize(rotate_view(local_ray));
}

fn ray_to_erp_uv(dir: vec3<f32>) -> vec2<f32> {
    let lon = atan2(dir.x, dir.z);
    let lat = asin(clamp(dir.y, -1.0, 1.0));
    return vec2<f32>(fract(lon / (2.0 * PI) + 0.5), clamp(0.5 + lat / PI, 0.0, 1.0));
}

fn apply_erp_guides(color: vec3<f32>, erp_uv: vec2<f32>) -> vec3<f32> {
    if (u.extra_params.y < 0.5) {
        return color;
    }
    let lat_deg = abs((erp_uv.y - 0.5) * 180.0);
    let d0 = abs(lat_deg);
    let d30 = abs(lat_deg - 30.0);
    let d60 = abs(lat_deg - 60.0);
    let lat_line = min(d0, min(d30, d60));
    let seam_dist = min(erp_uv.x, 1.0 - erp_uv.x) * 360.0;
    var out = color;
    if (lat_line < 0.45) {
        let gcol = select(vec3<f32>(0.25, 0.78, 0.95), vec3<f32>(0.98, 0.85, 0.25), d0 < 0.45);
        out = mix(out, gcol, 0.55);
    }
    if (seam_dist < 0.55) {
        out = mix(out, vec3<f32>(1.0, 0.35, 0.35), 0.75);
    }
    return out;
}

@fragment
fn fs_project_composite(input: VertexOutput) -> @location(0) vec4<f32> {
    let mode = u32(u.mode_params.x + 0.5);
    let compare = u32(u.mode_params.y + 0.5);
    let wipe = u.mode_params.z;
    let alpha = u.mode_params.w;
    let has_jepa = u.extra_params.z > 0.5;
    let aspect = u.view_params.x / max(u.view_params.y, 1.0);

    // Raw Dual-Eye troubleshooting mode
    if (mode == 3u) {
        if (abs(input.uv.x - 0.5) < 0.002) {
            return vec4<f32>(0.95, 0.8, 0.2, 1.0);
        }
        let is_left = input.uv.x < 0.5;
        let eye_uv = vec2<f32>(select((input.uv.x - 0.5) * 2.0, input.uv.x * 2.0, is_left), input.uv.y);
        if (u.extra_params.w > 0.5) {
            return vec4<f32>(textureSampleLevel(raw_primary_tex, raw_sampler, input.uv, 0.0).rgb, 1.0);
        }
        if (is_left) {
            return vec4<f32>(textureSampleLevel(raw_primary_tex, raw_sampler, eye_uv, 0.0).rgb, 1.0);
        }
        return vec4<f32>(textureSampleLevel(raw_secondary_tex, raw_sampler, eye_uv, 0.0).rgb, 1.0);
    }

    // Side-by-Side split screen with synchronized identical camera ray
    var sample_uv = input.uv;
    var eff_aspect = aspect;
    var split_right = false;
    if (compare == 3u) {
        if (abs(input.uv.x - 0.5) < 0.002) {
            return vec4<f32>(0.92, 0.94, 0.98, 1.0);
        }
        split_right = input.uv.x >= 0.5;
        sample_uv = vec2<f32>(select(input.uv.x * 2.0, (input.uv.x - 0.5) * 2.0, split_right), input.uv.y);
        eff_aspect = aspect * 0.5;
    }

    let ray = compute_ray(sample_uv, eff_aspect);
    if (dot(ray, ray) < 1e-6) {
        return vec4<f32>(0.04, 0.05, 0.07, 1.0);
    }
    let erp_uv = ray_to_erp_uv(ray);
    let rgb_col = textureSampleLevel(rgb_erp_tex, erp_sampler, erp_uv, 0.0).rgb;
    let jepa_col = select(rgb_col, textureSampleLevel(jepa_erp_tex, erp_sampler, erp_uv, 0.0).rgb, has_jepa);

    var out_col = rgb_col;
    if (compare == 1u) {
        out_col = jepa_col;
    } else if (compare == 2u) {
        let on_line = abs(input.uv.x - wipe) < (1.5 / max(u.view_params.x, 1.0));
        out_col = select(jepa_col, rgb_col, input.uv.x < wipe);
        if (on_line) {
            out_col = vec3<f32>(0.98, 0.88, 0.35);
        }
    } else if (compare == 3u) {
        out_col = select(rgb_col, jepa_col, split_right);
    } else if (compare == 4u) {
        out_col = mix(rgb_col, jepa_col, alpha);
    }

    out_col = apply_erp_guides(out_col, erp_uv);
    return vec4<f32>(out_col, 1.0);
}
"#;

/// GPU Stage-2 Multi-Projection + Dual-Channel Composite pipeline (compatible with `egui_wgpu::Callback`).
pub struct ProjectionRendererGpu {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    erp_sampler: wgpu::Sampler,
    raw_sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
}

impl ProjectionRendererGpu {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rime-projection-composite-wgsl"),
            source: wgpu::ShaderSource::Wgsl(PROJECTION_COMPOSITE_WGSL.into()),
        });
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rime-projection-bgl"),
            entries: &[
                tex_entry(0),
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rime-projection-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rime-projection-pipeline"),
            layout: Some(&pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_project_composite"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let erp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rime-erp-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let raw_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rime-raw-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rime-projection-uniforms"),
            size: std::mem::size_of::<ProjectionUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            bgl,
            pipeline,
            erp_sampler,
            raw_sampler,
            uniform_buf,
        }
    }

    pub fn update_uniforms(&self, queue: &wgpu::Queue, uniforms: &ProjectionUniformsGpu) {
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));
    }

    pub fn create_bind_group(
        &self,
        device: &wgpu::Device,
        rgb_erp_view: &wgpu::TextureView,
        jepa_erp_view: &wgpu::TextureView,
        raw_primary_view: &wgpu::TextureView,
        raw_secondary_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rime-projection-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(rgb_erp_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(jepa_erp_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(raw_primary_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(raw_secondary_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.erp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&self.raw_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.uniform_buf.as_entire_binding(),
                },
            ],
        })
    }

    pub fn paint(&self, render_pass: &mut wgpu::RenderPass<'_>, bind_group: &wgpu::BindGroup) {
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_shader_compiles_on_wgpu_when_adapter_present() {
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
        let Ok((device, _queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };
        let _renderer = ProjectionRendererGpu::new(&device, wgpu::TextureFormat::Bgra8Unorm);
    }
}
