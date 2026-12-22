//! 60fps `egui_wgpu::Callback` two-stage spherical viewport renderer (Stage 1 Direct Stitch
//! Neutral ERP Tap + Stage 2 Unified Multi-Projection & 5-Mode Dual-Channel Composite)
//! plus cross-±180° circular bbox / spherical skeleton / ray-probe vector overlays.

use std::sync::Arc;

use egui::{Color32, Pos2, Rect, Stroke, Vec2};
use egui_wgpu::CallbackTrait;
use rime_360_jepa_core::OverlayArtifacts;
use rime_360_jepa_pano::{
    CameraState, CompareMode, DirectStitchGpu, ProjectionPreset, ProjectionRendererGpu,
    ProjectionUniformsGpu, StitchParams, lon_lat_deg_to_ray, upload_rgb8_texture,
};

/// Pending source or JEPA texture upload consumed inside `CallbackTrait::prepare`.
pub struct PendingRgbUpload {
    pub generation: u64,
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// Frame render packet passed into `egui_wgpu::Callback` every UI paint.
pub struct ViewportRenderPacket {
    pub uniforms: ProjectionUniformsGpu,
    pub stitch_params: StitchParams,
    pub packed_calibration: Arc<Vec<f32>>,
    pub needs_stitch_pass: bool,
    pub erp_size: [u32; 2],
    pub primary_upload: Option<Arc<PendingRgbUpload>>,
    pub secondary_upload: Option<Arc<PendingRgbUpload>>,
    pub jepa_upload: Option<Arc<PendingRgbUpload>>,
}

/// Persistent GPU resources registered in `egui_wgpu::CallbackResources`.
pub struct ViewportGpuResources {
    stitch: DirectStitchGpu,
    projector: ProjectionRendererGpu,
    raw_primary_tex: wgpu::Texture,
    raw_secondary_tex: wgpu::Texture,
    rgb_erp_tex: wgpu::Texture,
    jepa_erp_tex: wgpu::Texture,
    rgb_erp_size: [u32; 2],
    primary_gen: u64,
    secondary_gen: u64,
    jepa_gen: u64,
    bind_group: wgpu::BindGroup,
}

impl ViewportGpuResources {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let stitch = DirectStitchGpu::new(device, wgpu::TextureFormat::Rgba8Unorm);
        let projector = ProjectionRendererGpu::new(device, target_format);
        let placeholder = [24u8, 28, 36];
        let raw_primary_tex = upload_rgb8_texture(device, queue, 1, 1, &placeholder, "raw-primary");
        let raw_secondary_tex =
            upload_rgb8_texture(device, queue, 1, 1, &placeholder, "raw-secondary");
        let rgb_erp_tex = create_erp_target(device, 512, 256, "rgb-erp-tap");
        let jepa_erp_tex = upload_rgb8_texture(device, queue, 1, 1, &placeholder, "jepa-erp");
        let bind_group = projector.create_bind_group(
            device,
            &rgb_erp_tex.create_view(&Default::default()),
            &jepa_erp_tex.create_view(&Default::default()),
            &raw_primary_tex.create_view(&Default::default()),
            &raw_secondary_tex.create_view(&Default::default()),
        );
        Self {
            stitch,
            projector,
            raw_primary_tex,
            raw_secondary_tex,
            rgb_erp_tex,
            jepa_erp_tex,
            rgb_erp_size: [512, 256],
            primary_gen: 0,
            secondary_gen: 0,
            jepa_gen: 0,
            bind_group,
        }
    }

    fn rebuild_bind_group(&mut self, device: &wgpu::Device) {
        self.bind_group = self.projector.create_bind_group(
            device,
            &self.rgb_erp_tex.create_view(&Default::default()),
            &self.jepa_erp_tex.create_view(&Default::default()),
            &self.raw_primary_tex.create_view(&Default::default()),
            &self.raw_secondary_tex.create_view(&Default::default()),
        );
    }
}

fn create_erp_target(device: &wgpu::Device, width: u32, height: u32, label: &str) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(2),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

pub struct StudioViewportCallback {
    pub packet: ViewportRenderPacket,
}

impl CallbackTrait for StudioViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<ViewportGpuResources>() else {
            return Vec::new();
        };
        let mut dirty_bg = false;

        if let Some(up) = &self.packet.primary_upload
            && up.generation != res.primary_gen
        {
            res.raw_primary_tex =
                upload_rgb8_texture(device, queue, up.width, up.height, &up.rgb, "raw-primary");
            res.primary_gen = up.generation;
            dirty_bg = true;
        }
        if let Some(up) = &self.packet.secondary_upload
            && up.generation != res.secondary_gen
        {
            res.raw_secondary_tex =
                upload_rgb8_texture(device, queue, up.width, up.height, &up.rgb, "raw-secondary");
            res.secondary_gen = up.generation;
            dirty_bg = true;
        }
        if let Some(up) = &self.packet.jepa_upload
            && up.generation != res.jepa_gen
        {
            res.jepa_erp_tex =
                upload_rgb8_texture(device, queue, up.width, up.height, &up.rgb, "jepa-erp");
            res.jepa_gen = up.generation;
            dirty_bg = true;
        }
        if res.rgb_erp_size != self.packet.erp_size {
            res.rgb_erp_tex = create_erp_target(
                device,
                self.packet.erp_size[0],
                self.packet.erp_size[1],
                "rgb-erp-tap",
            );
            res.rgb_erp_size = self.packet.erp_size;
            dirty_bg = true;
        }
        if dirty_bg {
            res.rebuild_bind_group(device);
        }

        if self.packet.needs_stitch_pass {
            let p_view = res.raw_primary_tex.create_view(&Default::default());
            let s_view = if res.secondary_gen > 0 {
                res.raw_secondary_tex.create_view(&Default::default())
            } else {
                res.raw_primary_tex.create_view(&Default::default())
            };
            let dst_view = res.rgb_erp_tex.create_view(&Default::default());
            res.stitch.encode_pass(
                device,
                egui_encoder,
                &p_view,
                &s_view,
                &self.packet.packed_calibration,
                self.packet.stitch_params,
                &dst_view,
            );
        }

        res.projector.update_uniforms(queue, &self.packet.uniforms);
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(res) = callback_resources.get::<ViewportGpuResources>() {
            res.projector.paint(render_pass, &res.bind_group);
        }
    }
}

/// Projects a spherical direction onto screen coordinates inside `rect` (handling Side-by-Side dual panes).
fn project_to_panes(
    state: &CameraState,
    rect: Rect,
    compare: CompareMode,
    dir: [f64; 3],
) -> Vec<Pos2> {
    if state.preset == ProjectionPreset::RawDualEye {
        return Vec::new();
    }
    if compare == CompareMode::SideBySide {
        let mut half = *state;
        half.camera.aspect = (rect.width() * 0.5 / rect.height().max(1.0)) as f64;
        if let Some([u, v]) = half.project_ray(dir) {
            let left = Pos2::new(
                rect.left() + u as f32 * rect.width() * 0.5,
                rect.top() + v as f32 * rect.height(),
            );
            let right = Pos2::new(
                rect.center().x + u as f32 * rect.width() * 0.5,
                rect.top() + v as f32 * rect.height(),
            );
            return vec![left, right];
        }
        return Vec::new();
    }
    let mut cam = *state;
    cam.camera.aspect = (rect.width() / rect.height().max(1.0)) as f64;
    if let Some([u, v]) = cam.project_ray(dir) {
        vec![Pos2::new(
            rect.left() + u as f32 * rect.width(),
            rect.top() + v as f32 * rect.height(),
        )]
    } else {
        Vec::new()
    }
}

/// Draws cross-±180° circular bounding boxes, spherical 2D skeletons, and ray-probe anchor crosshair.
pub fn paint_spherical_overlays(
    painter: &egui::Painter,
    rect: Rect,
    state: &CameraState,
    compare: CompareMode,
    overlays: &OverlayArtifacts,
    ray_anchor_uv: Option<[f32; 2]>,
) {
    if state.preset == ProjectionPreset::RawDualEye {
        return;
    }

    // 1. Cross-seam circular bounding boxes (projected along spherical perimeter segments).
    let box_stroke = Stroke::new(2.0, Color32::from_rgb(70, 235, 165));
    for det in &overlays.detections {
        let half_w = det.width_deg as f64 * 0.5;
        let half_h = det.height_deg as f64 * 0.5;
        let lon0 = det.lon_deg as f64;
        let lat0 = det.lat_deg as f64;
        let mut perim = Vec::with_capacity(32);
        let steps = 8usize;
        for i in 0..steps {
            let t = i as f64 / steps as f64;
            perim.push((
                lon0 - half_w + t * 2.0 * half_w,
                (lat0 - half_h).clamp(-89.0, 89.0),
            ));
        }
        for i in 0..steps {
            let t = i as f64 / steps as f64;
            perim.push((
                lon0 + half_w,
                (lat0 - half_h + t * 2.0 * half_h).clamp(-89.0, 89.0),
            ));
        }
        for i in 0..steps {
            let t = i as f64 / steps as f64;
            perim.push((
                lon0 + half_w - t * 2.0 * half_w,
                (lat0 + half_h).clamp(-89.0, 89.0),
            ));
        }
        for i in 0..steps {
            let t = i as f64 / steps as f64;
            perim.push((
                lon0 - half_w,
                (lat0 + half_h - t * 2.0 * half_h).clamp(-89.0, 89.0),
            ));
        }
        let max_jump = rect.width() * 0.35;
        for i in 0..perim.len() {
            let (la, pha) = perim[i];
            let (lb, phb) = perim[(i + 1) % perim.len()];
            let pa = project_to_panes(state, rect, compare, lon_lat_deg_to_ray(la, pha));
            let pb = project_to_panes(state, rect, compare, lon_lat_deg_to_ray(lb, phb));
            for (a, b) in pa.into_iter().zip(pb) {
                if a.distance(b) < max_jump {
                    painter.line_segment([a, b], box_stroke);
                }
            }
        }
        let center_pts = project_to_panes(state, rect, compare, lon_lat_deg_to_ray(lon0, lat0));
        for pt in center_pts {
            painter.text(
                pt + Vec2::new(4.0, -8.0),
                egui::Align2::LEFT_BOTTOM,
                format!("{} {:.0}%", det.label, det.score * 100.0),
                egui::FontId::proportional(12.0),
                Color32::from_rgb(130, 255, 195),
            );
        }
    }

    // 2. Spherical 2D pose skeletons.
    let bone_stroke = Stroke::new(2.0, Color32::from_rgb(255, 190, 60));
    let max_jump = rect.width() * 0.35;
    for skel in &overlays.skeletons {
        for &[a_i, b_i] in &skel.edges {
            if let (Some(ka), Some(kb)) = (skel.keypoints.get(a_i), skel.keypoints.get(b_i))
                && ka.score > 0.1
                && kb.score > 0.1
            {
                let pa = project_to_panes(
                    state,
                    rect,
                    compare,
                    lon_lat_deg_to_ray(ka.lon_deg as f64, ka.lat_deg as f64),
                );
                let pb = project_to_panes(
                    state,
                    rect,
                    compare,
                    lon_lat_deg_to_ray(kb.lon_deg as f64, kb.lat_deg as f64),
                );
                for (a, b) in pa.into_iter().zip(pb) {
                    if a.distance(b) < max_jump {
                        painter.line_segment([a, b], bone_stroke);
                    }
                }
            }
        }
        for kp in &skel.keypoints {
            if kp.score > 0.1 {
                for pt in project_to_panes(
                    state,
                    rect,
                    compare,
                    lon_lat_deg_to_ray(kp.lon_deg as f64, kp.lat_deg as f64),
                ) {
                    painter.circle_filled(pt, 3.5, Color32::from_rgb(255, 95, 95));
                }
            }
        }
    }

    // 3. Interactive ray-similarity probe anchor crosshair.
    if let Some([u, v]) = ray_anchor_uv {
        let lon = (u as f64 - 0.5) * 360.0;
        let lat = (v as f64 - 0.5) * 180.0;
        let stroke = Stroke::new(2.0, Color32::from_rgb(255, 235, 90));
        for pt in project_to_panes(state, rect, compare, lon_lat_deg_to_ray(lon, lat)) {
            painter.circle_stroke(pt, 9.0, stroke);
            painter.line_segment(
                [pt + Vec2::new(-14.0, 0.0), pt + Vec2::new(14.0, 0.0)],
                stroke,
            );
            painter.line_segment(
                [pt + Vec2::new(0.0, -14.0), pt + Vec2::new(0.0, 14.0)],
                stroke,
            );
        }
    }
}
