//! 4-Zone Integrated 360-JEPA Studio Desktop Application (`eframe` 0.38 + `wgpu` 30).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use egui::{Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use image::{ImageBuffer, Rgb};
use rime_360_jepa_core::{
    DiscoveredHead, DiscoveredModel, DownloadProgress, DownstreamTask, HeadStatus, LoadedRunBundle,
    OverlayArtifacts, RunBundleWrite, TaskConfig, TaskOutput, TierPreference,
    compute_spherical_quality, list_available_models, list_local_heads, load_run_bundle,
    resolve_models_root, save_run_bundle, serialize_features_safetensors,
};
use rime_360_jepa_pano::{
    CameraState, CompareMode, DecodedSourceFrame, ErpImage, MediaSource, PanoramaAdapter,
    PanoramaPose, ProjectionPreset, ProjectionUniformsGpu, StitchParams, SyncedVideoReader,
    panorama_drag_pose, ray_to_lon_lat_uv, stitch_erp_cpu, zoom_sphere_horizontal,
};

use crate::viewport::{
    PendingRgbUpload, StudioViewportCallback, ViewportGpuResources, ViewportRenderPacket,
    paint_spherical_overlays,
};
use crate::worker::{ComputeWorkerHandle, GpuHardwareSummary, WorkerEvent};

#[derive(Clone, Debug)]
pub struct StudioLaunchConfig {
    pub input: Option<PathBuf>,
    pub compare_runs: Option<[PathBuf; 2]>,
    pub model: Option<String>,
    pub task: DownstreamTask,
    pub head: Option<PathBuf>,
    pub projection: ProjectionPreset,
    pub calib: Option<PathBuf>,
    pub tier: TierPreference,
}

impl Default for StudioLaunchConfig {
    fn default() -> Self {
        Self {
            input: None,
            compare_runs: None,
            model: None,
            task: DownstreamTask::Pca,
            head: None,
            projection: ProjectionPreset::Wide,
            calib: None,
            tier: TierPreference::Auto,
        }
    }
}

const INSPECTOR_DEFAULT_WIDTH: f32 = 400.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InspectorTab {
    SourceStitch,
    Camera,
    Jepa,
    MetricsExport,
}

impl InspectorTab {
    const ALL: [Self; 4] = [
        Self::SourceStitch,
        Self::Camera,
        Self::Jepa,
        Self::MetricsExport,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::SourceStitch => "Source & Stitch",
            Self::Camera => "Camera",
            Self::Jepa => "360-JEPA",
            Self::MetricsExport => "Metrics & Export",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InferenceCadence {
    Live,
    OnSeek,
    Manual,
}

impl InferenceCadence {
    const ALL: [Self; 3] = [Self::Live, Self::OnSeek, Self::Manual];

    fn label(self) -> &'static str {
        match self {
            Self::Live => "Live",
            Self::OnSeek => "On-Seek",
            Self::Manual => "Manual",
        }
    }
}

pub struct StudioApp {
    worker: ComputeWorkerHandle,
    models_root: PathBuf,
    catalog_models: Vec<DiscoveredModel>,
    local_heads: Vec<DiscoveredHead>,
    gpu_summary: Option<GpuHardwareSummary>,
    tier_pref: TierPreference,

    // Active media & playback
    media: Option<MediaSource>,
    media_path: Option<PathBuf>,
    video_stream: Option<SyncedVideoReader>,
    current_frame_idx: usize,
    current_frame: Option<DecodedSourceFrame>,
    current_erp_512: Option<ErpImage>,
    playing: bool,
    last_playback_tick: Instant,

    // A/B Run compare mode (`rime-360-jepa compare <RUN_A> <RUN_B>`)
    compare_runs: Option<[Box<LoadedRunBundle>; 2]>,

    // Stitch & camera state
    seam_width: f32,
    swap_eyes: bool,
    stabilize: bool,
    show_erp_grid: bool,
    camera: CameraState,
    compare_mode: CompareMode,
    wipe_pos: f32,
    overlay_alpha: f32,
    dragging_wipe: bool,
    drag_origin_uv: Option<[f64; 2]>,
    drag_origin_pose: Option<PanoramaPose>,
    zoom_anchor: Option<[f64; 2]>,

    // GPU texture upload tracking
    upload_gen: u64,
    primary_upload: Option<Arc<PendingRgbUpload>>,
    secondary_upload: Option<Arc<PendingRgbUpload>>,
    jepa_upload: Option<Arc<PendingRgbUpload>>,
    has_jepa_texture: bool,

    // 360-JEPA model, download & task state
    selected_model_spec: String,
    loaded_model_id: Option<String>,
    loaded_model_arch: Option<String>,
    downloading_model: Option<(String, DownloadProgress)>,
    selected_task: DownstreamTask,
    selected_head_path: Option<PathBuf>,
    cadence: InferenceCadence,
    ray_anchor_uv: [f32; 2],
    so3_rotation_deg: [f32; 3],
    show_residual_x4: bool,
    inference_busy: bool,
    last_task_output: Option<Box<TaskOutput>>,
    loaded_overlays: OverlayArtifacts,

    // Tier-C External provider UI state
    provider_exe: Option<PathBuf>,
    provider_running: bool,
    provider_log: String,

    // UI layout & diagnostics
    inspector_open: bool,
    inspector_tab: InspectorTab,
    show_sensor_drawer: bool,
    sensor_drawer_raw: bool,
    gpmf_packet_idx: usize,
    status_banner: String,
    error_banner: Option<String>,
    hover_probe_text: String,
}

impl StudioApp {
    pub fn new(cc: &eframe::CreationContext<'_>, launch: StudioLaunchConfig) -> Self {
        if let Some(rs) = &cc.wgpu_render_state {
            let resources = ViewportGpuResources::new(&rs.device, &rs.queue, rs.target_format);
            rs.renderer.write().callback_resources.insert(resources);
        }

        let models_root = resolve_models_root();
        let catalog_models = list_available_models(&models_root).unwrap_or_default();
        let local_heads = list_local_heads(&models_root).unwrap_or_default();
        let worker = ComputeWorkerHandle::spawn(launch.tier);

        let default_model = launch.model.clone().unwrap_or_else(|| {
            catalog_models
                .iter()
                .find(|m| m.is_cached())
                .map(|m| m.id.clone())
                .unwrap_or_else(|| "360-jepa-c-distill-vits16".into())
        });

        let mut app = Self {
            worker,
            models_root,
            catalog_models,
            local_heads,
            gpu_summary: None,
            tier_pref: launch.tier,
            media: None,
            media_path: None,
            video_stream: None,
            current_frame_idx: 0,
            current_frame: None,
            current_erp_512: None,
            playing: false,
            last_playback_tick: Instant::now(),
            compare_runs: None,
            seam_width: 0.07,
            swap_eyes: false,
            stabilize: false,
            show_erp_grid: false,
            camera: launch.projection.default_state(16.0 / 9.0),
            compare_mode: CompareMode::Wipe,
            wipe_pos: 0.5,
            overlay_alpha: 0.5,
            dragging_wipe: false,
            drag_origin_uv: None,
            drag_origin_pose: None,
            zoom_anchor: None,
            upload_gen: 1,
            primary_upload: None,
            secondary_upload: None,
            jepa_upload: None,
            has_jepa_texture: false,
            selected_model_spec: default_model.clone(),
            loaded_model_id: None,
            loaded_model_arch: None,
            downloading_model: None,
            selected_task: launch.task,
            selected_head_path: launch.head,
            cadence: InferenceCadence::OnSeek,
            ray_anchor_uv: [0.5, 0.5],
            so3_rotation_deg: [0.0, 30.0, 0.0],
            show_residual_x4: false,
            inference_busy: false,
            last_task_output: None,
            loaded_overlays: OverlayArtifacts::default(),
            provider_exe: None,
            provider_running: false,
            provider_log: String::new(),
            inspector_open: true,
            inspector_tab: InspectorTab::Jepa,
            show_sensor_drawer: false,
            sensor_drawer_raw: false,
            gpmf_packet_idx: 0,
            status_banner: "Drop or open INSV / OSV / RIMV / LRP / ERP image or JEPA Run".into(),
            error_banner: None,
            hover_probe_text: String::new(),
        };

        if let Some([a, b]) = launch.compare_runs {
            app.open_compare_runs(&a, &b);
        } else if let Some(input) = launch.input {
            app.open_input(&input, launch.calib.as_deref());
        }

        if launch.model.is_some()
            || app
                .catalog_models
                .iter()
                .any(|m| m.id == default_model && m.is_cached())
        {
            app.worker.load_model(default_model, launch.tier);
        }

        app
    }

    fn next_gen(&mut self) -> u64 {
        self.upload_gen += 1;
        self.upload_gen
    }

    fn refresh_model_lists(&mut self) {
        self.catalog_models = list_available_models(&self.models_root).unwrap_or_default();
        self.local_heads = list_local_heads(&self.models_root).unwrap_or_default();
    }

    fn open_input(&mut self, path: &Path, explicit_calib: Option<&Path>) {
        self.playing = false;
        self.video_stream = None;
        self.compare_runs = None;
        self.error_banner = None;
        match MediaSource::open(path, explicit_calib, 1536) {
            Ok(src) => {
                self.status_banner =
                    format!("Opened {} [{}]", path.display(), src.calibration().badge());
                if let Some(bundle) = src.loaded_bundle() {
                    self.loaded_overlays = bundle.overlays.clone();
                } else {
                    self.loaded_overlays = OverlayArtifacts::default();
                }
                self.media = Some(src);
                self.media_path = Some(path.to_path_buf());
                self.current_frame_idx = 0;
                self.load_frame_at(0, None);
            }
            Err(err) => {
                self.error_banner = Some(format!("Open failed: {err:#}"));
            }
        }
    }

    fn open_compare_runs(&mut self, a: &Path, b: &Path) {
        self.playing = false;
        self.video_stream = None;
        self.media = None;
        self.error_banner = None;
        match (load_run_bundle(a), load_run_bundle(b)) {
            (Ok(ra), Ok(rb)) => {
                let left_rgb = ra.jepa_rgb.as_ref().unwrap_or(&ra.rgb_erp).clone();
                let right_rgb = rb.jepa_rgb.as_ref().unwrap_or(&rb.rgb_erp).clone();
                let ga = self.next_gen();
                let gb = self.next_gen();
                self.primary_upload = Some(Arc::new(PendingRgbUpload {
                    generation: ga,
                    width: ra.manifest.width,
                    height: ra.manifest.height,
                    rgb: left_rgb.clone(),
                }));
                self.secondary_upload = None;
                self.jepa_upload = Some(Arc::new(PendingRgbUpload {
                    generation: gb,
                    width: rb.manifest.width,
                    height: rb.manifest.height,
                    rgb: right_rgb,
                }));
                self.has_jepa_texture = true;
                self.compare_mode = CompareMode::Wipe;
                self.loaded_overlays = rb.overlays.clone();
                self.current_erp_512 =
                    ErpImage::new(ra.manifest.width, ra.manifest.height, left_rgb)
                        .ok()
                        .map(|e| e.resize_erp(512, 256));
                self.status_banner = format!(
                    "Compare A [{} · {}] vs B [{} · {}]",
                    ra.manifest.model_id, ra.manifest.task, rb.manifest.model_id, rb.manifest.task
                );
                self.compare_runs = Some([Box::new(ra), Box::new(rb)]);
            }
            (Err(e), _) | (_, Err(e)) => {
                self.error_banner = Some(format!("Compare load failed: {e:#}"));
            }
        }
    }

    fn load_frame_at(&mut self, idx: usize, pts_us: Option<i64>) {
        let Some(media) = &self.media else {
            return;
        };
        let clamped = idx.min(media.item_count().saturating_sub(1));
        match media.load_frame(clamped, pts_us) {
            Ok(frame) => {
                self.current_frame_idx = clamped;
                self.apply_decoded_frame(frame);
                if matches!(
                    self.cadence,
                    InferenceCadence::Live | InferenceCadence::OnSeek
                ) && self.loaded_model_id.is_some()
                    && self
                        .media
                        .as_ref()
                        .is_some_and(|m| m.loaded_bundle().is_none())
                {
                    self.trigger_inference();
                }
            }
            Err(err) => {
                self.error_banner = Some(format!("Decode error: {err:#}"));
            }
        }
    }

    fn apply_decoded_frame(&mut self, frame: DecodedSourceFrame) {
        let g1 = self.next_gen();
        self.primary_upload = Some(Arc::new(PendingRgbUpload {
            generation: g1,
            width: frame.primary_size[0],
            height: frame.primary_size[1],
            rgb: frame.primary_rgb.clone(),
        }));
        if let (Some(sz), Some(rgb)) = (frame.secondary_size, &frame.secondary_rgb) {
            let g2 = self.next_gen();
            self.secondary_upload = Some(Arc::new(PendingRgbUpload {
                generation: g2,
                width: sz[0],
                height: sz[1],
                rgb: rgb.clone(),
            }));
        } else {
            self.secondary_upload = None;
        }
        if let Some(jepa_rgb) = &frame.precomputed_jepa_rgb {
            let gj = self.next_gen();
            self.jepa_upload = Some(Arc::new(PendingRgbUpload {
                generation: gj,
                width: frame.primary_size[0],
                height: frame.primary_size[1],
                rgb: jepa_rgb.clone(),
            }));
            self.has_jepa_texture = true;
        }

        // Maintain CPU 512x256 neutral ERP tap for jepa360-vk compute + pixel probe
        if let Some(media) = &self.media {
            let stab_q = if self.stabilize {
                media.calibration().stabilization_quat_at(frame.pts_us)
            } else {
                None
            };
            if let Ok(erp) = stitch_erp_cpu(
                &frame,
                &media.calibration().direct,
                StitchParams {
                    seam_width: self.seam_width,
                    swap_eyes: self.swap_eyes,
                    stabilization_quat: stab_q,
                    packed_side_by_side: frame.packed_side_by_side,
                },
                512,
                256,
            ) {
                self.current_erp_512 = Some(erp);
            }
        }
        self.current_frame = Some(frame);
    }

    fn trigger_inference(&mut self) {
        let Some(erp) = &self.current_erp_512 else {
            return;
        };
        let chw = erp.to_jepa_chw_f32();
        let cfg = TaskConfig {
            task: self.selected_task,
            head_path: self.selected_head_path.clone(),
            ray_anchor_uv: self.ray_anchor_uv,
            rotation_deg: self.so3_rotation_deg,
            show_residual_x4: self.show_residual_x4,
            ..Default::default()
        };
        self.inference_busy = true;
        self.worker.run_task(erp.rgb.clone(), chw, cfg);
    }

    fn poll_worker(&mut self) {
        for ev in self.worker.drain_events() {
            match ev {
                WorkerEvent::GpuProbed(Ok(summary)) => {
                    self.gpu_summary = Some(summary);
                }
                WorkerEvent::GpuProbed(Err(err)) => {
                    self.error_banner = Some(format!("Compute GPU unavailable: {err}"));
                }
                WorkerEvent::DownloadProgress { model_id, progress } => {
                    self.downloading_model = Some((model_id, progress));
                }
                WorkerEvent::DownloadFinished { model_id, result } => {
                    self.downloading_model = None;
                    self.refresh_model_lists();
                    match result {
                        Ok(path) => {
                            self.status_banner =
                                format!("Downloaded & verified {model_id} -> {}", path.display());
                        }
                        Err(e) => {
                            self.error_banner = Some(format!("Download {model_id} failed: {e}"));
                        }
                    }
                }
                WorkerEvent::ModelLoaded {
                    model_id,
                    arch,
                    gpu,
                } => {
                    self.downloading_model = None;
                    self.loaded_model_id = Some(model_id.clone());
                    self.loaded_model_arch = Some(arch.clone());
                    self.gpu_summary = Some(gpu);
                    self.refresh_model_lists();
                    self.status_banner = format!("Loaded {model_id} ({arch})");
                    if self.current_erp_512.is_some() {
                        self.trigger_inference();
                    }
                }
                WorkerEvent::ModelLoadFailed(err) => {
                    self.downloading_model = None;
                    self.error_banner = Some(format!("Model load failed: {err}"));
                }
                WorkerEvent::TaskFinished { seq: _, result } => {
                    self.inference_busy = false;
                    match result {
                        Ok(out) => {
                            let gj = self.next_gen();
                            self.jepa_upload = Some(Arc::new(PendingRgbUpload {
                                generation: gj,
                                width: out.width,
                                height: out.height,
                                rgb: out.jepa_rgb.clone(),
                            }));
                            self.has_jepa_texture = true;
                            self.loaded_overlays = out.overlays.clone();
                            self.last_task_output = Some(out);
                            self.error_banner = None;
                        }
                        Err(e) => {
                            self.error_banner = Some(e);
                        }
                    }
                }
                WorkerEvent::ProviderLog(chunk) => {
                    self.provider_log.push_str(&chunk);
                    if self.provider_log.len() > 32_768 {
                        let cut = self.provider_log.len() - 16_384;
                        self.provider_log.drain(..cut);
                    }
                }
                WorkerEvent::ProviderFinished(result) => {
                    self.provider_running = false;
                    match result {
                        Ok(bundle) => {
                            self.loaded_overlays = bundle.overlays.clone();
                            if let Some(jepa) = &bundle.jepa_rgb {
                                let gj = self.next_gen();
                                self.jepa_upload = Some(Arc::new(PendingRgbUpload {
                                    generation: gj,
                                    width: bundle.manifest.width,
                                    height: bundle.manifest.height,
                                    rgb: jepa.clone(),
                                }));
                                self.has_jepa_texture = true;
                            }
                            self.status_banner = format!(
                                "External provider complete: {} detections, {} skeletons",
                                bundle.overlays.detections.len(),
                                bundle.overlays.skeletons.len()
                            );
                        }
                        Err(e) => {
                            self.error_banner = Some(format!("Provider failed: {e}"));
                        }
                    }
                }
            }
        }
    }

    fn tick_video_playback(&mut self) {
        if !self.playing {
            return;
        }
        let elapsed = self.last_playback_tick.elapsed().as_secs_f64();
        if elapsed < 1.0 / 30.0 {
            return;
        }
        self.last_playback_tick = Instant::now();

        if self.video_stream.is_none()
            && let Some(media) = &self.media
            && media.is_video()
        {
            let start_s = self
                .current_frame
                .as_ref()
                .map(|f| f.pts_us as f64 / 1e6)
                .unwrap_or(0.0);
            match media.start_video_stream(start_s) {
                Ok(stream) => self.video_stream = Some(stream),
                Err(e) => {
                    self.playing = false;
                    self.error_banner = Some(format!("Playback error: {e:#}"));
                    return;
                }
            }
        }

        if let Some(stream) = &mut self.video_stream {
            match stream.read_next() {
                Ok(Some(frame)) => {
                    if let Some(movie) = self.media.as_ref().and_then(|m| m.video_movie()) {
                        self.current_frame_idx =
                            movie.pts_us.partition_point(|&t| t < frame.pts_us);
                    }
                    self.apply_decoded_frame(frame);
                    if self.cadence == InferenceCadence::Live
                        && self.loaded_model_id.is_some()
                        && !self.inference_busy
                    {
                        self.trigger_inference();
                    }
                }
                Ok(None) => {
                    self.playing = false;
                    self.video_stream = None;
                }
                Err(e) => {
                    self.playing = false;
                    self.video_stream = None;
                    self.error_banner = Some(format!("Stream decode error: {e:#}"));
                }
            }
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Space) && self.media.as_ref().is_some_and(|m| m.is_video())
            {
                self.playing = !self.playing;
                if !self.playing {
                    self.video_stream = None;
                }
            }
            if i.key_pressed(egui::Key::ArrowRight) {
                self.playing = false;
                self.video_stream = None;
                let next = self.current_frame_idx + 1;
                self.load_frame_at(next, None);
            }
            if i.key_pressed(egui::Key::ArrowLeft) {
                self.playing = false;
                self.video_stream = None;
                let prev = self.current_frame_idx.saturating_sub(1);
                self.load_frame_at(prev, None);
            }
            let aspect = self.camera.camera.aspect;
            if i.key_pressed(egui::Key::Num1) {
                self.camera = ProjectionPreset::Wide.default_state(aspect);
            } else if i.key_pressed(egui::Key::Num2) {
                self.camera = ProjectionPreset::UltraWide.default_state(aspect);
            } else if i.key_pressed(egui::Key::Num3) {
                self.camera = ProjectionPreset::Dewarp.default_state(aspect);
            } else if i.key_pressed(egui::Key::Num4) {
                self.camera = ProjectionPreset::LittlePlanet.default_state(aspect);
            } else if i.key_pressed(egui::Key::Num5) {
                self.camera = ProjectionPreset::Erp.default_state(aspect);
            } else if i.key_pressed(egui::Key::Num6) {
                self.camera = ProjectionPreset::Avm.default_state(aspect);
            } else if i.key_pressed(egui::Key::Num0) {
                self.camera = ProjectionPreset::RawDualEye.default_state(aspect);
            }
            if i.key_pressed(egui::Key::Tab) {
                self.compare_mode = self.compare_mode.next();
            }
            if i.key_pressed(egui::Key::S) {
                self.stabilize = !self.stabilize;
            }
            if i.key_pressed(egui::Key::I) {
                self.trigger_inference();
            }
        });
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        if dropped.len() >= 2
            && dropped[0].join("manifest.json").is_file()
            && dropped[1].join("manifest.json").is_file()
        {
            self.open_compare_runs(&dropped[0], &dropped[1]);
        } else if let Some(first) = dropped.first() {
            self.open_input(first, None);
        }
    }

    fn update_hover_probe(&mut self, rect: Rect, hover_pos: Option<Pos2>) {
        let Some(pos) = hover_pos else {
            return;
        };
        let mut u = ((pos.x - rect.left()) / rect.width().max(1.0)) as f64;
        let v = ((pos.y - rect.top()) / rect.height().max(1.0)) as f64;
        let mut cam = self.camera;
        if self.compare_mode == CompareMode::SideBySide {
            u = if u < 0.5 { u * 2.0 } else { (u - 0.5) * 2.0 };
            cam.camera.aspect = (rect.width() * 0.5 / rect.height().max(1.0)) as f64;
        } else {
            cam.camera.aspect = (rect.width() / rect.height().max(1.0)) as f64;
        }
        let Some(ray) = cam.ray_for_uv(u, v) else {
            self.hover_probe_text = "Raw Dual-Eye view".into();
            return;
        };
        let (lon_deg, lat_deg, [eu, ev]) = ray_to_lon_lat_uv(ray);
        let mut parts = vec![format!("lon {lon_deg:+.1}°  lat {lat_deg:+.1}°")];

        if let Some(erp) = &self.current_erp_512 {
            let rgb = erp.sample_uv(eu, ev);
            parts.push(format!("RGB ({},{},{})", rgb[0], rgb[1], rgb[2]));
            if let Some(out) = &self.last_task_output {
                let x = ((eu.rem_euclid(1.0) * out.width as f64).floor() as usize)
                    .min(out.width as usize - 1);
                let y = ((ev.clamp(0.0, 0.999999) * out.height as f64).floor() as usize)
                    .min(out.height as usize - 1);
                let idx = y * out.width as usize + x;
                let jr = out.jepa_rgb[idx * 3];
                let jg = out.jepa_rgb[idx * 3 + 1];
                let jb = out.jepa_rgb[idx * 3 + 2];
                let delta = (rgb[0].abs_diff(jr) as u16
                    + rgb[1].abs_diff(jg) as u16
                    + rgb[2].abs_diff(jb) as u16) as f32
                    / 3.0;
                parts.push(format!("JEPA ({jr},{jg},{jb}) Δ{delta:.1}"));
                if let Some(depth) = &out.depth_f32 {
                    let unit = out.depth_unit.as_deref().unwrap_or("rel");
                    parts.push(format!("Depth {:.3} {unit}", depth[idx]));
                }
                if let Some(norm) = &out.normal_f32 {
                    parts.push(format!(
                        "Normal ({:+.2},{:+.2},{:+.2})",
                        norm[idx * 3],
                        norm[idx * 3 + 1],
                        norm[idx * 3 + 2]
                    ));
                }
                if let Some(sem) = &out.semantic_u8 {
                    let cid = sem[idx] as usize;
                    let cname = out
                        .class_names
                        .get(cid)
                        .map(String::as_str)
                        .unwrap_or("unknown");
                    parts.push(format!("Class #{cid} {cname}"));
                }
            }
        }
        self.hover_probe_text = parts.join("  |  ");
    }

    fn draw_top_toolbar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("studio_top_bar").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.button("Open File").clicked()
                    && let Some(p) = rfd::FileDialog::new()
                        .add_filter(
                            "360 Media",
                            &[
                                "insv", "osv", "rimv", "lrp", "mp4", "mov", "png", "jpg", "jpeg",
                                "webp",
                            ],
                        )
                        .pick_file()
                {
                    self.open_input(&p, None);
                }
                if ui.button("Open Folder / Run").clicked()
                    && let Some(p) = rfd::FileDialog::new().pick_folder()
                {
                    self.open_input(&p, None);
                }
                if ui.button("Compare A/B").clicked()
                    && let Some(a) = rfd::FileDialog::new()
                        .set_title("Select Run A")
                        .pick_folder()
                    && let Some(b) = rfd::FileDialog::new()
                        .set_title("Select Run B")
                        .pick_folder()
                {
                    self.open_compare_runs(&a, &b);
                }

                ui.separator();

                let badge = if self.compare_runs.is_some() {
                    "Compare A/B".to_string()
                } else if let Some(media) = &self.media {
                    media.calibration().badge()
                } else {
                    "Empty Studio".to_string()
                };
                ui.label(
                    RichText::new(format!(" {badge} "))
                        .strong()
                        .background_color(Color32::from_rgb(38, 56, 78))
                        .color(Color32::from_rgb(215, 236, 255)),
                );

                ui.separator();

                // Projection presets
                let aspect = self.camera.camera.aspect;
                for preset in ProjectionPreset::ALL {
                    if ui
                        .selectable_label(self.camera.preset == preset, preset.label())
                        .clicked()
                    {
                        self.camera = preset.default_state(aspect);
                        self.zoom_anchor = None;
                    }
                }

                ui.separator();

                // Dual-channel compare modes
                for mode in CompareMode::ALL {
                    if ui
                        .selectable_label(self.compare_mode == mode, mode.label())
                        .clicked()
                    {
                        self.compare_mode = mode;
                    }
                }
                if self.compare_mode == CompareMode::Overlay {
                    ui.add(egui::Slider::new(&mut self.overlay_alpha, 0.0..=1.0).text("α"));
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .selectable_label(self.inspector_open, "Inspector")
                        .clicked()
                    {
                        self.inspector_open = !self.inspector_open;
                    }
                    let hw_pill = match (&self.gpu_summary, &self.last_task_output) {
                        (Some(g), Some(o)) => format!(
                            " {} · {} · {:.1} ms ",
                            g.backend, g.tier_slug, o.inference_ms
                        ),
                        (Some(g), None) => format!(" {} · {} ", g.backend, g.tier_slug),
                        (None, _) => " GPU probing... ".into(),
                    };
                    ui.label(
                        RichText::new(hw_pill)
                            .monospace()
                            .background_color(Color32::from_rgb(32, 62, 46))
                            .color(Color32::from_rgb(175, 255, 200)),
                    );
                });
            });
        });
    }

    fn draw_right_inspector(&mut self, ui: &mut egui::Ui) {
        if !self.inspector_open {
            return;
        }
        egui::Panel::right("studio_inspector")
            .resizable(true)
            .default_size(INSPECTOR_DEFAULT_WIDTH)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for tab in InspectorTab::ALL {
                        ui.selectable_value(&mut self.inspector_tab, tab, tab.label());
                    }
                });
                ui.separator();

                egui::ScrollArea::vertical().show(ui, |ui| match self.inspector_tab {
                    InspectorTab::SourceStitch => self.ui_tab_source_stitch(ui),
                    InspectorTab::Camera => self.ui_tab_camera(ui),
                    InspectorTab::Jepa => self.ui_tab_jepa(ui),
                    InspectorTab::MetricsExport => self.ui_tab_metrics_export(ui),
                });
            });
    }

    fn ui_tab_source_stitch(&mut self, ui: &mut egui::Ui) {
        if let Some(media) = &self.media {
            let cal = media.calibration();
            ui.label(RichText::new(format!("Source: {}", cal.badge())).strong());
            ui.label(format!("Origin: {:?}", cal.origin));
            ui.label(format!("Model: {}", cal.direct.kind_name()));
            if let Some(diag) = &cal.diagnostic {
                ui.colored_label(Color32::from_rgb(245, 200, 95), diag);
            }
            if let Some(ms) = cal.frame_readout_time_ms {
                ui.label(format!("Frame readout time: {ms:.2} ms"));
            }
        } else {
            ui.label("No active media source.");
        }

        ui.separator();
        ui.checkbox(&mut self.swap_eyes, "Swap Eyes (Front / Rear)");
        ui.checkbox(&mut self.stabilize, "IMU Horizon Stabilization (S)");
        ui.checkbox(
            &mut self.show_erp_grid,
            "Latitude Bands & ±180° Seam Guides",
        );
        ui.add(egui::Slider::new(&mut self.seam_width, 0.005..=0.35).text("Seam Blend Width"));

        ui.separator();
        if ui.button("Load Calibration Sidecar JSON...").clicked()
            && let Some(calib_path) = rfd::FileDialog::new()
                .add_filter("Calibration JSON", &["json"])
                .pick_file()
            && let Some(media_path) = self.media_path.clone()
        {
            self.open_input(&media_path, Some(&calib_path));
        }

        let exts = rime_360_jepa_pano::telemetry_abi::discover_extension_paths();
        ui.label(format!(
            "Telemetry C ABI Extensions discovered: {}",
            exts.len()
        ));
        for ext in exts {
            ui.small(ext.display().to_string());
        }
    }

    fn ui_tab_camera(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let aspect = self.camera.camera.aspect;
            for preset in ProjectionPreset::ALL {
                if ui.button(preset.label()).clicked() {
                    self.camera = preset.default_state(aspect);
                    self.zoom_anchor = None;
                }
            }
        });
        ui.separator();
        if !self.camera.camera.erp && !self.camera.camera.avm {
            let mut fov = self.camera.camera.fov;
            let mut dist = self.camera.camera.distortion;
            if ui
                .add(egui::Slider::new(&mut fov, 20.0..=350.0).text("HFOV (°)"))
                .changed()
                && rime_360_jepa_pano::sphere_from_horizontal(fov, dist, self.camera.camera.aspect)
                    .is_ok()
            {
                self.camera.camera.fov = fov;
            }
            if ui
                .add(egui::Slider::new(&mut dist, 0.0..=1.0).text("Distortion (e)"))
                .changed()
                && rime_360_jepa_pano::sphere_from_horizontal(fov, dist, self.camera.camera.aspect)
                    .is_ok()
            {
                self.camera.camera.distortion = dist;
            }
        } else if self.camera.camera.avm {
            ui.add(
                egui::Slider::new(&mut self.camera.camera.fov, 40.0..=170.0).text("AVM HFOV (°)"),
            );
            ui.add(
                egui::Slider::new(&mut self.camera.camera.avm_distance, 1.0..=8.0)
                    .text("AVM Distance (m)"),
            );
        }
        ui.add(egui::Slider::new(&mut self.camera.pose.pan, -180.0..=180.0).text("Pan (°)"));
        ui.add(egui::Slider::new(&mut self.camera.pose.tilt, -90.0..=90.0).text("Tilt (°)"));
        ui.add(egui::Slider::new(&mut self.camera.pose.roll, -180.0..=180.0).text("Roll (°)"));
        if ui.button("Reset Camera (Double-Click)").clicked() {
            self.camera.reset();
            self.zoom_anchor = None;
        }
    }

    fn ui_tab_jepa(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Backbone Model (models/)").strong());
        egui::ComboBox::from_id_salt("model_selector")
            .selected_text(&self.selected_model_spec)
            .width(290.0)
            .show_ui(ui, |ui| {
                for m in &self.catalog_models {
                    let tag = if m.is_cached() { "CACHED" } else { "DL" };
                    let size = m
                        .expected_bytes
                        .map(|b| format!(" · {:.1} MiB", b as f64 / (1024.0 * 1024.0)))
                        .unwrap_or_default();
                    ui.selectable_value(
                        &mut self.selected_model_spec,
                        m.id.clone(),
                        format!("[{tag}] {} ({} · {}{size})", m.id, m.arch, m.format_tag()),
                    );
                }
                ui.separator();
                ui.selectable_value(
                    &mut self.selected_model_spec,
                    "deterministic:vit-s".into(),
                    "[SYNTH] deterministic:vit-s (offline smoke)",
                );
            });

        ui.horizontal(|ui| {
            if ui.button("Load / Auto-Download").clicked() {
                self.worker
                    .load_model(self.selected_model_spec.clone(), self.tier_pref);
            }
            if let Some(m) = self
                .catalog_models
                .iter()
                .find(|m| m.id == self.selected_model_spec && !m.is_cached())
                && ui.button("Download Only").clicked()
            {
                self.worker.download_model(m.id.clone());
            }
            if ui.button("Refresh").clicked() {
                self.refresh_model_lists();
            }
        });

        if let Some((dl_id, prog)) = &self.downloading_model {
            ui.add(egui::ProgressBar::new(prog.fraction()).text(format!(
                "{dl_id}: {:.1}/{:.1} MiB",
                prog.downloaded_bytes as f64 / (1024.0 * 1024.0),
                prog.total_bytes as f64 / (1024.0 * 1024.0)
            )));
            if ui.button("Cancel Download").clicked() {
                self.worker.cancel_download();
            }
        }

        if let (Some(id), Some(arch)) = (&self.loaded_model_id, &self.loaded_model_arch) {
            ui.colored_label(
                Color32::from_rgb(130, 235, 160),
                format!("Active Backbone: {id} ({arch})"),
            );
        }

        ui.separator();
        ui.label(RichText::new("Downstream Task (360RepBench)").strong());
        let prev_task = self.selected_task;
        egui::ComboBox::from_id_salt("task_selector")
            .selected_text(self.selected_task.display_name())
            .width(290.0)
            .show_ui(ui, |ui| {
                for t in DownstreamTask::STUDIO_TASKS {
                    ui.selectable_value(&mut self.selected_task, t, t.display_name());
                }
            });
        if self.selected_task != prev_task && self.loaded_model_id.is_some() {
            self.trigger_inference();
        }

        // Head weight selector for Tier B tasks
        if !matches!(
            self.selected_task,
            DownstreamTask::Pca
                | DownstreamTask::RaySimilarity
                | DownstreamTask::Equivariance
                | DownstreamTask::HeadingRecovery
                | DownstreamTask::RoomRetrieval
        ) {
            ui.horizontal(|ui| {
                let head_label = self
                    .selected_head_path
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "None (Untrained / Feature Preview)".into());
                ui.label(format!("Head: {head_label}"));
            });
            ui.horizontal(|ui| {
                if ui.button("Select Head .safetensors...").clicked()
                    && let Some(p) = rfd::FileDialog::new()
                        .add_filter("SafeTensors", &["safetensors"])
                        .pick_file()
                {
                    self.selected_head_path = Some(p);
                }
                if self.selected_head_path.is_some() && ui.button("Clear Head").clicked() {
                    self.selected_head_path = None;
                }
            });
            if !self.local_heads.is_empty() {
                for h in self.local_heads.clone() {
                    if ui.small_button(format!("Use {}", h.id)).clicked() {
                        self.selected_head_path = Some(h.path);
                    }
                }
            }
        }

        if let Some(out) = &self.last_task_output {
            let color = match out.head_status {
                HeadStatus::UntrainedFeaturePreview => Color32::from_rgb(245, 195, 85),
                _ => Color32::from_rgb(125, 225, 165),
            };
            ui.colored_label(color, format!("Status: {}", out.head_status.label()));
        }

        if self.selected_task.is_restoration()
            && ui
                .checkbox(
                    &mut self.show_residual_x4,
                    "Show |Restored - RGB| × 4 Residual",
                )
                .changed()
        {
            self.trigger_inference();
        }

        ui.separator();
        ui.label(RichText::new("Inference Cadence").strong());
        ui.horizontal(|ui| {
            for c in InferenceCadence::ALL {
                ui.selectable_value(&mut self.cadence, c, c.label());
            }
        });
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!self.inference_busy, egui::Button::new("Run Now (I)"))
                .clicked()
            {
                self.trigger_inference();
            }
            if self.inference_busy {
                ui.spinner();
                ui.label("Computing...");
            }
        });

        // SO(3) Virtual Rotation Test controls
        ui.separator();
        ui.label(RichText::new("SO(3) Equivariance / Polar Test").strong());
        let mut rot_changed = false;
        rot_changed |= ui
            .add(egui::Slider::new(&mut self.so3_rotation_deg[0], -180.0..=180.0).text("Yaw (°)"))
            .changed();
        rot_changed |= ui
            .add(egui::Slider::new(&mut self.so3_rotation_deg[1], -90.0..=90.0).text("Pitch (°)"))
            .changed();
        rot_changed |= ui
            .add(egui::Slider::new(&mut self.so3_rotation_deg[2], -180.0..=180.0).text("Roll (°)"))
            .changed();
        if rot_changed
            && matches!(
                self.selected_task,
                DownstreamTask::Equivariance | DownstreamTask::Semantic
            )
            && !self.inference_busy
        {
            self.trigger_inference();
        }

        // Tier-C External Provider Launcher (`jepa360-task-v1`)
        ui.separator();
        ui.collapsing("Tier-C External Provider (Tracks 8–10)", |ui| {
            let exe_text = self
                .provider_exe
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "Select local executable...".into());
            ui.small(exe_text);
            ui.horizontal(|ui| {
                if ui.button("Choose Provider...").clicked()
                    && let Some(p) = rfd::FileDialog::new().pick_file()
                {
                    self.provider_exe = Some(p);
                }
                if ui
                    .add_enabled(
                        !self.provider_running
                            && self.provider_exe.is_some()
                            && self.current_erp_512.is_some(),
                        egui::Button::new("Run Provider"),
                    )
                    .clicked()
                    && let (Some(exe), Some(erp)) = (&self.provider_exe, &self.current_erp_512)
                    && let Some(out_dir) = rfd::FileDialog::new()
                        .set_title("Choose NEW Output Folder for jepa360-run-v1")
                        .pick_folder()
                {
                    let run_dir = out_dir.join(format!(
                        "jepa360_ext_{}",
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_secs())
                            .unwrap_or(0)
                    ));
                    self.provider_log.clear();
                    self.provider_running = true;
                    self.worker.run_external_provider(
                        exe.clone(),
                        run_dir,
                        DownstreamTask::Detection,
                        erp.rgb.clone(),
                        erp.to_jepa_chw_f32(),
                        300,
                    );
                }
                if self.provider_running && ui.button("Cancel").clicked() {
                    self.worker.cancel_provider();
                }
            });
            if !self.provider_log.is_empty() {
                egui::ScrollArea::vertical()
                    .max_height(120.0)
                    .show(ui, |ui| {
                        ui.monospace(&self.provider_log);
                    });
            }
        });
    }

    fn ui_tab_metrics_export(&mut self, ui: &mut egui::Ui) {
        if let Some(out) = &self.last_task_output {
            ui.label(RichText::new(format!("Inference: {:.2} ms", out.inference_ms)).strong());

            if let Some(q) = &out.quality {
                ui.separator();
                ui.label(RichText::new("Spherical WS-PSNR / WS-SSIM").strong());
                egui::Grid::new("ws_psnr_grid")
                    .striped(true)
                    .show(ui, |ui| {
                        ui.label("Band");
                        ui.label("RGB PSNR");
                        ui.label("RGB SSIM");
                        ui.label("Luma PSNR");
                        ui.end_row();
                        let fmt = |v: Option<f64>| {
                            v.map(|d| format!("{d:.2} dB"))
                                .unwrap_or_else(|| "inf".into())
                        };
                        for (name, r, l) in [
                            ("All", q.rgb_all, q.luma_all),
                            ("0–30°", q.rgb_0_30, q.luma_0_30),
                            ("30–60°", q.rgb_30_60, q.luma_30_60),
                            ("60–90°", q.rgb_60_90, q.luma_60_90),
                        ] {
                            ui.label(name);
                            ui.monospace(fmt(r.ws_psnr_db));
                            ui.monospace(format!("{:.4}", r.ws_ssim));
                            ui.monospace(fmt(l.ws_psnr_db));
                            ui.end_row();
                        }
                    });
            }

            if let Some(eq) = &out.equivariance {
                ui.separator();
                ui.label(RichText::new("SO(3) Equivariance & Track 12").strong());
                ui.monospace(format!("Overall cos:     {:.5}", eq.overall_cosine));
                ui.monospace(format!("  0–30° cos:     {:.5}", eq.lat_0_30_cosine));
                ui.monospace(format!("  30–60° cos:    {:.5}", eq.lat_30_60_cosine));
                ui.monospace(format!("  60–90° cos:    {:.5}", eq.lat_60_90_cosine));
                ui.monospace(format!(
                    "Median ang err:  {:.2}°",
                    eq.median_angular_error_deg
                ));
                ui.monospace(format!("P90 ang err:     {:.2}°", eq.p90_angular_error_deg));
            }

            if let Some(hd) = &out.heading {
                ui.separator();
                ui.label(RichText::new("Track 13 Heading Recovery").strong());
                ui.monospace(format!(
                    "True / Pred: {:.1}° / {:.1}°",
                    hd.query_true_heading_deg, hd.predicted_heading_deg
                ));
                ui.monospace(format!(
                    "Error:       {:.2}° (cos={:.4})",
                    hd.angular_error_deg, hd.peak_cosine
                ));
            }

            if !out.scene_topk.is_empty() {
                ui.separator();
                ui.label(RichText::new("Track 4 Scene Top-K").strong());
                for (name, p) in &out.scene_topk {
                    ui.add(egui::ProgressBar::new(*p).text(format!("{name} {:.1}%", p * 100.0)));
                }
            }

            if !out.retrieval.is_empty() {
                ui.separator();
                ui.label(RichText::new("Track 14 Room Retrieval").strong());
                for m in &out.retrieval {
                    ui.monospace(format!("{:.4}  {}", m.cosine_similarity, m.label));
                }
            }
        } else if let Some([ra, rb]) = &self.compare_runs {
            ui.label(RichText::new("A/B Comparison Metrics").strong());
            let a_rgb = ra.jepa_rgb.as_deref().unwrap_or(&ra.rgb_erp);
            let b_rgb = rb.jepa_rgb.as_deref().unwrap_or(&rb.rgb_erp);
            if a_rgb.len() == b_rgb.len()
                && let Ok(q) = compute_spherical_quality(
                    ra.manifest.width as usize,
                    ra.manifest.height as usize,
                    a_rgb,
                    b_rgb,
                )
            {
                ui.monospace(format!(
                    "A vs B WS-PSNR: {:.2} dB  WS-SSIM: {:.4}",
                    q.rgb_all.ws_psnr_db.unwrap_or(99.0),
                    q.rgb_all.ws_ssim
                ));
            }
        } else {
            ui.label("Run a 360-JEPA task to populate metrics.");
        }

        ui.separator();
        ui.label(RichText::new("Export").strong());
        if ui.button("Export Neutral ERP PNG...").clicked()
            && let Some(erp) = &self.current_erp_512
            && let Some(dst) = rfd::FileDialog::new()
                .set_file_name("neutral_erp.png")
                .save_file()
            && let Some(img) =
                ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(erp.width, erp.height, erp.rgb.clone())
        {
            match img.save(&dst) {
                Ok(()) => self.status_banner = format!("Exported {}", dst.display()),
                Err(e) => self.error_banner = Some(format!("Export failed: {e}")),
            }
        }

        if ui
            .add_enabled(
                self.last_task_output.is_some() && self.current_erp_512.is_some(),
                egui::Button::new("Save jepa360-run-v1 Bundle..."),
            )
            .clicked()
            && let (Some(out), Some(erp)) = (&self.last_task_output, &self.current_erp_512)
            && let Some(parent) = rfd::FileDialog::new()
                .set_title("Choose Parent Directory for jepa360-run-v1")
                .pick_folder()
        {
            let run_dir = parent.join(format!("run_{}", out.task.slug()));
            let feat_bytes = serialize_features_safetensors(
                &out.cls_token,
                &out.patch_features_hwc,
                out.hidden_size,
                None,
                self.loaded_model_arch.as_deref().unwrap_or("vit-s"),
            )
            .ok();
            let head_label = out.head_status.label();
            let badge = self.media.as_ref().map(|m| m.calibration().badge());
            match save_run_bundle(
                &run_dir,
                &RunBundleWrite {
                    task: out.task.slug(),
                    model_id: self.loaded_model_id.as_deref().unwrap_or("unknown"),
                    arch: self.loaded_model_arch.as_deref().unwrap_or("vit-s"),
                    head_status: &head_label,
                    source_label: badge.as_deref(),
                    pts_us: self.current_frame.as_ref().map(|f| f.pts_us),
                    width: out.width,
                    height: out.height,
                    rgb_erp: &erp.rgb,
                    jepa_rgb: Some(&out.jepa_rgb),
                    depth_f32: out.depth_f32.as_deref().zip(out.depth_unit.as_deref()),
                    normal_f32: out.normal_f32.as_deref(),
                    semantic_u8: out
                        .semantic_u8
                        .as_deref()
                        .map(|s| (s, out.class_names.as_slice())),
                    features_bytes: feat_bytes.as_deref(),
                    overlays: Some(&out.overlays),
                    metrics: Some(&out.metrics_json),
                },
            ) {
                Ok(_) => {
                    self.status_banner = format!("Saved jepa360-run-v1 -> {}", run_dir.display())
                }
                Err(e) => self.error_banner = Some(format!("Save bundle failed: {e:#}")),
            }
        }

        if ui
            .add_enabled(
                self.last_task_output.is_some(),
                egui::Button::new("Save Features .safetensors..."),
            )
            .clicked()
            && let Some(out) = &self.last_task_output
            && let Some(dst) = rfd::FileDialog::new()
                .set_file_name("features.safetensors")
                .save_file()
        {
            match serialize_features_safetensors(
                &out.cls_token,
                &out.patch_features_hwc,
                out.hidden_size,
                None,
                self.loaded_model_arch.as_deref().unwrap_or("vit-s"),
            )
            .and_then(|bytes| Ok(std::fs::write(&dst, bytes)?))
            {
                Ok(()) => self.status_banner = format!("Saved features -> {}", dst.display()),
                Err(e) => self.error_banner = Some(format!("Save features failed: {e:#}")),
            }
        }
    }

    fn draw_bottom_timeline(&mut self, ui: &mut egui::Ui) {
        egui::Panel::bottom("studio_bottom_bar").show(ui, |ui| {
            if let Some(err) = &self.error_banner {
                ui.colored_label(Color32::from_rgb(255, 115, 115), err);
            }
            if let Some(media) = &self.media {
                if media.is_video() {
                    let duration_s = media.duration_s();
                    let cur_s = self
                        .current_frame
                        .as_ref()
                        .map(|f| f.pts_us as f64 / 1e6)
                        .unwrap_or(0.0);
                    let mut seek_s = cur_s;
                    let mut action_step: Option<isize> = None;
                    let mut toggle_play = false;
                    let mut save_bm = false;
                    let mut load_bm = false;

                    ui.horizontal(|ui| {
                        if ui
                            .button(if self.playing { "Pause" } else { "Play" })
                            .clicked()
                        {
                            toggle_play = true;
                        }
                        if ui.button("◀").clicked() {
                            action_step = Some(-1);
                        }
                        if ui.button("▶").clicked() {
                            action_step = Some(1);
                        }
                        let resp = ui.add(
                            egui::Slider::new(&mut seek_s, 0.0..=duration_s.max(0.01))
                                .text("s")
                                .fixed_decimals(3),
                        );
                        if resp.changed() {
                            self.playing = false;
                            self.video_stream = None;
                            let target_us = (seek_s * 1e6).round() as i64;
                            self.load_frame_at(self.current_frame_idx, Some(target_us));
                        }
                        if ui.button("Save Bookmark").clicked() {
                            save_bm = true;
                        }
                        if ui.button("Load Bookmark").clicked() {
                            load_bm = true;
                        }
                        ui.toggle_value(&mut self.show_sensor_drawer, "Sensors / Metadata");
                    });

                    if toggle_play {
                        self.playing = !self.playing;
                        if !self.playing {
                            self.video_stream = None;
                        }
                    }
                    if let Some(delta) = action_step {
                        self.playing = false;
                        self.video_stream = None;
                        let target = if delta < 0 {
                            self.current_frame_idx.saturating_sub(1)
                        } else {
                            self.current_frame_idx + 1
                        };
                        self.load_frame_at(target, None);
                    }
                    if save_bm
                        && let Some(f) = &self.current_frame
                        && let Some(dst) = rfd::FileDialog::new()
                            .set_file_name("bookmark.json")
                            .save_file()
                        && let Some(m) = &self.media
                    {
                        match m.save_bookmark(&dst, f.pts_us) {
                            Ok(()) => {
                                self.status_banner = format!("Saved bookmark -> {}", dst.display())
                            }
                            Err(e) => self.error_banner = Some(format!("Bookmark error: {e:#}")),
                        }
                    }
                    if load_bm
                        && let Some(src) = rfd::FileDialog::new()
                            .add_filter("Bookmark JSON", &["json"])
                            .pick_file()
                    {
                        let restored = self.media.as_ref().map(|m| m.restore_bookmark(&src));
                        match restored {
                            Some(Ok(us)) => self.load_frame_at(0, Some(us)),
                            Some(Err(e)) => {
                                self.error_banner = Some(format!("Restore bookmark: {e:#}"))
                            }
                            None => {}
                        }
                    }

                    if self.show_sensor_drawer {
                        self.draw_sensor_drawer(ui);
                    }
                } else {
                    // ImageSet / Run filmstrip bar
                    let count = media.item_count();
                    let mut chosen = None;
                    ui.horizontal(|ui| {
                        ui.label(format!("Samples ({count}):"));
                        egui::ScrollArea::horizontal().show(ui, |ui| {
                            ui.horizontal(|ui| {
                                for idx in 0..count.min(64) {
                                    if ui
                                        .selectable_label(
                                            self.current_frame_idx == idx,
                                            format!("#{idx}"),
                                        )
                                        .clicked()
                                    {
                                        chosen = Some(idx);
                                    }
                                }
                            });
                        });
                    });
                    if let Some(idx) = chosen {
                        self.load_frame_at(idx, None);
                    }
                }
            } else if let Some([ra, rb]) = &self.compare_runs {
                let mut swap_paths: Option<(PathBuf, PathBuf)> = None;
                ui.horizontal(|ui| {
                    ui.label(format!(
                        "Left (A): {} · {}  |  Right (B): {} · {}",
                        ra.manifest.model_id,
                        ra.manifest.task,
                        rb.manifest.model_id,
                        rb.manifest.task
                    ));
                    if ui.button("Swap A ↔ B").clicked() {
                        swap_paths = Some((rb.root.clone(), ra.root.clone()));
                    }
                });
                if let Some((b_root, a_root)) = swap_paths {
                    self.open_compare_runs(&b_root, &a_root);
                }
            } else {
                ui.label(&self.status_banner);
            }
        });
    }

    fn draw_sensor_drawer(&mut self, ui: &mut egui::Ui) {
        ui.separator();
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.sensor_drawer_raw, false, "Sensor Plots");
            ui.selectable_value(&mut self.sensor_drawer_raw, true, "Raw GPMF Metadata");
        });
        let Some(media) = &self.media else {
            return;
        };
        if !self.sensor_drawer_raw {
            if let Some(sensors) = media.sensors() {
                ui.small(sensors.summary());
                // Compact synchronized sparkline preview for Gyro & Accel
                let (rect, _) =
                    ui.allocate_exact_size(Vec2::new(ui.available_width(), 56.0), Sense::hover());
                let p = ui.painter();
                p.rect_filled(rect, 3.0, Color32::from_rgb(18, 22, 28));
                let series = &sensors.data[0]; // Gyro
                if series.points.len() >= 2 {
                    let t0 = series.points.first().unwrap()[0];
                    let t1 = series.points.last().unwrap()[0].max(t0 + 1.0);
                    let stride = (series.points.len() / 240).max(1);
                    let colors = [
                        Color32::from_rgb(245, 110, 110),
                        Color32::from_rgb(110, 235, 145),
                        Color32::from_rgb(100, 175, 250),
                    ];
                    for ch in 0..3 {
                        let pts: Vec<Pos2> = series
                            .points
                            .iter()
                            .step_by(stride)
                            .map(|row| {
                                let x =
                                    rect.left() + ((row[0] - t0) / (t1 - t0)) as f32 * rect.width();
                                let y = rect.center().y
                                    - (row[1 + ch] as f32 / 180.0).clamp(-1.0, 1.0)
                                        * (rect.height() * 0.45);
                                Pos2::new(x, y)
                            })
                            .collect();
                        p.add(egui::Shape::line(pts, Stroke::new(1.2, colors[ch])));
                    }
                    if let Some(f) = &self.current_frame {
                        let cur_ms = f.pts_us as f64 / 1000.0;
                        let px = rect.left()
                            + ((cur_ms - t0) / (t1 - t0)).clamp(0.0, 1.0) as f32 * rect.width();
                        p.line_segment(
                            [Pos2::new(px, rect.top()), Pos2::new(px, rect.bottom())],
                            Stroke::new(1.5, Color32::YELLOW),
                        );
                    }
                }
            } else {
                ui.small("No sensor telemetry decoded for this container.");
            }
        } else if let Some(movie) = media.video_movie() {
            let max_pkt = movie.packets.len().saturating_sub(1);
            ui.horizontal(|ui| {
                ui.label(format!("GPMF packets: {}", movie.packets.len()));
                if !movie.packets.is_empty() {
                    ui.add(
                        egui::Slider::new(&mut self.gpmf_packet_idx, 0..=max_pkt).text("packet"),
                    );
                }
            });
            if let Ok(fields) = media.read_gpmf_fields(self.gpmf_packet_idx) {
                egui::ScrollArea::vertical()
                    .max_height(100.0)
                    .show(ui, |ui| {
                        for f in fields.iter().take(40) {
                            ui.monospace(format!(
                                "{}/{} [{} x {}]: {}",
                                f.path,
                                f.tag,
                                f.count,
                                f.width,
                                f.text()
                            ));
                        }
                    });
            }
        }
    }

    fn draw_central_canvas(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::from_rgb(12, 15, 20)))
            .show(ui, |ui| {
                let rect = ui.available_rect_before_wrap();
                let resp = ui.allocate_rect(rect, Sense::click_and_drag());
                let aspect = (rect.width() / rect.height().max(1.0)) as f64;
                self.camera.camera.aspect = aspect;

                // Pointer interactions: Wipe divider drag, Shift+Click ray probe, pole-safe orbit drag, wheel zoom, double-click reset
                if resp.double_clicked() {
                    self.camera.reset();
                    self.zoom_anchor = None;
                }

                let shift_down = ui.input(|i| i.modifiers.shift);
                if resp.clicked()
                    && shift_down
                    && let Some(pos) = resp.interact_pointer_pos()
                {
                    let mut u = ((pos.x - rect.left()) / rect.width().max(1.0)) as f64;
                    let v = ((pos.y - rect.top()) / rect.height().max(1.0)) as f64;
                    if self.compare_mode == CompareMode::SideBySide {
                        u = if u < 0.5 { u * 2.0 } else { (u - 0.5) * 2.0 };
                    }
                    if let Some(ray) = self.camera.ray_for_uv(u, v) {
                        let (_, _, [eu, ev]) = ray_to_lon_lat_uv(ray);
                        self.ray_anchor_uv = [eu as f32, ev as f32];
                        self.selected_task = DownstreamTask::RaySimilarity;
                        if self.loaded_model_id.is_some() {
                            self.trigger_inference();
                        }
                    }
                }

                if resp.drag_started_by(egui::PointerButton::Primary)
                    && let Some(pos) = resp.interact_pointer_pos()
                {
                    let wipe_x = rect.left() + self.wipe_pos * rect.width();
                    if self.compare_mode == CompareMode::Wipe && (pos.x - wipe_x).abs() <= 14.0 {
                        self.dragging_wipe = true;
                    } else {
                        self.dragging_wipe = false;
                        self.drag_origin_uv = Some([
                            ((pos.x - rect.left()) / rect.width().max(1.0)) as f64,
                            ((pos.y - rect.top()) / rect.height().max(1.0)) as f64,
                        ]);
                        self.drag_origin_pose = Some(self.camera.pose);
                    }
                }
                if resp.dragged_by(egui::PointerButton::Primary)
                    && let Some(pos) = resp.interact_pointer_pos()
                {
                    if self.dragging_wipe {
                        self.wipe_pos =
                            ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.02, 0.98);
                    } else if let (Some(from_uv), Some(origin_pose)) =
                        (self.drag_origin_uv, self.drag_origin_pose)
                    {
                        let to_uv = [
                            ((pos.x - rect.left()) / rect.width().max(1.0)) as f64,
                            ((pos.y - rect.top()) / rect.height().max(1.0)) as f64,
                        ];
                        if let Ok(out) = panorama_drag_pose(
                            self.camera.camera,
                            origin_pose,
                            &PanoramaAdapter::equirectangular(),
                            from_uv,
                            to_uv,
                        ) && let Some(next_pose) = out.pose
                        {
                            self.camera.pose = next_pose;
                        }
                    }
                }
                if resp.drag_stopped() {
                    self.dragging_wipe = false;
                    self.drag_origin_uv = None;
                    self.drag_origin_pose = None;
                }

                if resp.hovered() {
                    let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll_y.abs() > 0.5 {
                        if self.camera.camera.avm {
                            self.camera.camera.avm_distance = (self.camera.camera.avm_distance
                                - scroll_y as f64 * 0.008)
                                .clamp(1.0, 8.0);
                        } else if !self.camera.camera.erp
                            && let Ok(res) = zoom_sphere_horizontal(
                                self.camera.camera.fov,
                                self.camera.camera.distortion,
                                self.camera.camera.aspect,
                                -scroll_y as f64 * 0.0015,
                                self.zoom_anchor,
                            )
                        {
                            self.camera.camera.fov = res[0];
                            self.camera.camera.distortion = res[1];
                            self.zoom_anchor = Some([res[2], res[3]]);
                        }
                    }
                }

                self.update_hover_probe(rect, resp.hover_pos());

                // Build Stage 1 + Stage 2 GPU callback packet
                let (packed_cal, stab_q, packed_sbs) = if let Some(media) = &self.media {
                    let cal = media.calibration();
                    let packed = cal
                        .direct
                        .pack_direct_storage(Some(self.seam_width))
                        .unwrap_or_else(|_| vec![0.0; 102]);
                    let stab = if self.stabilize {
                        self.current_frame
                            .as_ref()
                            .and_then(|f| cal.stabilization_quat_at(f.pts_us))
                    } else {
                        None
                    };
                    (
                        Arc::new(packed),
                        stab,
                        cal.is_side_by_side_single_track
                            || self
                                .current_frame
                                .as_ref()
                                .is_some_and(|f| f.packed_side_by_side),
                    )
                } else {
                    (Arc::new(vec![0.0; 102]), None, false)
                };

                let uniforms = ProjectionUniformsGpu::from_state(
                    &self.camera,
                    [rect.width(), rect.height()],
                    self.compare_mode,
                    self.wipe_pos,
                    self.overlay_alpha,
                    self.show_erp_grid,
                    self.has_jepa_texture,
                    packed_sbs,
                );
                let erp_size = if let Some(up) = &self.primary_upload {
                    if self.compare_runs.is_some() {
                        [up.width, up.height]
                    } else {
                        [1024, 512]
                    }
                } else {
                    [512, 256]
                };

                let cb = egui_wgpu::Callback::new_paint_callback(
                    rect,
                    StudioViewportCallback {
                        packet: ViewportRenderPacket {
                            uniforms,
                            stitch_params: StitchParams {
                                seam_width: self.seam_width,
                                swap_eyes: self.swap_eyes,
                                stabilization_quat: stab_q,
                                packed_side_by_side: packed_sbs,
                            },
                            packed_calibration: packed_cal,
                            needs_stitch_pass: self.primary_upload.is_some(),
                            erp_size,
                            primary_upload: self.primary_upload.clone(),
                            secondary_upload: self.secondary_upload.clone(),
                            jepa_upload: self.jepa_upload.clone(),
                        },
                    },
                );
                ui.painter().add(cb);

                // Vector overlays: cross-seam detections, skeletons, ray anchor
                let anchor_opt = (self.selected_task == DownstreamTask::RaySimilarity)
                    .then_some(self.ray_anchor_uv);
                paint_spherical_overlays(
                    ui.painter(),
                    rect,
                    &self.camera,
                    self.compare_mode,
                    &self.loaded_overlays,
                    anchor_opt,
                );

                // Wipe handle grip indicator
                if self.compare_mode == CompareMode::Wipe
                    && self.camera.preset != ProjectionPreset::RawDualEye
                {
                    let handle_center =
                        Pos2::new(rect.left() + self.wipe_pos * rect.width(), rect.center().y);
                    ui.painter().circle_filled(
                        handle_center,
                        11.0,
                        Color32::from_rgba_unmultiplied(24, 28, 36, 215),
                    );
                    ui.painter().circle_stroke(
                        handle_center,
                        11.0,
                        Stroke::new(2.0, Color32::from_rgb(250, 224, 90)),
                    );
                    ui.painter().text(
                        handle_center,
                        egui::Align2::CENTER_CENTER,
                        "↔",
                        egui::FontId::proportional(13.0),
                        Color32::from_rgb(250, 224, 90),
                    );
                }

                // Bottom floating pixel probe HUD bar
                if !self.hover_probe_text.is_empty() {
                    let hud_rect = Rect::from_min_max(
                        Pos2::new(rect.left() + 10.0, rect.bottom() - 28.0),
                        Pos2::new(rect.right() - 10.0, rect.bottom() - 6.0),
                    );
                    ui.painter().rect_filled(
                        hud_rect,
                        4.0,
                        Color32::from_rgba_unmultiplied(12, 16, 22, 195),
                    );
                    ui.painter().text(
                        hud_rect.left_center() + Vec2::new(8.0, 0.0),
                        egui::Align2::LEFT_CENTER,
                        &self.hover_probe_text,
                        egui::FontId::monospace(11.5),
                        Color32::from_rgb(220, 232, 245),
                    );
                }
            });
    }
}

impl eframe::App for StudioApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_worker();
        self.tick_video_playback();
        self.handle_shortcuts(&ctx);
        self.handle_dropped_files(&ctx);

        self.draw_top_toolbar(ui);
        self.draw_bottom_timeline(ui);
        self.draw_right_inspector(ui);
        self.draw_central_canvas(ui);

        if self.playing
            || self.inference_busy
            || self.downloading_model.is_some()
            || self.provider_running
        {
            ctx.request_repaint();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{INSPECTOR_DEFAULT_WIDTH, InferenceCadence, InspectorTab};

    const STUDIO_UI_SYMBOLS: &[char] = &['°', '±', '·', '×', 'Δ', 'α', '–', '↔', '▶', '◀'];

    #[test]
    fn builtin_fonts_cover_all_studio_ui_symbols() {
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(Default::default(), |ui| {
            ui.fonts_mut(|fonts| {
                for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                    let font_id = egui::FontId::new(14.0, family.clone());
                    for &ch in STUDIO_UI_SYMBOLS {
                        assert!(
                            fonts.has_glyph(&font_id, ch),
                            "missing glyph for {ch:?} (U+{:04X}) in {family:?}",
                            ch as u32
                        );
                    }
                }
            });
        });
        out.textures_delta.clear();
    }

    #[test]
    fn desktop_ui_labels_and_sources_are_english_only() {
        for tab in InspectorTab::ALL {
            let label = tab.label();
            assert!(!label.is_empty());
            assert!(
                label.is_ascii(),
                "inspector tab {tab:?} label must be ASCII English, got {label:?}"
            );
        }
        for cadence in InferenceCadence::ALL {
            let label = cadence.label();
            assert!(!label.is_empty());
            assert!(
                label.is_ascii(),
                "inference cadence {cadence:?} label must be ASCII English, got {label:?}"
            );
        }

        let desktop_sources = [
            ("src/lib.rs", include_str!("lib.rs")),
            ("src/studio.rs", include_str!("studio.rs")),
            ("src/viewport.rs", include_str!("viewport.rs")),
            ("src/worker.rs", include_str!("worker.rs")),
            (
                "src/bin/rime-360-jepa.rs",
                include_str!("bin/rime-360-jepa.rs"),
            ),
        ];
        for (path, src) in desktop_sources {
            for (line_idx, line) in src.lines().enumerate() {
                for ch in line.chars() {
                    assert!(
                        ch.is_ascii() || STUDIO_UI_SYMBOLS.contains(&ch),
                        "non-English or unlisted non-ASCII char {ch:?} (U+{:04X}) in {path}:{}",
                        ch as u32,
                        line_idx + 1
                    );
                }
            }
        }
    }

    #[test]
    fn inspector_tabs_fit_single_row_at_default_width() {
        let ctx = egui::Context::default();
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1440.0, 900.0),
            )),
            ..Default::default()
        };
        let mut active_tab = InspectorTab::Jepa;
        let mut tab_rects = Vec::new();
        let mut panel_rect = egui::Rect::NOTHING;
        let mut out = ctx.run_ui(raw, |ui| {
            let resp = egui::Panel::right("studio_inspector")
                .resizable(true)
                .default_size(INSPECTOR_DEFAULT_WIDTH)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for tab in InspectorTab::ALL {
                            let r = ui.selectable_value(&mut active_tab, tab, tab.label());
                            tab_rects.push((tab, r.rect));
                        }
                    });
                });
            panel_rect = resp.response.rect;
        });
        out.textures_delta.clear();

        assert_eq!(tab_rects.len(), InspectorTab::ALL.len());
        let first_top = tab_rects[0].1.top();
        for (tab, rect) in &tab_rects {
            assert!(
                (rect.top() - first_top).abs() < 1.0,
                "inspector tab {tab:?} wrapped onto a second row: top={} vs first_top={} (panel={panel_rect:?}, tabs={tab_rects:?})",
                rect.top(),
                first_top
            );
            assert!(
                rect.right() <= panel_rect.right(),
                "inspector tab {tab:?} overflowed right panel: right={} > panel_right={} (panel={panel_rect:?}, tabs={tab_rects:?})",
                rect.right(),
                panel_rect.right()
            );
        }
    }
}
