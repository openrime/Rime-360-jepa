//! Multi-projection output camera ported from `openrime/RimeCut` (`output_camera.rs` + `constants.ts`).
//!
//! Includes `UnifiedSphereCamera`, `sphere_from_horizontal`, `sphere_camera_metrics`,
//! `zoom_sphere_horizontal`, `OutputCamera`, pole-safe `panorama_drag_pose`, all RimeCut
//! `ProjectionPreset`s (`Wide`, `UltraWide`, `Dewarp`, `LittlePlanet`, `Erp`, `Avm`, `RawDualEye`),
//! and the 5 synchronized `CompareMode`s (`Rgb`, `Jepa360`, `Wipe`, `SideBySide`, `Overlay`).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

/// Projection preset matching `openrime/RimeCut` `PANORAMA_PRESETS` plus `RawDualEye`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProjectionPreset {
    Wide,
    UltraWide,
    Dewarp,
    LittlePlanet,
    Erp,
    Avm,
    RawDualEye,
}

impl ProjectionPreset {
    pub const ALL: [Self; 7] = [
        Self::Wide,
        Self::UltraWide,
        Self::Dewarp,
        Self::LittlePlanet,
        Self::Erp,
        Self::Avm,
        Self::RawDualEye,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Wide => "Wide",
            Self::UltraWide => "Ultra-Wide",
            Self::Dewarp => "Dewarp",
            Self::LittlePlanet => "Planet",
            Self::Erp => "ERP",
            Self::Avm => "AVM",
            Self::RawDualEye => "Raw",
        }
    }

    pub fn from_cli_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "wide" => Some(Self::Wide),
            "ultra-wide" | "ultrawide" => Some(Self::UltraWide),
            "dewarp" => Some(Self::Dewarp),
            "little-planet" | "littleplanet" | "planet" => Some(Self::LittlePlanet),
            "erp" | "equirectangular" => Some(Self::Erp),
            "avm" => Some(Self::Avm),
            "raw" | "raw-dual-eye" | "dual-eye" => Some(Self::RawDualEye),
            _ => None,
        }
    }

    pub fn default_state(self, aspect: f64) -> CameraState {
        let aspect = aspect.max(0.1);
        match self {
            Self::Wide => CameraState {
                preset: self,
                camera: OutputCamera {
                    erp: false,
                    avm: false,
                    avm_distance: 4.0,
                    fov: 142.39687295379153,
                    distortion: 0.6,
                    aspect,
                },
                pose: PanoramaPose {
                    pan: 0.0,
                    tilt: 0.0,
                    roll: 0.0,
                },
            },
            Self::UltraWide => CameraState {
                preset: self,
                camera: OutputCamera {
                    erp: false,
                    avm: false,
                    avm_distance: 4.0,
                    fov: 158.92128505387845,
                    distortion: 0.5,
                    aspect,
                },
                pose: PanoramaPose {
                    pan: 0.0,
                    tilt: 0.0,
                    roll: 0.0,
                },
            },
            Self::Dewarp => CameraState {
                preset: self,
                camera: OutputCamera {
                    erp: false,
                    avm: false,
                    avm_distance: 4.0,
                    fov: 131.45258319794377,
                    distortion: 0.2,
                    aspect,
                },
                pose: PanoramaPose {
                    pan: 0.0,
                    tilt: 0.0,
                    roll: 0.0,
                },
            },
            Self::LittlePlanet => CameraState {
                preset: self,
                camera: OutputCamera {
                    erp: false,
                    avm: false,
                    avm_distance: 4.0,
                    fov: 311.26221411633003,
                    distortion: 1.0,
                    aspect,
                },
                pose: PanoramaPose {
                    pan: 0.0,
                    tilt: 90.0,
                    roll: 0.0,
                },
            },
            Self::Erp => CameraState {
                preset: self,
                camera: OutputCamera {
                    erp: true,
                    avm: false,
                    avm_distance: 4.0,
                    fov: 360.0,
                    distortion: 0.0,
                    aspect,
                },
                pose: PanoramaPose {
                    pan: 0.0,
                    tilt: 0.0,
                    roll: 0.0,
                },
            },
            Self::Avm => CameraState {
                preset: self,
                camera: OutputCamera {
                    erp: false,
                    avm: true,
                    avm_distance: 4.0,
                    fov: 100.0,
                    distortion: 0.0,
                    aspect,
                },
                pose: PanoramaPose {
                    pan: 0.0,
                    tilt: 30.0,
                    roll: 0.0,
                },
            },
            Self::RawDualEye => CameraState {
                preset: self,
                camera: OutputCamera {
                    erp: true,
                    avm: false,
                    avm_distance: 4.0,
                    fov: 360.0,
                    distortion: 0.0,
                    aspect,
                },
                pose: PanoramaPose {
                    pan: 0.0,
                    tilt: 0.0,
                    roll: 0.0,
                },
            },
        }
    }
}

/// Synchronized dual-channel display comparison modes (100% locked rays across projections).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CompareMode {
    Rgb,
    Jepa360,
    Wipe,
    SideBySide,
    Overlay,
}

impl CompareMode {
    pub const ALL: [Self; 5] = [
        Self::Rgb,
        Self::Jepa360,
        Self::Wipe,
        Self::SideBySide,
        Self::Overlay,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Rgb => "RGB",
            Self::Jepa360 => "JEPA",
            Self::Wipe => "Wipe",
            Self::SideBySide => "Split",
            Self::Overlay => "Overlay",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Rgb => Self::Jepa360,
            Self::Jepa360 => Self::Wipe,
            Self::Wipe => Self::SideBySide,
            Self::SideBySide => Self::Overlay,
            Self::Overlay => Self::Rgb,
        }
    }

    pub fn gpu_id(self) -> u32 {
        match self {
            Self::Rgb => 0,
            Self::Jepa360 => 1,
            Self::Wipe => 2,
            Self::SideBySide => 3,
            Self::Overlay => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraState {
    pub preset: ProjectionPreset,
    pub camera: OutputCamera,
    pub pose: PanoramaPose,
}

impl CameraState {
    pub fn reset(&mut self) {
        let aspect = self.camera.aspect;
        *self = self.preset.default_state(aspect);
    }

    /// World unit ray in canonical `+X right, +Y down, +Z forward` ERP frame for viewport `(u, v)`.
    pub fn ray_for_uv(&self, u: f64, v: f64) -> Option<[f64; 3]> {
        if self.preset == ProjectionPreset::RawDualEye {
            return None;
        }
        let view = pose_to_matrix(self.pose, 1.0);
        self.camera.direction_with_view(u, v, &view, 1.0)
    }

    /// Projects a canonical world unit ray onto viewport `(u, v) in [0, 1]^2`.
    pub fn project_ray(&self, dir: [f64; 3]) -> Option<[f64; 2]> {
        if self.preset == ProjectionPreset::RawDualEye {
            return None;
        }
        let view = pose_to_matrix(self.pose, 1.0);
        self.camera.point_with_view(dir, &view, 1.0)
    }
}

/// Converts `(lon_deg, lat_deg)` (`lon` in `[-180, 180)`, `lat` in `[-90, 90]` where `+90` is south/+Y down)
/// into a canonical ERP ray `[sin(lon)*cos(lat), sin(lat), cos(lon)*cos(lat)]`.
pub fn lon_lat_deg_to_ray(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
    let lon = lon_deg.to_radians();
    let lat = lat_deg.to_radians();
    [lon.sin() * lat.cos(), lat.sin(), lon.cos() * lat.cos()]
}

/// Converts a canonical ERP ray `[x, y, z]` to `(lon_deg, lat_deg)` and ERP UV `(u, v)`.
pub fn ray_to_lon_lat_uv(dir: [f64; 3]) -> (f64, f64, [f64; 2]) {
    let norm = dir[0].hypot(dir[1]).hypot(dir[2]).max(1e-12);
    let [x, y, z] = [dir[0] / norm, dir[1] / norm, dir[2] / norm];
    let lon = x.atan2(z);
    let lat = y.clamp(-1.0, 1.0).asin();
    let u = (lon / (2.0 * PI) + 0.5).rem_euclid(1.0);
    let v = (lat / PI + 0.5).clamp(0.0, 1.0);
    (lon.to_degrees(), lat.to_degrees(), [u, v])
}

// ── RimeCut `output_camera.rs` exact math ───────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnifiedSphereCamera {
    pub view_fov: f64,
    pub distortion: f64,
    pub aspect: f64,
}

impl UnifiedSphereCamera {
    pub fn validate(self) -> Result<Self, &'static str> {
        if !self.view_fov.is_finite() || self.view_fov <= 0.0 || self.view_fov >= 180.0 {
            return Err("internal sphere viewFov must be finite and in (0, 180)");
        }
        if !self.distortion.is_finite() || !(0.0..=1.0).contains(&self.distortion) {
            return Err("sphere camera distortion must be finite and within 0..1");
        }
        if !self.aspect.is_finite() || self.aspect <= 0.0 {
            return Err("sphere camera aspect must be finite and positive");
        }
        Ok(self)
    }

    pub fn scale(self) -> f64 {
        (self.view_fov.to_radians() * 0.5).tan()
    }

    pub fn direction(self, u: f64, v: f64) -> Option<[f64; 3]> {
        self.validate().ok()?;
        if !u.is_finite() || !v.is_finite() {
            return None;
        }
        let scale = self.scale();
        let x = (2.0 * u - 1.0) * self.aspect * scale;
        let y = (2.0 * v - 1.0) * scale;
        let r2 = x * x + y * y;
        if !r2.is_finite() {
            return None;
        }
        let e = self.distortion;
        let lambda = (e + (1.0 + (1.0 - e * e) * r2).sqrt()) / (1.0 + r2);
        Some([lambda * x, lambda * y, lambda - e])
    }

    pub fn point(self, direction: [f64; 3]) -> Option<[f64; 2]> {
        self.validate().ok()?;
        let norm = direction[0].hypot(direction[1]).hypot(direction[2]);
        if !norm.is_finite() || norm <= 0.0 {
            return None;
        }
        let [x, y, z] = direction.map(|v| v / norm);
        let denom = z + self.distortion;
        if denom <= 0.0 {
            return None;
        }
        let scale = self.scale();
        let u = (x / denom / (self.aspect * scale) + 1.0) * 0.5;
        let v = (y / denom / scale + 1.0) * 0.5;
        if !u.is_finite()
            || !v.is_finite()
            || !(-1e-9..=1.0 + 1e-9).contains(&u)
            || !(-1e-9..=1.0 + 1e-9).contains(&v)
        {
            return None;
        }
        Some([u, v])
    }

    pub fn coverage(self) -> Result<[f64; 3], &'static str> {
        self.validate()?;
        let angle = |u, v| {
            self.direction(u, v)
                .map(|[x, y, z]| 2.0 * x.hypot(y).atan2(z).to_degrees())
                .ok_or("sphere camera image-plane extent is not finite")
        };
        Ok([angle(1.0, 0.5)?, angle(0.5, 1.0)?, angle(1.0, 1.0)?])
    }
}

const SPHERE_MIN_PLANE_ANGLE: f64 = 1.0;
const SPHERE_MAX_PLANE_ANGLE: f64 = 179.5;
const SPHERE_MIN_VIEW_ANGLE: f64 = 20.0;
const SPHERE_MAX_VIEW_ANGLE: f64 = 150.0;

pub fn sphere_from_horizontal(
    fov: f64,
    distortion: f64,
    aspect: f64,
) -> Result<UnifiedSphereCamera, &'static str> {
    if !fov.is_finite()
        || !(1.0 - 1e-9..=359.0 + 1e-9).contains(&fov)
        || !distortion.is_finite()
        || !(0.0..=1.0).contains(&distortion)
        || !aspect.is_finite()
        || aspect <= 0.0
    {
        return Err(
            "sphere camera requires finite HFOV 1..359, distortion 0..1 and positive aspect",
        );
    }
    let theta = fov.to_radians() * 0.5;
    let denom = theta.cos() + distortion;
    if denom <= 0.0 {
        return Err("HFOV unreachable at this distortion");
    }
    let extent = theta.sin() / denom;
    let plane_angle = 2.0 * extent.atan().to_degrees();
    if !(SPHERE_MIN_PLANE_ANGLE - 1e-8..=SPHERE_MAX_PLANE_ANGLE + 1e-8).contains(&plane_angle) {
        return Err("HFOV/distortion exceeds finite sphere projection domain");
    }
    UnifiedSphereCamera {
        view_fov: 2.0 * (extent / aspect).atan().to_degrees(),
        distortion,
        aspect,
    }
    .validate()
}

pub fn sphere_camera_metrics(
    fov: f64,
    distortion: f64,
    aspect: f64,
) -> Result<[f64; 8], &'static str> {
    let camera = sphere_from_horizontal(fov, distortion, aspect)?;
    let extent_min = (aspect * (SPHERE_MIN_VIEW_ANGLE.to_radians() * 0.5).tan())
        .max((SPHERE_MIN_PLANE_ANGLE.to_radians() * 0.5).tan());
    let extent_max = (aspect * (SPHERE_MAX_VIEW_ANGLE.to_radians() * 0.5).tan())
        .min((SPHERE_MAX_PLANE_ANGLE.to_radians() * 0.5).tan());
    let coverage = |extent: f64, e: f64| {
        UnifiedSphereCamera {
            view_fov: 2.0 * extent.atan().to_degrees(),
            distortion: e,
            aspect: 1.0,
        }
        .coverage()
        .map(|v| v[0].clamp(1.0, 359.0))
    };
    let theta = fov.to_radians() * 0.5;
    let min_e = (theta.sin() / extent_max - theta.cos()).max(0.0);
    let max_e = (theta.sin() / extent_min - theta.cos()).min(1.0);
    let min_e = if min_e <= 1.0 + 1e-12 {
        min_e.min(1.0)
    } else {
        min_e
    };
    let max_e = if max_e >= -1e-12 {
        max_e.max(0.0)
    } else {
        max_e
    };
    Ok([
        camera.view_fov,
        coverage(extent_min, distortion)?,
        coverage(extent_max, distortion)?,
        min_e,
        max_e,
        camera.scale() * aspect,
        coverage(extent_min, 0.0)?,
        coverage(extent_max, 1.0)?,
    ])
}

pub fn zoom_sphere_horizontal(
    fov: f64,
    distortion: f64,
    aspect: f64,
    delta: f64,
    anchor: Option<[f64; 2]>,
) -> Result<[f64; 4], &'static str> {
    sphere_from_horizontal(fov, distortion, aspect)?;
    if !delta.is_finite() {
        return Err("zoom delta must be finite");
    }
    let anchor = anchor
        .filter(|a| sphere_from_horizontal(a[0], a[1], aspect).is_ok())
        .unwrap_or([fov, distortion]);
    let origin = sphere_from_horizontal(anchor[0], anchor[1], aspect)?;
    let span = SPHERE_MAX_VIEW_ANGLE - SPHERE_MIN_VIEW_ANGLE;
    let minimum = SPHERE_MIN_VIEW_ANGLE.min(origin.view_fov);
    let maximum = SPHERE_MAX_VIEW_ANGLE.max(origin.view_fov);
    let lower = if origin.view_fov < SPHERE_MIN_VIEW_ANGLE {
        0.0
    } else {
        ((minimum - origin.view_fov) / span).min(-origin.distortion)
    };
    let upper = if origin.view_fov > SPHERE_MAX_VIEW_ANGLE {
        0.0
    } else {
        ((maximum - origin.view_fov) / span).max(1.0 - origin.distortion)
    };
    let sample = |position: f64| -> Result<[f64; 2], &'static str> {
        let lens = UnifiedSphereCamera {
            view_fov: (origin.view_fov + span * position).clamp(minimum, maximum),
            distortion: (origin.distortion + position).clamp(0.0, 1.0),
            aspect,
        };
        Ok([lens.coverage()?[0].clamp(1.0, 359.0), lens.distortion])
    };
    let (mut lo, mut hi) = (lower, upper);
    for _ in 0..56 {
        let mid = (lo + hi) * 0.5;
        if sample(mid)?[0] < fov {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let position = (lo + hi) * 0.5;
    if (sample(position)?[1] - distortion).abs() > 1e-8 {
        return zoom_sphere_horizontal(fov, distortion, aspect, delta, None);
    }
    let next = sample((position + delta).clamp(lower, upper))?;
    Ok([next[0], next[1], anchor[0], anchor[1]])
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputCamera {
    pub erp: bool,
    #[serde(default)]
    pub avm: bool,
    #[serde(rename = "avmDistance", default = "default_avm_distance")]
    pub avm_distance: f64,
    #[serde(default)]
    pub fov: f64,
    #[serde(default)]
    pub distortion: f64,
    pub aspect: f64,
}

pub fn default_avm_distance() -> f64 {
    4.0
}

const AVM_SOURCE: [f64; 3] = [0.0, -1.5, 0.0];
const AVM_MAX_DISTANCE: f64 = 4096.0;
const MAT3_IDENTITY: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

fn normalize_vector(v: [f64; 3]) -> Option<[f64; 3]> {
    let norm = v[0].hypot(v[1]).hypot(v[2]);
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    Some(v.map(|c| c / norm))
}

fn bowl_intersection(eye: [f64; 3], ray: [f64; 3]) -> Option<[f64; 3]> {
    let ray = normalize_vector(ray)?;
    let residual = |t: f64| {
        let x = eye[0] + t * ray[0];
        let y = eye[1] + t * ray[1];
        let z = eye[2] + t * ray[2];
        y + 0.08 * (x.hypot(z) - 4.0).max(0.0).powi(2)
    };
    if !residual(0.0).is_finite() || residual(0.0) >= 0.0 {
        return None;
    }
    let mut high = 1.0;
    while high < AVM_MAX_DISTANCE && residual(high) < 0.0 {
        high *= 2.0;
    }
    if !residual(high).is_finite() || residual(high) < 0.0 {
        return None;
    }
    let mut low = 0.0;
    for _ in 0..40 {
        let mid = (low + high) * 0.5;
        if residual(mid) < 0.0 {
            low = mid;
        } else {
            high = mid;
        }
    }
    let t = (low + high) * 0.5;
    Some(std::array::from_fn(|i| eye[i] + t * ray[i]))
}

impl OutputCamera {
    pub fn validate(self) -> Result<Self, &'static str> {
        if !self.aspect.is_finite() || self.aspect <= 0.0 {
            return Err("output camera aspect must be finite and positive");
        }
        if self.erp && self.avm {
            return Err("output camera cannot be both ERP and AVM");
        }
        if self.avm && (!self.avm_distance.is_finite() || !(1.0..=8.0).contains(&self.avm_distance))
        {
            return Err("AVM camera distance must be within 1..8 metres");
        }
        if self.avm && (!self.fov.is_finite() || !(1.0..=180.0).contains(&self.fov)) {
            return Err("AVM camera requires HFOV 1..180");
        }
        if !self.erp && !self.avm {
            self.sphere()?;
        }
        Ok(self)
    }

    pub fn sphere(self) -> Result<UnifiedSphereCamera, &'static str> {
        sphere_from_horizontal(self.fov, self.distortion, self.aspect)
    }

    pub fn sphere_plane_scale(self) -> f64 {
        if self.erp || self.avm {
            self.fov.to_radians()
        } else {
            sphere_camera_metrics(self.fov, self.distortion, 1.0)
                .map(|m| m[5])
                .unwrap_or(1.0)
        }
    }

    fn effective_fov(self) -> f64 {
        if self.fov <= 150.0 {
            self.fov
        } else {
            150.0 + (self.fov - 150.0) * (2.0 / 3.0)
        }
    }

    pub fn view_ray(self, u: f64, v: f64) -> Option<[f64; 3]> {
        self.validate().ok()?;
        if !u.is_finite() || !v.is_finite() {
            return None;
        }
        if self.erp {
            let lon = (u - 0.5) * 2.0 * PI;
            let lat = (v - 0.5) * PI;
            return Some([lon.sin() * lat.cos(), lat.sin(), lon.cos() * lat.cos()]);
        }
        let x = 2.0 * u - 1.0;
        let y = (2.0 * v - 1.0) / self.aspect;
        if self.avm {
            let scale = (self.effective_fov().to_radians() * 0.5).tan();
            return normalize_vector([x * scale, y * scale, 1.0]);
        }
        self.sphere().ok()?.direction(u, v)
    }

    pub fn direction_with_view(
        self,
        u: f64,
        v: f64,
        view: &[f64; 9],
        pan_direction: f64,
    ) -> Option<[f64; 3]> {
        let ray = mat3_vec(view, self.view_ray(u, v)?);
        if !self.avm {
            return normalize_vector(ray);
        }
        if pan_direction != 1.0 && pan_direction != -1.0 {
            return None;
        }
        let point = bowl_intersection([0.0, -2.5, -self.avm_distance * pan_direction], ray)?;
        normalize_vector(std::array::from_fn(|i| point[i] - AVM_SOURCE[i]))
    }

    pub fn avm_view_direction(self, direction: [f64; 3], pan_direction: f64) -> Option<[f64; 3]> {
        self.validate().ok()?;
        if !self.avm || (pan_direction != 1.0 && pan_direction != -1.0) {
            return None;
        }
        let point = bowl_intersection(AVM_SOURCE, direction)?;
        let eye = [0.0, -2.5, -self.avm_distance * pan_direction];
        let ray = normalize_vector(std::array::from_fn(|i| point[i] - eye[i]))?;
        let visible = bowl_intersection(eye, ray)?;
        let err = (visible[0] - point[0])
            .hypot(visible[1] - point[1])
            .hypot(visible[2] - point[2]);
        if err > 1e-7 * (1.0 + point[0].hypot(point[1]).hypot(point[2])) {
            return None;
        }
        Some(ray)
    }

    pub fn point_with_view(
        self,
        direction: [f64; 3],
        view: &[f64; 9],
        pan_direction: f64,
    ) -> Option<[f64; 2]> {
        if !self.avm {
            return self.point(mat3_vec(&mat3_transpose(view), direction));
        }
        let ray = self.avm_view_direction(direction, pan_direction)?;
        let [x, y, z] = mat3_vec(&mat3_transpose(view), ray);
        if !z.is_finite() || z <= 1e-12 {
            return None;
        }
        let scale = (self.effective_fov().to_radians() * 0.5).tan();
        let u = (x / z / scale + 1.0) * 0.5;
        let v = (y / z / scale * self.aspect + 1.0) * 0.5;
        if !(-1e-9..=1.0 + 1e-9).contains(&u) || !(-1e-9..=1.0 + 1e-9).contains(&v) {
            return None;
        }
        Some([u, v])
    }

    pub fn point(self, d: [f64; 3]) -> Option<[f64; 2]> {
        if self.avm {
            return self.point_with_view(d, &MAT3_IDENTITY, 1.0);
        }
        self.validate().ok()?;
        let norm = d[0].hypot(d[1]).hypot(d[2]);
        if !norm.is_finite() || norm == 0.0 {
            return None;
        }
        let [x, y, z] = d.map(|n| n / norm);
        if self.erp {
            if x.hypot(z) < 1e-14 {
                return None;
            }
            return Some([
                (x.atan2(z) / (2.0 * PI) + 0.5).rem_euclid(1.0),
                y.clamp(-1.0, 1.0).asin() / PI + 0.5,
            ]);
        }
        self.sphere().ok()?.point([x, y, z])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PanoramaPose {
    pub pan: f64,
    pub tilt: f64,
    pub roll: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PanoramaAdapter {
    #[serde(rename = "panDirection")]
    pub pan_direction: f64,
    #[serde(rename = "preView")]
    pub pre_view: Option<[f64; 9]>,
}

impl PanoramaAdapter {
    pub fn equirectangular() -> Self {
        Self {
            pan_direction: 1.0,
            pre_view: Some(MAT3_IDENTITY),
        }
    }

    pub fn fisheye() -> Self {
        Self {
            pan_direction: 1.0,
            pre_view: Some([-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        }
    }

    pub fn double_sphere() -> Self {
        Self {
            pan_direction: -1.0,
            pre_view: Some(MAT3_IDENTITY),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PanoramaStatus {
    Pose,
    NoChange,
    Reset,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PanoramaDragOutput {
    pub status: PanoramaStatus,
    pub pose: Option<PanoramaPose>,
    pub reset_anchor: Option<bool>,
}

pub fn pose_to_matrix(pose: PanoramaPose, pan_direction: f64) -> [f64; 9] {
    let sign = if pan_direction < 0.0 { -1.0 } else { 1.0 };
    let yaw = pose.pan.to_radians() * sign + if sign < 0.0 { PI } else { 0.0 };
    let pitch = pose.tilt.to_radians();
    let roll = pose.roll.to_radians();
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sr, cr) = roll.sin_cos();
    [
        cy * cr - sy * sp * sr,
        cy * sr + sy * sp * cr,
        -sy * cp,
        -cp * sr,
        cp * cr,
        sp,
        sy * cr + cy * sp * sr,
        sy * sr - cy * sp * cr,
        cy * cp,
    ]
}

pub fn mat3_mul(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut out = [0.0; 9];
    for row in 0..3 {
        for col in 0..3 {
            out[row * 3 + col] = (0..3).map(|k| a[row * 3 + k] * b[k * 3 + col]).sum();
        }
    }
    out
}

pub fn mat3_vec(m: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

pub fn mat3_transpose(m: &[f64; 9]) -> [f64; 9] {
    [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}

fn validate_adapter(adapter: &PanoramaAdapter) -> Result<[f64; 9], &'static str> {
    if adapter.pan_direction != 1.0 && adapter.pan_direction != -1.0 {
        return Err("panDirection must be 1 or -1");
    }
    let basis = adapter.pre_view.unwrap_or(MAT3_IDENTITY);
    if basis.iter().any(|v| !v.is_finite()) {
        return Err("preView matrix must be finite");
    }
    Ok(basis)
}

/// Pole-safe spherical drag gesture matching `openrime/RimeCut::panorama_drag_pose`.
pub fn panorama_drag_pose(
    camera: OutputCamera,
    pose: PanoramaPose,
    adapter: &PanoramaAdapter,
    from_uv: [f64; 2],
    to_uv: [f64; 2],
) -> Result<PanoramaDragOutput, &'static str> {
    camera.validate()?;
    let basis = validate_adapter(adapter)?;
    if from_uv.iter().chain(to_uv.iter()).any(|v| !v.is_finite()) {
        return Err("UV coordinates must be finite");
    }
    if from_uv == to_uv {
        return Ok(PanoramaDragOutput {
            status: PanoramaStatus::NoChange,
            pose: Some(pose),
            reset_anchor: None,
        });
    }
    if camera.avm {
        let view = mat3_mul(&pose_to_matrix(pose, adapter.pan_direction), &basis);
        if camera
            .direction_with_view(from_uv[0], from_uv[1], &view, adapter.pan_direction)
            .is_none()
        {
            return Ok(PanoramaDragOutput {
                status: PanoramaStatus::Reset,
                pose: None,
                reset_anchor: Some(true),
            });
        }
    }
    let angles = |uv: [f64; 2]| -> Result<[f64; 2], &'static str> {
        if camera.erp {
            return Ok([(uv[0] - 0.5) * 2.0 * PI, (uv[1] - 0.5) * PI]);
        }
        let h = camera
            .view_ray(uv[0], 0.5)
            .ok_or("horizontal ruler invalid")?;
        let v = camera
            .view_ray(0.5, uv[1])
            .ok_or("vertical ruler invalid")?;
        Ok([h[0].atan2(h[2]), v[1].atan2(v[2])])
    };
    let from = angles(from_uv)?;
    let to = angles(to_uv)?;
    let intent = mat3_vec(&basis, [to[0] - from[0], to[1] - from[1], 0.0]);
    let (sr, cr) = pose.roll.to_radians().sin_cos();
    let horizontal = cr * intent[0] + sr * intent[1];
    let vertical = -sr * intent[0] + cr * intent[1];
    let inner = 5.0_f64.to_radians().sin();
    let outer = 15.0_f64.to_radians().sin();
    let progress = ((pose.tilt.to_radians().cos().abs() - inner) / (outer - inner)).clamp(0.0, 1.0);
    let yaw_gain = progress * progress * (3.0 - 2.0 * progress);
    let next = PanoramaPose {
        pan: pose.pan + horizontal.to_degrees() * yaw_gain * adapter.pan_direction,
        tilt: (pose.tilt - vertical.to_degrees()).clamp(-90.0, 90.0),
        roll: pose.roll,
    };
    if camera.avm {
        let view = mat3_mul(&pose_to_matrix(next, adapter.pan_direction), &basis);
        if camera
            .direction_with_view(to_uv[0], to_uv[1], &view, adapter.pan_direction)
            .is_none()
        {
            return Ok(PanoramaDragOutput {
                status: PanoramaStatus::Reset,
                pose: None,
                reset_anchor: Some(true),
            });
        }
    }
    Ok(PanoramaDragOutput {
        status: if next == pose {
            PanoramaStatus::NoChange
        } else {
            PanoramaStatus::Pose
        },
        pose: Some(next),
        reset_anchor: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_presets_validate_and_roundtrip_center_ray() {
        for preset in ProjectionPreset::ALL {
            if preset == ProjectionPreset::RawDualEye {
                continue;
            }
            let st = preset.default_state(16.0 / 9.0);
            st.camera.validate().expect("preset camera valid");
            let ray = st.ray_for_uv(0.5, 0.5).expect("center ray");
            let norm = ray[0].hypot(ray[1]).hypot(ray[2]);
            assert!((norm - 1.0).abs() < 1e-6);
            let uv = st.project_ray(ray).expect("inverse projection");
            assert!(
                (uv[0] - 0.5).abs() < 1e-4 && (uv[1] - 0.5).abs() < 1e-4,
                "{preset:?} -> {uv:?}"
            );
        }
    }

    #[test]
    fn pole_drag_suppresses_yaw_spin() {
        let st = ProjectionPreset::LittlePlanet.default_state(16.0 / 9.0);
        let out = panorama_drag_pose(
            st.camera,
            st.pose, // tilt = 90° (pole)
            &PanoramaAdapter::equirectangular(),
            [0.4, 0.5],
            [0.6, 0.5],
        )
        .unwrap();
        let next = out.pose.unwrap();
        assert!(
            (next.pan - st.pose.pan).abs() < 1e-9,
            "pole drag must dampen yaw"
        );
    }

    #[test]
    fn zoom_sphere_roundtrips_reversibly() {
        let st = ProjectionPreset::Wide.default_state(16.0 / 9.0);
        let out =
            zoom_sphere_horizontal(st.camera.fov, st.camera.distortion, 16.0 / 9.0, 0.2, None)
                .unwrap();
        assert!(out[0] > st.camera.fov);
        let back = zoom_sphere_horizontal(out[0], out[1], 16.0 / 9.0, -0.2, Some([out[2], out[3]]))
            .unwrap();
        assert!((back[0] - st.camera.fov).abs() < 1e-6);
        assert!((back[1] - st.camera.distortion).abs() < 1e-6);
    }
}
