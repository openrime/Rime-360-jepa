//! `rime-360-jepa-pano`: Three-vendor panoramic calibration, Direct Stitch GPU/CPU neutral ERP tap,
//! RimeCut multi-projection camera, and unified `MediaSource`.

pub mod calibration;
pub mod camera;
pub mod media;
pub mod projection;
pub mod stitch;
pub mod telemetry_abi;

pub use calibration::{
    CalibrationOrigin, DirectCalibration, DualLensCalibration, LensProjectionModel,
    ResolvedCalibration, SourceKind, normalize_rimv_calibration, resolve_calibration,
    rimv_stabilization_correction,
};
pub use camera::{
    CameraState, CompareMode, OutputCamera, PanoramaAdapter, PanoramaPose, ProjectionPreset,
    UnifiedSphereCamera, lon_lat_deg_to_ray, panorama_drag_pose, ray_to_lon_lat_uv,
    sphere_camera_metrics, sphere_from_horizontal, zoom_sphere_horizontal,
};
pub use media::{DecodedSourceFrame, MediaSource, SyncedVideoReader};
pub use projection::{ProjectionRendererGpu, ProjectionUniformsGpu};
pub use stitch::{
    DirectStitchGpu, ErpImage, IMAGENET_MEAN, IMAGENET_STD, StitchParams, stitch_erp_cpu,
    upload_rgb8_texture, upload_rgba8_texture,
};
