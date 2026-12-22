//! `rime-360-jepa-core`: Pure compute library for 360-JEPA (zero UI, zero FFmpeg coupling).
//!
//! Designed for ecosystem reuse by external crates (such as `openrime/RimeCut`), operating solely
//! on canonical equirectangular (ERP) images and feature tensors.

pub mod catalog;
pub mod gguf;
pub mod metrics;
pub mod provider;
pub mod run_bundle;
pub mod shim;
pub mod tasks;

pub use catalog::{
    DiscoveredHead, DiscoveredModel, DownloadProgress, ModelCatalog, ModelOrigin,
    PretrainedModelEntry, download_catalog_model, list_available_models, list_local_heads,
    load_catalog, resolve_model_path, resolve_models_root,
};
pub use gguf::{
    GGUF_MAGIC, GgufFile, GgufMetaValue, GgufTensorInfo, is_gguf_path, load_vit_weights_from_gguf,
    load_vit_weights_from_gguf_bytes,
};
pub use jepa360_core::{ComputeTier, JepaError, JepaGpu, StageProfile, VitArch, VitWeights};
pub use metrics::{
    BandMetrics, SphericalQualityReport, amplified_residual_rgb, compute_spherical_quality,
    euler_zyx_f32, transpose_3x3_f32,
};
pub use provider::{
    ProviderLaunch, ProviderRequestV1, ProviderResponseV1, TASK_PROVIDER_PROTOCOL,
    run_external_provider,
};
pub use run_bundle::{
    CircularBBox, LoadedRunBundle, OverlayArtifacts, RUN_BUNDLE_PROTOCOL, RunBundleWrite,
    RunManifest, SphericalKeypoint, SphericalSkeleton, load_run_bundle, save_run_bundle,
    sha256_bytes, sha256_file,
};
pub use shim::{
    BenchReport, JepaShimEngine, MultiTapOutput, SavedFeatures, TierPreference, create_jepa_gpu,
    default_tap_layers, deserialize_features_safetensors, load_vit_weights,
    serialize_features_safetensors,
};
pub use tasks::{
    DownstreamTask, EquivarianceReport, HeadStatus, HeadingRecoveryReport, RetrievalMatch,
    TaskConfig, TaskOutput, compute_polar_miou, conv3x3_circular_x, evaluate_equivariance,
    evaluate_heading_recovery, global_descriptor, pca_rgb_erp, rank_room_retrieval,
    ray_similarity_erp, run_native_task,
};
