//! Isolated background Vulkan compute & model-download worker thread for the Studio GUI.
//!
//! Owns its own `jepa360_core::JepaGpu` device (strictly decoupled from `eframe`'s render device)
//! so Vulkan WMMA Tier-0 inference, weight switching, and streaming downloads never block UI 60fps.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use rime_360_jepa_core::{
    DownloadProgress, DownstreamTask, JepaShimEngine, LoadedRunBundle, ProviderLaunch, TaskConfig,
    TaskOutput, TierPreference, VitArch, VitWeights, create_jepa_gpu, default_tap_layers,
    download_catalog_model, resolve_model_path, resolve_models_root, run_external_provider,
    run_native_task, serialize_features_safetensors,
};

#[derive(Clone, Debug)]
pub struct GpuHardwareSummary {
    pub adapter: String,
    pub backend: String,
    pub tier_slug: String,
    pub tier_name: String,
}

pub enum WorkerCommand {
    ProbeGpu(TierPreference),
    DownloadModel {
        model_id: String,
    },
    LoadModel {
        model_spec: String,
        tier: TierPreference,
    },
    RunTask {
        seq: u64,
        rgb_512x256: Vec<u8>,
        chw_norm: Vec<f32>,
        config: TaskConfig,
    },
    RunExternalProvider {
        executable: PathBuf,
        output_dir: PathBuf,
        task: DownstreamTask,
        rgb_512x256: Vec<u8>,
        chw_norm: Vec<f32>,
        timeout_secs: u64,
    },
}

pub enum WorkerEvent {
    GpuProbed(Result<GpuHardwareSummary, String>),
    DownloadProgress {
        model_id: String,
        progress: DownloadProgress,
    },
    DownloadFinished {
        model_id: String,
        result: Result<PathBuf, String>,
    },
    ModelLoaded {
        model_id: String,
        arch: String,
        gpu: GpuHardwareSummary,
    },
    ModelLoadFailed(String),
    TaskFinished {
        seq: u64,
        result: Result<Box<TaskOutput>, String>,
    },
    ProviderLog(String),
    ProviderFinished(Result<Box<LoadedRunBundle>, String>),
}

pub struct ComputeWorkerHandle {
    tx: Sender<WorkerCommand>,
    rx: Receiver<WorkerEvent>,
    latest_seq: Arc<AtomicU64>,
    cancel_download: Arc<AtomicBool>,
    cancel_provider: Arc<AtomicBool>,
}

impl ComputeWorkerHandle {
    pub fn spawn(initial_tier: TierPreference) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let (evt_tx, evt_rx) = mpsc::channel::<WorkerEvent>();
        let latest_seq = Arc::new(AtomicU64::new(0));
        let cancel_download = Arc::new(AtomicBool::new(false));
        let cancel_provider = Arc::new(AtomicBool::new(false));

        let seq_bg = Arc::clone(&latest_seq);
        let dl_cancel_bg = Arc::clone(&cancel_download);
        let prov_cancel_bg = Arc::clone(&cancel_provider);

        thread::Builder::new()
            .name("jepa360-compute-worker".into())
            .spawn(move || {
                worker_loop(
                    cmd_rx,
                    evt_tx,
                    seq_bg,
                    dl_cancel_bg,
                    prov_cancel_bg,
                    initial_tier,
                );
            })
            .expect("spawn compute worker thread");

        Self {
            tx: cmd_tx,
            rx: evt_rx,
            latest_seq,
            cancel_download,
            cancel_provider,
        }
    }

    pub fn probe_gpu(&self, tier: TierPreference) {
        let _ = self.tx.send(WorkerCommand::ProbeGpu(tier));
    }

    pub fn download_model(&self, model_id: String) {
        self.cancel_download.store(false, Ordering::Release);
        let _ = self.tx.send(WorkerCommand::DownloadModel { model_id });
    }

    pub fn cancel_download(&self) {
        self.cancel_download.store(true, Ordering::Release);
    }

    pub fn load_model(&self, model_spec: String, tier: TierPreference) {
        self.cancel_download.store(false, Ordering::Release);
        let _ = self.tx.send(WorkerCommand::LoadModel { model_spec, tier });
    }

    pub fn run_task(&self, rgb_512x256: Vec<u8>, chw_norm: Vec<f32>, config: TaskConfig) -> u64 {
        let seq = self.latest_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = self.tx.send(WorkerCommand::RunTask {
            seq,
            rgb_512x256,
            chw_norm,
            config,
        });
        seq
    }

    pub fn run_external_provider(
        &self,
        executable: PathBuf,
        output_dir: PathBuf,
        task: DownstreamTask,
        rgb_512x256: Vec<u8>,
        chw_norm: Vec<f32>,
        timeout_secs: u64,
    ) {
        self.cancel_provider.store(false, Ordering::Release);
        let _ = self.tx.send(WorkerCommand::RunExternalProvider {
            executable,
            output_dir,
            task,
            rgb_512x256,
            chw_norm,
            timeout_secs,
        });
    }

    pub fn cancel_provider(&self) {
        self.cancel_provider.store(true, Ordering::Release);
    }

    pub fn drain_events(&self) -> Vec<WorkerEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            out.push(ev);
        }
        out
    }
}

fn summarize_gpu(gpu: &rime_360_jepa_core::JepaGpu) -> GpuHardwareSummary {
    GpuHardwareSummary {
        adapter: gpu.adapter_info.name.clone(),
        backend: format!("{:?}", gpu.adapter_info.backend),
        tier_slug: gpu.tier.slug().into(),
        tier_name: gpu.tier.name().into(),
    }
}

fn worker_loop(
    rx: Receiver<WorkerCommand>,
    tx: Sender<WorkerEvent>,
    latest_seq: Arc<AtomicU64>,
    cancel_dl: Arc<AtomicBool>,
    cancel_prov: Arc<AtomicBool>,
    initial_tier: TierPreference,
) {
    let mut active_shim: Option<JepaShimEngine> = None;

    // Initial hardware probe
    let probe_res = create_jepa_gpu(initial_tier)
        .map(|g| summarize_gpu(&g))
        .map_err(|e| format!("{e:#}"));
    let _ = tx.send(WorkerEvent::GpuProbed(probe_res));

    while let Ok(cmd) = rx.recv() {
        match cmd {
            WorkerCommand::ProbeGpu(tier) => {
                let res = create_jepa_gpu(tier)
                    .map(|g| summarize_gpu(&g))
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(WorkerEvent::GpuProbed(res));
            }
            WorkerCommand::DownloadModel { model_id } => {
                let root = resolve_models_root();
                let res = download_catalog_model(&root, &model_id, &cancel_dl, |progress| {
                    let _ = tx.send(WorkerEvent::DownloadProgress {
                        model_id: model_id.clone(),
                        progress,
                    });
                })
                .map_err(|e| format!("{e:#}"));
                let _ = tx.send(WorkerEvent::DownloadFinished {
                    model_id,
                    result: res,
                });
            }
            WorkerCommand::LoadModel { model_spec, tier } => {
                let load_res = (|| -> anyhow::Result<JepaShimEngine> {
                    let gpu = create_jepa_gpu(tier)?;
                    if let Some(slug) = model_spec.strip_prefix("deterministic:") {
                        let arch = VitArch::from_slug(slug)?;
                        return JepaShimEngine::from_weights(
                            gpu,
                            model_spec.clone(),
                            VitWeights::deterministic(arch),
                        );
                    }
                    let root = resolve_models_root();
                    let path =
                        resolve_model_path(&root, &model_spec, true, &cancel_dl, |progress| {
                            let _ = tx.send(WorkerEvent::DownloadProgress {
                                model_id: model_spec.clone(),
                                progress,
                            });
                        })?;
                    JepaShimEngine::from_safetensors(gpu, model_spec.clone(), &path)
                })();
                match load_res {
                    Ok(shim) => {
                        let summary = summarize_gpu(&shim.gpu);
                        let arch = shim.arch().slug().to_string();
                        let id = shim.model_id.clone();
                        active_shim = Some(shim);
                        let _ = tx.send(WorkerEvent::ModelLoaded {
                            model_id: id,
                            arch,
                            gpu: summary,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::ModelLoadFailed(format!("{e:#}")));
                    }
                }
            }
            WorkerCommand::RunTask {
                seq,
                rgb_512x256,
                chw_norm,
                config,
            } => {
                // Skip superseded frame tasks during fast scrubbing.
                if seq < latest_seq.load(Ordering::Acquire) {
                    continue;
                }
                let Some(shim) = active_shim.as_mut() else {
                    let _ = tx.send(WorkerEvent::TaskFinished {
                        seq,
                        result: Err(
                            "No 360-JEPA model loaded yet. Select a model in the 360-JEPA tab."
                                .into(),
                        ),
                    });
                    continue;
                };
                let res = run_native_task(shim, &rgb_512x256, &chw_norm, &config)
                    .map(Box::new)
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(WorkerEvent::TaskFinished { seq, result: res });
            }
            WorkerCommand::RunExternalProvider {
                executable,
                output_dir,
                task,
                rgb_512x256,
                chw_norm,
                timeout_secs,
            } => {
                let res = (|| -> anyhow::Result<LoadedRunBundle> {
                    let (model_id, arch, feat_bytes) = if let Some(shim) = active_shim.as_mut() {
                        let taps =
                            shim.encode_with_taps(&chw_norm, &default_tap_layers(shim.arch()))?;
                        let bytes = serialize_features_safetensors(
                            &taps.cls_token,
                            &taps.last_patch_hwc,
                            shim.arch().hidden_size(),
                            Some((&taps.tap_layers, &taps.taps_chw)),
                            shim.arch().slug(),
                        )?;
                        (
                            shim.model_id.clone(),
                            shim.arch().slug().to_string(),
                            Some(bytes),
                        )
                    } else {
                        ("none".into(), "unknown".into(), None)
                    };
                    let tx_log = tx.clone();
                    run_external_provider(
                        &ProviderLaunch {
                            executable: &executable,
                            output_dir: &output_dir,
                            task,
                            model_id: &model_id,
                            arch: &arch,
                            width: 512,
                            height: 256,
                            rgb_erp: &rgb_512x256,
                            features_bytes: feat_bytes.as_deref(),
                            timeout_secs,
                        },
                        &cancel_prov,
                        |line| {
                            let _ = tx_log.send(WorkerEvent::ProviderLog(line));
                        },
                    )
                })()
                .map(Box::new)
                .map_err(|e| format!("{e:#}"));
                let _ = tx.send(WorkerEvent::ProviderFinished(res));
            }
        }
    }
}
