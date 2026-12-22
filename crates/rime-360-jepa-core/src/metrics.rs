//! Spherical equirectangular (ERP) restoration & representation evaluation metrics:
//! - RGB and Luma **WS-PSNR** & **WS-SSIM** across latitude bands (`all`, `0-30°`, `30-60°`, `60-90°`)
//! - `|Restored - RGB| × 4` amplified residual visualization
//! - SO(3) Euler ZYX rotation matrices matching `jepa360-vk` / `pano_jepa.geometry.warp`

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// Per-latitude-band spherical quality summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BandMetrics {
    pub ws_psnr_db: Option<f64>,
    pub ws_ssim: f64,
    pub mae: f64,
    pub identical: bool,
}

/// Complete RGB + Luma WS-PSNR / WS-SSIM report across all latitude bands.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SphericalQualityReport {
    pub width: usize,
    pub height: usize,
    pub rgb_all: BandMetrics,
    pub rgb_0_30: BandMetrics,
    pub rgb_30_60: BandMetrics,
    pub rgb_60_90: BandMetrics,
    pub luma_all: BandMetrics,
    pub luma_0_30: BandMetrics,
    pub luma_30_60: BandMetrics,
    pub luma_60_90: BandMetrics,
}

#[derive(Clone, Copy, Default)]
struct BandAcc {
    weight_sum: f64,
    se: f64,
    abs: f64,
    ssim_sum: f64,
    ssim_w: f64,
}

impl BandAcc {
    fn finish(self) -> BandMetrics {
        if self.weight_sum <= 0.0 {
            return BandMetrics::default();
        }
        let mse = self.se / self.weight_sum;
        BandMetrics {
            ws_psnr_db: (mse > 0.0).then(|| 10.0 * (255.0 * 255.0 / mse).log10()),
            ws_ssim: if self.ssim_w > 0.0 {
                self.ssim_sum / self.ssim_w
            } else {
                1.0
            },
            mae: self.abs / self.weight_sum,
            identical: self.se == 0.0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Moments([f64; 6]);

impl Moments {
    fn add(&mut self, other: Self, sign: f64) {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a += sign * b;
        }
    }

    fn ssim(self) -> Option<f64> {
        if self.0[0] < 120.5 {
            return None;
        }
        let n = self.0[0];
        let x = self.0[1] / n;
        let y = self.0[2] / n;
        let xx = self.0[3] / n;
        let yy = self.0[4] / n;
        let xy = self.0[5] / n;
        let c1 = 6.5025; // (0.01 * 255)^2
        let c2 = 58.5225; // (0.03 * 255)^2
        let cov = xy - x * y;
        let vx = (xx - x * x).max(0.0);
        let vy = (yy - y * y).max(0.0);
        Some(((2.0 * x * y + c1) * (2.0 * cov + c2)) / ((x * x + y * y + c1) * (vx + vy + c2)))
    }
}

fn score_plane_u8(w: usize, h: usize, a: &[u8], b: &[u8]) -> [BandMetrics; 4] {
    let mut bands = [BandAcc::default(); 4];
    let mut cols = vec![Moments::default(); w];
    let add_row = |j: usize, sign: f64, cols: &mut [Moments]| {
        for (x, col) in cols.iter_mut().enumerate() {
            let idx = j * w + x;
            let u = f64::from(a[idx]);
            let v = f64::from(b[idx]);
            col.add(Moments([1.0, u, v, u * u, v * v, u * v]), sign);
        }
    };
    let win_r = 5usize.min(h.saturating_sub(1));
    for j in 0..win_r {
        add_row(j, 1.0, &mut cols);
    }
    for y in 0..h {
        if y >= 6 {
            add_row(y - 6, -1.0, &mut cols);
        }
        if y + 5 < h {
            add_row(y + 5, 1.0, &mut cols);
        }
        let lat_frac = (0.5 - (y as f64 + 0.5) / h as f64).abs(); // 0 at equator, 0.5 at pole
        let cos_w = (lat_frac * std::f64::consts::PI).cos().max(1e-9);
        let band_k = if lat_frac < 1.0 / 6.0 {
            1 // 0-30°
        } else if lat_frac < 1.0 / 3.0 {
            2 // 30-60°
        } else {
            3 // 60-90°
        };
        let mut window = Moments::default();
        if w >= 11 {
            for j in 0..11 {
                window.add(cols[(w + j - 5) % w], 1.0);
            }
        }
        for x in 0..w {
            let i = y * w + x;
            let diff = f64::from(a[i]) - f64::from(b[i]);
            let sim = if w >= 11 { window.ssim() } else { None };
            for idx in [0, band_k] {
                let band = &mut bands[idx];
                band.weight_sum += cos_w;
                band.abs += cos_w * diff.abs();
                band.se += cos_w * diff * diff;
                if let Some(s) = sim {
                    band.ssim_sum += cos_w * s;
                    band.ssim_w += cos_w;
                }
            }
            if w >= 11 {
                window.add(cols[(w + x - 5) % w], -1.0);
                window.add(cols[(x + 6) % w], 1.0);
            }
        }
    }
    bands.map(BandAcc::finish)
}

/// Computes spherical RGB and Luma WS-PSNR / WS-SSIM per latitude band (`0-30°`, `30-60°`, `60-90°`)
/// with periodic horizontal (longitude) SSIM windows and cosine-latitude area weighting.
pub fn compute_spherical_quality(
    width: usize,
    height: usize,
    reference_rgb: &[u8],
    candidate_rgb: &[u8],
) -> Result<SphericalQualityReport> {
    let n = width.checked_mul(height).unwrap_or(0);
    ensure!(
        n > 0 && reference_rgb.len() == n * 3 && candidate_rgb.len() == n * 3,
        "invalid RGB ERP buffers for {width}x{height}"
    );
    let mut ref_c = [vec![0u8; n], vec![0u8; n], vec![0u8; n]];
    let mut cand_c = [vec![0u8; n], vec![0u8; n], vec![0u8; n]];
    let mut ref_y = vec![0u8; n];
    let mut cand_y = vec![0u8; n];
    for i in 0..n {
        let (r0, g0, b0) = (
            reference_rgb[i * 3],
            reference_rgb[i * 3 + 1],
            reference_rgb[i * 3 + 2],
        );
        let (r1, g1, b1) = (
            candidate_rgb[i * 3],
            candidate_rgb[i * 3 + 1],
            candidate_rgb[i * 3 + 2],
        );
        ref_c[0][i] = r0;
        ref_c[1][i] = g0;
        ref_c[2][i] = b0;
        cand_c[0][i] = r1;
        cand_c[1][i] = g1;
        cand_c[2][i] = b1;
        ref_y[i] = (0.299 * r0 as f64 + 0.587 * g0 as f64 + 0.114 * b0 as f64).round() as u8;
        cand_y[i] = (0.299 * r1 as f64 + 0.587 * g1 as f64 + 0.114 * b1 as f64).round() as u8;
    }

    let c_scores = [
        score_plane_u8(width, height, &ref_c[0], &cand_c[0]),
        score_plane_u8(width, height, &ref_c[1], &cand_c[1]),
        score_plane_u8(width, height, &ref_c[2], &cand_c[2]),
    ];
    let combine_rgb = |b: usize| -> BandMetrics {
        let identical = c_scores.iter().all(|s| s[b].identical);
        let mae = c_scores.iter().map(|s| s[b].mae).sum::<f64>() / 3.0;
        let ws_ssim = c_scores.iter().map(|s| s[b].ws_ssim).sum::<f64>() / 3.0;
        // Combine MSE across R, G, B planes before converting to WS-PSNR dB.
        let mse = c_scores
            .iter()
            .map(|s| {
                s[b].ws_psnr_db
                    .map_or(0.0, |db| (255.0 * 255.0) / 10.0_f64.powf(db / 10.0))
            })
            .sum::<f64>()
            / 3.0;
        BandMetrics {
            ws_psnr_db: (mse > 0.0).then(|| 10.0 * (255.0 * 255.0 / mse).log10()),
            ws_ssim,
            mae,
            identical,
        }
    };
    let luma = score_plane_u8(width, height, &ref_y, &cand_y);

    Ok(SphericalQualityReport {
        width,
        height,
        rgb_all: combine_rgb(0),
        rgb_0_30: combine_rgb(1),
        rgb_30_60: combine_rgb(2),
        rgb_60_90: combine_rgb(3),
        luma_all: luma[0],
        luma_0_30: luma[1],
        luma_30_60: luma[2],
        luma_60_90: luma[3],
    })
}

/// Computes amplified `|restored - original| × gain` RGB8 visualization (default `gain = 4.0`).
pub fn amplified_residual_rgb(
    original_rgb: &[u8],
    restored_rgb: &[u8],
    gain: f32,
) -> Result<Vec<u8>> {
    ensure!(
        original_rgb.len() == restored_rgb.len(),
        "residual buffer length mismatch"
    );
    Ok(original_rgb
        .iter()
        .zip(restored_rgb)
        .map(|(&a, &b)| ((a.abs_diff(b) as f32) * gain).round().clamp(0.0, 255.0) as u8)
        .collect())
}

/// Euler ZYX `3×3` row-major rotation matrix matching `jepa360-vk` `warp_erp.wgsl` (`Rz(yaw) * Ry(pitch) * Rx(roll)`).
pub fn euler_zyx_f32(yaw_deg: f32, pitch_deg: f32, roll_deg: f32) -> [f32; 9] {
    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let (sr, cr) = roll_deg.to_radians().sin_cos();
    [
        cy * cp,
        cy * sp * sr - sy * cr,
        cy * sp * cr + sy * sr,
        sy * cp,
        sy * sp * sr + cy * cr,
        sy * sp * cr - cy * sr,
        -sp,
        cp * sr,
        cp * cr,
    ]
}

pub fn transpose_3x3_f32(m: [f32; 9]) -> [f32; 9] {
    [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spherical_ws_psnr_weights_equator_higher_than_poles() -> Result<()> {
        let w = 64usize;
        let h = 32usize;
        let reference = vec![120u8; w * h * 3];

        let mut pole_err = reference.clone();
        pole_err[0] = 200;
        let r_pole = compute_spherical_quality(w, h, &reference, &pole_err)?;

        let mut eq_err = reference.clone();
        let mid = (h / 2) * w * 3;
        eq_err[mid] = 200;
        let r_eq = compute_spherical_quality(w, h, &reference, &eq_err)?;

        assert!(r_pole.rgb_all.mae < r_eq.rgb_all.mae);
        assert!(r_pole.rgb_all.ws_psnr_db.unwrap() > r_eq.rgb_all.ws_psnr_db.unwrap());
        assert!(r_pole.rgb_0_30.identical);
        assert!(!r_pole.rgb_60_90.identical);

        let same = compute_spherical_quality(w, h, &reference, &reference)?;
        assert!(same.rgb_all.identical);
        assert!((same.rgb_all.ws_ssim - 1.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn amplified_residual_x4_saturates_cleanly() -> Result<()> {
        let a = [10u8, 20, 100];
        let b = [15u8, 10, 200];
        let r = amplified_residual_rgb(&a, &b, 4.0)?;
        assert_eq!(r, vec![20, 40, 255]);
        Ok(())
    }
}
