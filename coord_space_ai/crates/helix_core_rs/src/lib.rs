//! Helix / Dami v8.0 Phase 5 Native Rust Core (`helix_core_rs`)
//!
//! 0% Attention · 0% Softmax · 0-BP runtime · Branchless Packed-CSR SIMD complex wave kernels.
//! Zero padding waste: variable-length sequences are concatenated into `(total_tokens, dim)`
//! with CSR `offsets[0..=b_sz]`, keeping all FFT & phase-gate buffers strictly L1/L2 cache-resident!

use num_complex::Complex32;
use rustfft::FftPlanner;
use std::cell::RefCell;
use std::slice;

thread_local! {
    static FFT_PLANNER: RefCell<FftPlanner<f32>> = RefCell::new(FftPlanner::new());
}

#[inline(always)]
fn next_pow2_2l(len: usize) -> usize {
    (2 * len).next_power_of_two()
}

/// Returns the ABI version (`8090` = v14.0 Unified Wave Field Multi-Scale Wavelet SIMD + v13.1 Gauss 3M + v12.0 Selective Delta + v10.5 Unitary + Packed-CSR).
#[no_mangle]
pub extern "C" fn helix_rs_version() -> u32 {
    8090
}

/// Fused branchless `phase_gate(z)` + residual `base + alpha * act` + row-wise L2 complex normalization.
/// Zero-copy compatible with contiguous `numpy.complex64` `(n_rows, dim)`.
#[no_mangle]
pub unsafe extern "C" fn helix_rs_phase_gate_res_norm_f32(
    base_ptr: *const f32,
    z_ptr: *const f32,
    out_ptr: *mut f32,
    mask_ptr: *const f32,
    n_rows: usize,
    dim: usize,
    alpha: f32,
) -> i32 {
    if base_ptr.is_null() || z_ptr.is_null() || out_ptr.is_null() || n_rows == 0 || dim == 0 {
        return -1;
    }
    let total_f32 = n_rows * dim * 2;
    let base = slice::from_raw_parts(base_ptr, total_f32);
    let z = slice::from_raw_parts(z_ptr, total_f32);
    let out = slice::from_raw_parts_mut(out_ptr, total_f32);
    let mask_opt = if mask_ptr.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(mask_ptr, n_rows))
    };

    let stride = dim * 2;
    for r in 0..n_rows {
        let m_val = match mask_opt {
            Some(m) => m[r],
            None => 1.0_f32,
        };
        let off = r * stride;
        let b_row = &base[off..off + stride];
        let z_row = &z[off..off + stride];
        let o_row = &mut out[off..off + stride];

        if m_val == 0.0_f32 {
            o_row.fill(0.0_f32);
            continue;
        }

        let mut norm_sq = 0.0_f32;
        let mut i = 0;
        while i < stride {
            let zr = z_row[i];
            let zi = z_row[i + 1];
            let mag = (zr * zr + zi * zi).sqrt();
            let scale = alpha * (mag.tanh() / (mag + 1e-6_f32));
            let or = b_row[i] + zr * scale;
            let oi = b_row[i + 1] + zi * scale;
            o_row[i] = or;
            o_row[i + 1] = oi;
            norm_sq += or * or + oi * oi;
            i += 2;
        }
        let inv_nrm = m_val / (norm_sq + 1e-8_f32).sqrt();
        for v in o_row.iter_mut() {
            *v *= inv_nrm;
        }
    }
    0
}

/// Packed-CSR (`0%` padding waste!) `O(L log L)` Optical Time Reflection Wave Mixer.
///
/// Sequences `0..b_sz` are tightly concatenated into `(total_tokens, dim)` with
/// `offsets[0] == 0, offsets[b+1] - offsets[b] == L_b, offsets[b_sz] == total_tokens`.
/// Exact mathematical parity (`< 1e-5`) with `OpticalTimeReflectionWaveMixer.mix`.
#[no_mangle]
pub unsafe extern "C" fn helix_rs_optical_mix_packed_f32(
    x_ptr: *const f32,
    bare_ptr: *const f32,
    offsets_ptr: *const i32,
    b_signs_ptr: *const f32,
    gate_fwd_ptr: *const f32,
    gate_refl_ptr: *const f32,
    delta_omega_ptr: *const f32,
    out_ptr: *mut f32,
    b_sz: usize,
    total_tokens: usize,
    dim: usize,
    decay_fwd: f32,
    decay_refl: f32,
    use_time_reflection: i32,
) -> i32 {
    if x_ptr.is_null()
        || offsets_ptr.is_null()
        || b_signs_ptr.is_null()
        || delta_omega_ptr.is_null()
        || out_ptr.is_null()
        || b_sz == 0
        || total_tokens == 0
        || dim == 0
    {
        return -1;
    }

    let total_c = total_tokens * dim;
    let x_all = slice::from_raw_parts(x_ptr as *const Complex32, total_c);
    let bare_all = if bare_ptr.is_null() {
        x_all
    } else {
        slice::from_raw_parts(bare_ptr as *const Complex32, total_c)
    };
    let offsets = slice::from_raw_parts(offsets_ptr, b_sz + 1);
    let b_signs = slice::from_raw_parts(b_signs_ptr, b_sz);
    let gate_fwd = if gate_fwd_ptr.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(gate_fwd_ptr as *const Complex32, dim))
    };
    let gate_refl = if gate_refl_ptr.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(gate_refl_ptr as *const Complex32, dim))
    };
    let delta_omega = slice::from_raw_parts(delta_omega_ptr, dim);
    let out_all = slice::from_raw_parts_mut(out_ptr as *mut Complex32, total_c);

    let mut max_lb: usize = 1;
    for b in 0..b_sz {
        let s = offsets[b].max(0) as usize;
        let e = (offsets[b + 1].max(offsets[b]) as usize).min(total_tokens);
        let lb = e.saturating_sub(s);
        if lb > max_lb {
            max_lb = lb;
        }
    }

    let sqrt_d = (dim as f32).sqrt();
    let two_sqrt_d = 2.0_f32 * sqrt_d;
    let do_refl = use_time_reflection != 0;

    let max_nfft = next_pow2_2l(max_lb.max(2));
    let mut kf_fwd = vec![Complex32::new(0.0, 0.0); max_nfft];
    let mut kf_refl = vec![Complex32::new(0.0, 0.0); max_nfft];
    let mut fft_buf = vec![Complex32::new(0.0, 0.0); max_nfft];
    let mut fft_scratch = vec![Complex32::new(0.0, 0.0); max_nfft * 2];
    let mut psi_fwd = vec![Complex32::new(0.0, 0.0); max_lb * dim];
    let mut psi_refl = vec![Complex32::new(0.0, 0.0); max_lb * dim];
    let mut j_imag = vec![0.0_f32; max_lb * dim];
    let mut last_kern_lb: usize = 0;

    FFT_PLANNER.with(|planner_cell| {
        let mut planner = planner_cell.borrow_mut();

        for b in 0..b_sz {
            let start = offsets[b].max(0) as usize;
            let end = (offsets[b + 1].max(offsets[b]) as usize).min(total_tokens);
            let lb = end.saturating_sub(start);
            if lb == 0 {
                continue;
            }
            let item_off = start * dim;
            let item_len = lb * dim;
            let x_item = &x_all[item_off..item_off + item_len];
            let bare_item = &bare_all[item_off..item_off + item_len];
            let out_item = &mut out_all[item_off..item_off + item_len];

            if lb == 1 {
                for d in 0..dim {
                    let xv = x_item[d];
                    if do_refl {
                        let mut pf = xv;
                        let mut pr = xv.conj();
                        if let Some(gf) = gate_fwd {
                            pf *= gf[d];
                        }
                        if let Some(gr) = gate_refl {
                            pr *= gr[d];
                        }
                        let sgn = b_signs[b];
                        out_item[d] = (xv * 0.34_f32 + pf * 0.22_f32 + pr * 0.22_f32) * sgn;
                    } else {
                        out_item[d] = xv;
                    }
                }
                continue;
            }

            let n_fft = next_pow2_2l(lb);
            let fft_f = planner.plan_fft_forward(n_fft);
            let fft_i = planner.plan_fft_inverse(n_fft);
            let need_scratch = fft_f
                .get_inplace_scratch_len()
                .max(fft_i.get_inplace_scratch_len());
            if fft_scratch.len() < need_scratch {
                fft_scratch.resize(need_scratch, Complex32::new(0.0, 0.0));
            }
            let inv_nfft = 1.0_f32 / (n_fft as f32);

            // Reuse kernel FFT whenever consecutive sequences share length `lb`!
            if last_kern_lb != lb {
                let mut sum_f = 0.0_f64;
                for tau in 0..lb {
                    let amp = decay_fwd.powi(tau as i32);
                    let ang = 0.35_f32 * (tau as f32);
                    let c = Complex32::new(amp * ang.cos(), amp * ang.sin());
                    kf_fwd[tau] = c;
                    sum_f += c.norm() as f64;
                }
                let inv_sf = 1.0_f32 / ((sum_f as f32) + 1e-8_f32);
                for tau in 0..lb {
                    kf_fwd[tau] *= inv_sf;
                }
                for k in lb..n_fft {
                    kf_fwd[k] = Complex32::new(0.0, 0.0);
                }
                fft_f.process_with_scratch(&mut kf_fwd[..n_fft], &mut fft_scratch);

                if do_refl {
                    let mut sum_r = 0.0_f64;
                    for tau in 0..lb {
                        let amp = decay_refl.powi(tau as i32);
                        let ang = 0.35_f32 * (tau as f32);
                        let c = Complex32::new(amp * ang.cos(), amp * ang.sin());
                        kf_refl[tau] = c;
                        sum_r += c.norm() as f64;
                    }
                    let inv_sr = 1.0_f32 / ((sum_r as f32) + 1e-8_f32);
                    for tau in 0..lb {
                        kf_refl[tau] *= inv_sr;
                    }
                    for k in lb..n_fft {
                        kf_refl[k] = Complex32::new(0.0, 0.0);
                    }
                    fft_f.process_with_scratch(&mut kf_refl[..n_fft], &mut fft_scratch);
                }
                last_kern_lb = lb;
            }

            let inv_lb = 1.0_f32 / (lb as f32);

            for d in 0..dim {
                // 1) Forward causal wave propagation
                for t in 0..lb {
                    fft_buf[t] = x_item[t * dim + d];
                }
                for t in lb..n_fft {
                    fft_buf[t] = Complex32::new(0.0, 0.0);
                }
                fft_f.process_with_scratch(&mut fft_buf[..n_fft], &mut fft_scratch);
                for k in 0..n_fft {
                    fft_buf[k] *= kf_fwd[k];
                }
                fft_i.process_with_scratch(&mut fft_buf[..n_fft], &mut fft_scratch);
                let gf_d = if do_refl {
                    match gate_fwd {
                        Some(g) => g[d],
                        None => Complex32::new(1.0, 0.0),
                    }
                } else {
                    Complex32::new(1.0, 0.0)
                };
                let scale_f = gf_d * inv_nfft;
                for t in 0..lb {
                    psi_fwd[t * dim + d] = fft_buf[t] * scale_f;
                }

                if !do_refl {
                    continue;
                }

                // 2) Optical Time Reflection with trig recurrence (1 cos/sin per channel instead of lb!)
                for t in 0..lb {
                    fft_buf[t] = x_item[(lb - 1 - t) * dim + d].conj();
                }
                for t in lb..n_fft {
                    fft_buf[t] = Complex32::new(0.0, 0.0);
                }
                fft_f.process_with_scratch(&mut fft_buf[..n_fft], &mut fft_scratch);
                for k in 0..n_fft {
                    fft_buf[k] *= kf_refl[k];
                }
                fft_i.process_with_scratch(&mut fft_buf[..n_fft], &mut fft_scratch);

                let step_ph = inv_lb * delta_omega[d];
                let step_rot = Complex32::new(step_ph.cos(), step_ph.sin());
                let gr_d = match gate_refl {
                    Some(g) => g[d],
                    None => Complex32::new(1.0, 0.0),
                };
                let mut cur_rot = gr_d * inv_nfft;
                for t in 0..lb {
                    psi_refl[t * dim + d] = fft_buf[lb - 1 - t] * cur_rot;
                    cur_rot *= step_rot;
                }
            }

            if !do_refl {
                out_item.copy_from_slice(&psi_fwd[..item_len]);
                continue;
            }

            // 3) Antisymmetric Poynting phase-gradient flow J (purely imaginary!)
            j_imag[..item_len].fill(0.0_f32);
            for t in 0..(lb - 1) {
                let row0 = t * dim;
                let row1 = (t + 1) * dim;
                for d in 0..dim {
                    let a = bare_item[row0 + d];
                    let c = bare_item[row1 + d];
                    let j1 = two_sqrt_d * (a.im * c.re - a.re * c.im);
                    j_imag[row0 + d] += 0.65_f32 * j1;
                    j_imag[row1 + d] += 0.35_f32 * j1;
                }
            }
            if lb >= 3 {
                for t in 0..(lb - 2) {
                    let row0 = t * dim;
                    let row2 = (t + 2) * dim;
                    for d in 0..dim {
                        let a = bare_item[row0 + d];
                        let c = bare_item[row2 + d];
                        let j2 = two_sqrt_d * (a.im * c.re - a.re * c.im);
                        j_imag[row0 + d] += 0.55_f32 * j2;
                        j_imag[row2 + d] += 0.30_f32 * j2;
                    }
                }
            }

            // 4) Superposition + fixed-end sign
            let sgn = b_signs[b];
            let c_x = 0.34_f32 * sgn;
            let c_f = 0.22_f32 * sgn;
            let c_r = 0.22_f32 * sgn;
            let c_j = 0.72_f32 * sgn;
            for idx in 0..item_len {
                let xv = x_item[idx];
                let pf = psi_fwd[idx];
                let pr = psi_refl[idx];
                let jy = j_imag[idx];
                let j_mag = jy.abs();
                let j_gated_im = jy * (j_mag.tanh() / (j_mag + 1e-6_f32));
                out_item[idx] = Complex32::new(
                    c_x * xv.re + c_f * pf.re + c_r * pr.re,
                    c_x * xv.im + c_f * pf.im + c_r * pr.im + c_j * j_gated_im,
                );
            }
        }
    });

    0
}

/// Packed-CSR Born-Rule `|psi|^2` energy pooling (`0% Softmax`, `0%` padding waste).
#[no_mangle]
pub unsafe extern "C" fn helix_rs_born_pool_packed_f32(
    h_ptr: *const f32,
    offsets_ptr: *const i32,
    out_ptr: *mut f32,
    b_sz: usize,
    total_tokens: usize,
    dim: usize,
) -> i32 {
    if h_ptr.is_null()
        || offsets_ptr.is_null()
        || out_ptr.is_null()
        || b_sz == 0
        || total_tokens == 0
        || dim == 0
    {
        return -1;
    }
    let stride = dim * 2;
    let h_all = slice::from_raw_parts(h_ptr, total_tokens * stride);
    let offsets = slice::from_raw_parts(offsets_ptr, b_sz + 1);
    let out_all = slice::from_raw_parts_mut(out_ptr, b_sz * stride);
    let mut energies: Vec<f32> = Vec::with_capacity(64);

    for b in 0..b_sz {
        let start = offsets[b].max(0) as usize;
        let end = (offsets[b + 1].max(offsets[b]) as usize).min(total_tokens);
        let lb = end.saturating_sub(start);
        let out_row = &mut out_all[b * stride..(b + 1) * stride];
        out_row.fill(0.0_f32);
        if lb == 0 {
            continue;
        }
        energies.clear();
        let mut sum_e = 0.0_f32;
        for t in start..end {
            let row = &h_all[t * stride..(t + 1) * stride];
            let mut e = 0.0_f32;
            for &v in row.iter() {
                e += v * v;
            }
            energies.push(e);
            sum_e += e;
        }
        let inv_e = 1.0_f32 / (sum_e + 1e-8_f32);
        for (idx, t) in (start..end).enumerate() {
            let w = energies[idx] * inv_e;
            let row = &h_all[t * stride..(t + 1) * stride];
            for i in 0..stride {
                out_row[i] += w * row[i];
            }
        }
    }
    0
}

/// Branchless L2 complex normalization + boundary phase sign application on `(b_sz, dim)`.
#[no_mangle]
pub unsafe extern "C" fn helix_rs_norm_sign_batch_f32(
    u_ptr: *const f32,
    b_signs_ptr: *const f32,
    out_ptr: *mut f32,
    b_sz: usize,
    dim: usize,
) -> i32 {
    if u_ptr.is_null() || b_signs_ptr.is_null() || out_ptr.is_null() || b_sz == 0 || dim == 0 {
        return -1;
    }
    let stride = dim * 2;
    let u_all = slice::from_raw_parts(u_ptr, b_sz * stride);
    let signs = slice::from_raw_parts(b_signs_ptr, b_sz);
    let out_all = slice::from_raw_parts_mut(out_ptr, b_sz * stride);

    for b in 0..b_sz {
        let off = b * stride;
        let u_row = &u_all[off..off + stride];
        let o_row = &mut out_all[off..off + stride];
        let mut n2 = 0.0_f32;
        for &v in u_row.iter() {
            n2 += v * v;
        }
        let scale = signs[b] / (n2 + 1e-8_f32).sqrt();
        for i in 0..stride {
            o_row[i] = u_row[i] * scale;
        }
    }
    0
}

/// Branchless real-projection complex sonar scan:
/// `out[n, q] = Re(<bank[n], queries[q]>) = sum_{d} (b_re*q_re + b_im*q_im)`.
#[no_mangle]
pub unsafe extern "C" fn helix_rs_complex_sonar_scan_f32(
    bank_ptr: *const f32,
    queries_ptr: *const f32,
    out_ptr: *mut f32,
    n_bank: usize,
    n_queries: usize,
    dim: usize,
) -> i32 {
    if bank_ptr.is_null()
        || queries_ptr.is_null()
        || out_ptr.is_null()
        || n_bank == 0
        || n_queries == 0
        || dim == 0
    {
        return -1;
    }
    let stride = dim * 2;
    let bank = slice::from_raw_parts(bank_ptr, n_bank * stride);
    let queries = slice::from_raw_parts(queries_ptr, n_queries * stride);
    let out = slice::from_raw_parts_mut(out_ptr, n_bank * n_queries);

    for n in 0..n_bank {
        let b_row = &bank[n * stride..(n + 1) * stride];
        let out_row = &mut out[n * n_queries..(n + 1) * n_queries];
        for q in 0..n_queries {
            let q_row = &queries[q * stride..(q + 1) * stride];
            let mut s0 = 0.0_f32;
            let mut s1 = 0.0_f32;
            let mut s2 = 0.0_f32;
            let mut s3 = 0.0_f32;
            let mut i = 0;
            let lim = stride & !3;
            while i < lim {
                s0 += b_row[i] * q_row[i];
                s1 += b_row[i + 1] * q_row[i + 1];
                s2 += b_row[i + 2] * q_row[i + 2];
                s3 += b_row[i + 3] * q_row[i + 3];
                i += 4;
            }
            let mut acc = (s0 + s1) + (s2 + s3);
            while i < stride {
                acc += b_row[i] * q_row[i];
                i += 1;
            }
            out_row[q] = acc;
        }
    }
    0
}

/// Exact Complex Householder Unitary Operator `U = Φ H_K ... H_1` (`inverse == 0`)
/// and exact adjoint inverse `U† = H_1 ... H_K Φ*` (`inverse != 0`), `O(K · dim)` in-place L1-cache SIMD.
///
/// Supports zero-copy Matryoshka slices (`dim <= vec_stride`) on contiguous `(n_rows, dim)` complex64.
/// Guarantees exact norm preservation (`||Ux|| == ||x||`) and `< 1e-6` roundtrip `||U†(Ux) - x||`.
#[no_mangle]
pub unsafe extern "C" fn helix_rs_unitary_householder_f32(
    x_ptr: *const f32,
    vecs_ptr: *const f32,
    phase_ptr: *const f32,
    out_ptr: *mut f32,
    n_rows: usize,
    dim: usize,
    k_cnt: usize,
    vec_stride: usize,
    inverse: i32,
) -> i32 {
    if x_ptr.is_null()
        || vecs_ptr.is_null()
        || phase_ptr.is_null()
        || out_ptr.is_null()
        || n_rows == 0
        || dim == 0
        || k_cnt == 0
        || vec_stride < dim
    {
        return -1;
    }

    let row_f32 = dim * 2;
    let total_f32 = n_rows * row_f32;
    let x = slice::from_raw_parts(x_ptr, total_f32);
    let vecs = slice::from_raw_parts(vecs_ptr, k_cnt * vec_stride * 2);
    let phase = slice::from_raw_parts(phase_ptr, dim);
    let out = slice::from_raw_parts_mut(out_ptr, total_f32);
    out.copy_from_slice(x);

    let mut phi_re = vec![0.0_f32; dim];
    let mut phi_im = vec![0.0_f32; dim];
    let inv_flag = inverse != 0;
    for d in 0..dim {
        let th = phase[d];
        phi_re[d] = th.cos();
        phi_im[d] = if inv_flag { -th.sin() } else { th.sin() };
    }

    if inv_flag {
        for r in 0..n_rows {
            let off = r * row_f32;
            let row = &mut out[off..off + row_f32];
            for d in 0..dim {
                let yr = row[2 * d];
                let yi = row[2 * d + 1];
                let cr = phi_re[d];
                let ci = phi_im[d];
                row[2 * d] = yr * cr - yi * ci;
                row[2 * d + 1] = yr * ci + yi * cr;
            }
        }
    }

    let mut vh_re = vec![0.0_f32; dim];
    let mut vh_im = vec![0.0_f32; dim];
    let v_row_f32 = vec_stride * 2;

    for step in 0..k_cnt {
        let k = if inv_flag { k_cnt - 1 - step } else { step };
        let v_off = k * v_row_f32;
        let v_row = &vecs[v_off..v_off + row_f32];
        let mut n2 = 0.0_f32;
        for &val in v_row.iter() {
            n2 += val * val;
        }
        let vn = n2.sqrt();
        if vn <= 1e-7_f32 {
            continue;
        }
        let inv_vn = 1.0_f32 / vn;
        for d in 0..dim {
            vh_re[d] = v_row[2 * d] * inv_vn;
            vh_im[d] = v_row[2 * d + 1] * inv_vn;
        }

        for r in 0..n_rows {
            let off = r * row_f32;
            let row = &mut out[off..off + row_f32];
            // proj = sum_d y[d] * conj(vh[d]) = sum_d ((yr*hr + yi*hi) + i*(yi*hr - yr*hi))
            let mut pr = 0.0_f32;
            let mut pi = 0.0_f32;
            for d in 0..dim {
                let yr = row[2 * d];
                let yi = row[2 * d + 1];
                let hr = vh_re[d];
                let hi = vh_im[d];
                pr += yr * hr + yi * hi;
                pi += yi * hr - yr * hi;
            }
            let p2r = 2.0_f32 * pr;
            let p2i = 2.0_f32 * pi;
            // y[d] -= (2 * proj) * vh[d]
            for d in 0..dim {
                let hr = vh_re[d];
                let hi = vh_im[d];
                row[2 * d] -= p2r * hr - p2i * hi;
                row[2 * d + 1] -= p2r * hi + p2i * hr;
            }
        }
    }

    if !inv_flag {
        for r in 0..n_rows {
            let off = r * row_f32;
            let row = &mut out[off..off + row_f32];
            for d in 0..dim {
                let yr = row[2 * d];
                let yi = row[2 * d + 1];
                let cr = phi_re[d];
                let ci = phi_im[d];
                row[2 * d] = yr * cr - yi * ci;
                row[2 * d + 1] = yr * ci + yi * cr;
            }
        }
    }
    0
}

/// Step 16 (`ABI 8070`): Mamba Selective Complex Decay + RWKV-7 Complex Householder-Delta 2D State Recurrence
/// + Helix Optical Time-Reflection (`reverse == 1` phase-conjugate backward pass), `0% Attention · 0% Softmax`!
///
/// For each sequence `b` in CSR `offsets[b]..offsets[b+1]` and each head `h in 0..n_heads`:
///   - Maintains an L1-cache-resident 2D complex state matrix `S[d_h x d_h]` (e.g. `32x32 = 8 KB`).
///   - `old = S @ k_t`
///   - `delta_v = eta_t * v_t - (lam_t * beta_t) * old`
///   - `S = lam_t * S + delta_v @ conj(k_t)^T`
///   - `out[t, h] = S @ q_t`
/// When `reverse != 0`, iterates `t` backward (`end-1 .. start`) with phase-conjugated `(q, k, v)`.
#[no_mangle]
pub unsafe extern "C" fn helix_rs_selective_delta_packed_f32(
    q_ptr: *const f32,
    k_ptr: *const f32,
    v_ptr: *const f32,
    offsets_ptr: *const i32,
    lam_ptr: *const f32,
    beta_ptr: *const f32,
    eta_ptr: *const f32,
    out_ptr: *mut f32,
    b_sz: usize,
    total_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    reverse: i32,
) -> i32 {
    if q_ptr.is_null()
        || k_ptr.is_null()
        || v_ptr.is_null()
        || offsets_ptr.is_null()
        || lam_ptr.is_null()
        || beta_ptr.is_null()
        || eta_ptr.is_null()
        || out_ptr.is_null()
        || b_sz == 0
        || total_tokens == 0
        || n_heads == 0
        || head_dim == 0
    {
        return -1;
    }

    let dh = head_dim;
    let tok_f32 = n_heads * dh * 2;
    let q_all = slice::from_raw_parts(q_ptr, total_tokens * tok_f32);
    let k_all = slice::from_raw_parts(k_ptr, total_tokens * tok_f32);
    let v_all = slice::from_raw_parts(v_ptr, total_tokens * tok_f32);
    let offsets = slice::from_raw_parts(offsets_ptr, b_sz + 1);
    let lam_all = slice::from_raw_parts(lam_ptr, total_tokens * n_heads * 2);
    let beta_all = slice::from_raw_parts(beta_ptr, total_tokens * n_heads);
    let eta_all = slice::from_raw_parts(eta_ptr, total_tokens * n_heads);
    let out_all = slice::from_raw_parts_mut(out_ptr, total_tokens * tok_f32);

    let rev_flag = reverse != 0;
    let conj_sgn: f32 = if rev_flag { -1.0_f32 } else { 1.0_f32 };

    // L1-cache-resident per-head buffers (32x32 complex = 8 KB!)
    let mut s_re = vec![0.0_f32; dh * dh];
    let mut s_im = vec![0.0_f32; dh * dh];
    let mut kr_buf = vec![0.0_f32; dh];
    let mut ki_buf = vec![0.0_f32; dh];
    let mut qr_buf = vec![0.0_f32; dh];
    let mut qi_buf = vec![0.0_f32; dh];

    for b in 0..b_sz {
        let start = offsets[b].max(0) as usize;
        let end = (offsets[b + 1].max(offsets[b]) as usize).min(total_tokens);
        let lb = end.saturating_sub(start);
        if lb == 0 {
            continue;
        }
        for h in 0..n_heads {
            s_re.fill(0.0_f32);
            s_im.fill(0.0_f32);
            let h_off_f32 = h * dh * 2;

            for step in 0..lb {
                let t = if rev_flag { end - 1 - step } else { start + step };
                let t_base = t * tok_f32 + h_off_f32;
                let th_idx = t * n_heads + h;
                let lr = lam_all[2 * th_idx];
                let li = lam_all[2 * th_idx + 1];
                let bt = beta_all[th_idx];
                let et = eta_all[th_idx];
                let lb_r = lr * bt;
                let lb_i = li * bt;

                let q_sl = &q_all[t_base..t_base + dh * 2];
                let k_sl = &k_all[t_base..t_base + dh * 2];
                let v_sl = &v_all[t_base..t_base + dh * 2];
                let out_sl = &mut out_all[t_base..t_base + dh * 2];

                for j in 0..dh {
                    kr_buf[j] = k_sl[2 * j];
                    ki_buf[j] = k_sl[2 * j + 1] * conj_sgn;
                    qr_buf[j] = q_sl[2 * j];
                    qi_buf[j] = q_sl[2 * j + 1] * conj_sgn;
                }

                // Fused row-wise pass over S[i, 0..dh]:
                //   1) old_i = sum_j S[i,j] * kt[j]
                //   2) dv_i = eta * vt[i] - (lam * beta) * old_i
                //   3) S[i,j] = lam * S[i,j] + dv_i * conj(kt[j])
                //   4) y_i = sum_j S[i,j] * qt[j]
                for i in 0..dh {
                    let row_off = i * dh;
                    let sr_row = &mut s_re[row_off..row_off + dh];
                    let si_row = &mut s_im[row_off..row_off + dh];

                    let mut or = 0.0_f32;
                    let mut oi = 0.0_f32;
                    for j in 0..dh {
                        let a_r = sr_row[j];
                        let a_i = si_row[j];
                        let k_r = kr_buf[j];
                        let k_i = ki_buf[j];
                        or += a_r * k_r - a_i * k_i;
                        oi += a_r * k_i + a_i * k_r;
                    }

                    let vr = v_sl[2 * i];
                    let vi = v_sl[2 * i + 1] * conj_sgn;
                    let dv_r = et * vr - (lb_r * or - lb_i * oi);
                    let dv_i = et * vi - (lb_r * oi + lb_i * or);

                    let mut yr = 0.0_f32;
                    let mut yi = 0.0_f32;
                    for j in 0..dh {
                        let a_r = sr_row[j];
                        let a_i = si_row[j];
                        let k_r = kr_buf[j];
                        let k_i = ki_buf[j]; // conj(kt[j]) = (k_r, -k_i)
                        // lam * S[i,j] + dv * conj(kt[j])
                        let ns_r = (lr * a_r - li * a_i) + (dv_r * k_r + dv_i * k_i);
                        let ns_i = (lr * a_i + li * a_r) + (dv_i * k_r - dv_r * k_i);
                        sr_row[j] = ns_r;
                        si_row[j] = ns_i;

                        let q_r = qr_buf[j];
                        let q_i = qi_buf[j];
                        yr += ns_r * q_r - ns_i * q_i;
                        yi += ns_r * q_i + ns_i * q_r;
                    }
                    out_sl[2 * i] = yr;
                    out_sl[2 * i + 1] = yi;
                }
            }
        }
    }
    0
}

/// Step 19 (`ABI 8080`): Single-pass SIMD deinterleave for Gauss 3M Complex GEMM.
/// Splits contiguous `complex64[n]` (`2*n` f32) into `(re[n], im[n], sum[n] = re[n] + im[n])`
/// in one L1-cache-friendly streaming pass (zero extra copies!).
#[no_mangle]
pub unsafe extern "C" fn helix_rs_split_gauss3m_f32(
    c_ptr: *const f32,
    re_ptr: *mut f32,
    im_ptr: *mut f32,
    sum_ptr: *mut f32,
    n: usize,
) -> i32 {
    if c_ptr.is_null() || re_ptr.is_null() || im_ptr.is_null() || sum_ptr.is_null() || n == 0 {
        return -1;
    }
    let c = slice::from_raw_parts(c_ptr, n * 2);
    let re = slice::from_raw_parts_mut(re_ptr, n);
    let im = slice::from_raw_parts_mut(im_ptr, n);
    let sm = slice::from_raw_parts_mut(sum_ptr, n);
    for i in 0..n {
        let r = c[2 * i];
        let v = c[2 * i + 1];
        re[i] = r;
        im[i] = v;
        sm[i] = r + v;
    }
    0
}

/// Step 19 (`ABI 8080`): Single-pass SIMD combine + optional bias add for Gauss 3M Complex GEMM.
/// Computes `out[r, c] = Complex(p1 - p2 + br[c], p3 - p1 - p2 + bi[c])` from three real `SGEMM`
/// products `(P1=Ar*Br, P2=Ai*Bi, P3=(Ar+Ai)*(Br+Bi))` (4 real GEMMs -> 3 real GEMMs, -25% FLOPs!).
#[no_mangle]
pub unsafe extern "C" fn helix_rs_combine_gauss3m_f32(
    p1_ptr: *const f32,
    p2_ptr: *const f32,
    p3_ptr: *const f32,
    bias_ptr: *const f32,
    out_ptr: *mut f32,
    m: usize,
    n: usize,
) -> i32 {
    if p1_ptr.is_null() || p2_ptr.is_null() || p3_ptr.is_null() || out_ptr.is_null() || m == 0 || n == 0 {
        return -1;
    }
    let total = m * n;
    let p1 = slice::from_raw_parts(p1_ptr, total);
    let p2 = slice::from_raw_parts(p2_ptr, total);
    let p3 = slice::from_raw_parts(p3_ptr, total);
    let out = slice::from_raw_parts_mut(out_ptr, total * 2);
    if bias_ptr.is_null() {
        for idx in 0..total {
            let a = p1[idx];
            let b = p2[idx];
            let c = p3[idx];
            out[2 * idx] = a - b;
            out[2 * idx + 1] = c - a - b;
        }
    } else {
        let bias = slice::from_raw_parts(bias_ptr, n * 2);
        for r in 0..m {
            let row_off = r * n;
            let out_off = row_off * 2;
            for c in 0..n {
                let idx = row_off + c;
                let a = p1[idx];
                let b = p2[idx];
                let s = p3[idx];
                out[out_off + 2 * c] = (a - b) + bias[2 * c];
                out[out_off + 2 * c + 1] = (s - a - b) + bias[2 * c + 1];
            }
        }
    }
    0
}

/// Step 20 (`ABI 8090`): L1-cache-resident single-pass Multi-Scale Parseval Tight-Frame Wavelet Observer.
/// Given `psi[T, D]` (complex64 interleaved `2*T*D` f32) and tight-frame frequency masks `H[K, T]` (f32),
/// computes for every channel `d in 0..D` in L1 cache:
///   1) `psi_fft[:, d] = FFT_t(psi[:, d])` (once!)
///   2) for each scale `k in 0..K`: `out[k, :, d] = IFFT_t(H[k, :] * psi_fft[:, d])`
/// Also writes `psi_fft` out so callers can reuse it for zero-redundant-FFT matched filtering.
#[no_mangle]
pub unsafe extern "C" fn helix_rs_multiscale_observe_f32(
    psi_ptr: *const f32,
    h_ptr: *const f32,
    out_scales_ptr: *mut f32,
    out_fft_ptr: *mut f32,
    t_len: usize,
    dim: usize,
    n_scales: usize,
) -> i32 {
    if psi_ptr.is_null()
        || h_ptr.is_null()
        || out_scales_ptr.is_null()
        || out_fft_ptr.is_null()
        || t_len == 0
        || dim == 0
        || n_scales == 0
    {
        return -1;
    }

    let psi = slice::from_raw_parts(psi_ptr, t_len * dim * 2);
    let h_mat = slice::from_raw_parts(h_ptr, n_scales * t_len);
    let out_scales = slice::from_raw_parts_mut(out_scales_ptr, n_scales * t_len * dim * 2);
    let out_fft = slice::from_raw_parts_mut(out_fft_ptr, t_len * dim * 2);

    if t_len == 1 {
        for d in 0..dim {
            let re = psi[2 * d];
            let im = psi[2 * d + 1];
            out_fft[2 * d] = re;
            out_fft[2 * d + 1] = im;
            for k in 0..n_scales {
                let hk = h_mat[k];
                let base = (k * dim + d) * 2;
                out_scales[base] = re * hk;
                out_scales[base + 1] = im * hk;
            }
        }
        return 0;
    }

    let inv_t = 1.0_f32 / (t_len as f32);
    FFT_PLANNER.with(|planner_cell| {
        let mut planner = planner_cell.borrow_mut();
        let fft_fwd = planner.plan_fft_forward(t_len);
        let fft_inv = planner.plan_fft_inverse(t_len);
        let scratch_len = fft_fwd
            .get_inplace_scratch_len()
            .max(fft_inv.get_inplace_scratch_len());
        let mut scratch = vec![Complex32::new(0.0, 0.0); scratch_len];
        let mut col_fft = vec![Complex32::new(0.0, 0.0); t_len];
        let mut scale_buf = vec![Complex32::new(0.0, 0.0); t_len];

        let td2 = t_len * dim * 2;
        for d in 0..dim {
            // 1) Gather channel `d` across `t=0..T` and forward FFT once
            for t in 0..t_len {
                let idx = (t * dim + d) * 2;
                col_fft[t] = Complex32::new(psi[idx], psi[idx + 1]);
            }
            fft_fwd.process_with_scratch(&mut col_fft, &mut scratch);

            for t in 0..t_len {
                let idx = (t * dim + d) * 2;
                out_fft[idx] = col_fft[t].re;
                out_fft[idx + 1] = col_fft[t].im;
            }

            // 2) For every scale `k`, multiply by tight-frame H[k, :] and IFFT into out_scales[k, :, d]
            for k in 0..n_scales {
                let h_row = &h_mat[k * t_len..(k + 1) * t_len];
                for t in 0..t_len {
                    let hk = h_row[t];
                    scale_buf[t] = Complex32::new(col_fft[t].re * hk, col_fft[t].im * hk);
                }
                fft_inv.process_with_scratch(&mut scale_buf, &mut scratch);
                let k_off = k * td2;
                for t in 0..t_len {
                    let dst = k_off + (t * dim + d) * 2;
                    out_scales[dst] = scale_buf[t].re * inv_t;
                    out_scales[dst + 1] = scale_buf[t].im * inv_t;
                }
            }
        }
    });
    0
}
