// Copyright (c) 2026 Lukas Hirsch
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The one 2:1 half-band resampler of ADR 0009 (offline).
//!
//! Both directions are causal and linear-phase with the same [`HALF_BAND`] taps,
//! so a filtered signal lags its input by [`GROUP_DELAY_16K`] samples at the
//! 16 kHz side. Each output is one `mul_add` chain over the taps in ascending
//! order from a zero accumulator (a placeholder: the fixed multi-accumulator
//! pairwise tree and the kernel tiers of ADR 0026 are not yet implemented);
//! samples before the start are zero.
//!
//! On x86-64 with AVX2 and FMA, found at run time, blocks of outputs are
//! computed side by side, one chain per lane, which changes no bit.
//!
//! - The functions are stateless whole-signal calls. Calling them per block
//!   restarts every block from silence and gives a different result without an
//!   error, so pass the whole signal.
//! - Output can leave [-1, 1] (a full-scale square wave overshoots by about
//!   14%), so a caller that casts to int16 must clip.

pub use crate::resample_coefficients::HALF_BAND;

/// One-way group delay of the filter in samples at 16 kHz.
///
/// Each of [`decimate_2x`] and [`interpolate_2x`] delays by this much, so the
/// narrowband round trip (16 kHz to 8 kHz and back) delays by twice this. At
/// 8 kHz the delay is `GROUP_DELAY_16K / 2` samples, a half-integer for the
/// odd value, so integer division by 2 is wrong.
pub const GROUP_DELAY_16K: usize = (HALF_BAND.len() - 1) / 2;

/// Outputs computed side by side: several vectors of chains, so that the
/// multiply-add units do not wait for one chain's result.
#[cfg(target_arch = "x86_64")]
const LANES: usize = 64;

/// Filters at 16 kHz and keeps the output at input indices 0, 2, 4, ... .
///
/// Output `i` is the filtered signal at input index `2 * i`, so it describes
/// input time `2 * i - GROUP_DELAY_16K` (in 16 kHz samples). The output has
/// `input.len().div_ceil(2)` samples: an odd-length input keeps its last sample's
/// position. DC gain is 1 within 0.0025 dB, and empty input gives empty output.
#[must_use]
pub fn decimate_2x(input: &[f32]) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: the two features `decimate_avx2` is compiled for were just detected.
        #[allow(unsafe_code)]
        return unsafe { decimate_avx2(input) };
    }
    decimate_plain(input)
}

/// [`decimate_2x`] one output at a time.
pub(crate) fn decimate_plain(input: &[f32]) -> Vec<f32> {
    (0..input.len().div_ceil(2))
        .map(|i| decimated(input, i))
        .collect()
}

/// Output `i` of the decimator.
fn decimated(input: &[f32], i: usize) -> f32 {
    let n = 2 * i;
    let mut acc = 0.0_f32;
    for (k, &tap) in HALF_BAND.iter().enumerate().take(n + 1) {
        acc = tap.mul_add(input[n - k], acc);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn decimate_avx2(input: &[f32]) -> Vec<f32> {
    decimate_lanes(input)
}

/// [`decimate_plain`] with [`LANES`] chains side by side wherever every tap reaches an input sample.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::inline_always)] // inlining compiles it with the caller's target features
#[inline(always)]
fn decimate_lanes(input: &[f32]) -> Vec<f32> {
    // Split by parity, the samples that neighbouring outputs need for one tap are neighbours too.
    let even: Vec<f32> = input.iter().step_by(2).copied().collect();
    let odd: Vec<f32> = input.iter().skip(1).step_by(2).copied().collect();
    let mut output = vec![0.0; even.len()];
    let head = GROUP_DELAY_16K.min(output.len()); // these reach before the start
    for (i, y) in output[..head].iter_mut().enumerate() {
        *y = decimated(input, i);
    }
    let (blocks, tail) = output[head..].as_chunks_mut::<LANES>();
    let done = head + blocks.len() * LANES;
    for (b, block) in blocks.iter_mut().enumerate() {
        let i = head + b * LANES;
        let mut acc = [0.0_f32; LANES];
        for (k, &tap) in HALF_BAND.iter().enumerate() {
            // input[2 * (i + lane) - k]
            let from = if k % 2 == 0 {
                &even[i - k / 2..]
            } else {
                &odd[i - k.div_ceil(2)..]
            };
            for (acc, &x) in acc.iter_mut().zip(&from[..LANES]) {
                *acc = tap.mul_add(x, *acc);
            }
        }
        *block = acc;
    }
    for (i, y) in (done..).zip(tail) {
        *y = decimated(input, i);
    }
    output
}

/// Inserts a zero after every sample and filters at 16 kHz with a gain of 2.
///
/// The output has exactly `2 * input.len()` samples, so the filter tail past the
/// end of the input is dropped. After the start-up transient the mean of each
/// output pair has DC gain 1 within 0.0025 dB; the two outputs of a pair differ
/// by about 4e-4 because of the 8 kHz image. Empty input gives empty output.
///
/// The taps that would multiply an inserted zero are left out of the sum. This
/// skip form is the canonical result, not an optimisation of the zero-stuffed
/// filter: the two can differ in the sign of a zero output.
///
/// A round trip `interpolate_2x(&decimate_2x(x))` has length `x.len()` for even
/// `x.len()` and `x.len() + 1` for odd, and delays by `2 * GROUP_DELAY_16K`.
#[must_use]
pub fn interpolate_2x(input: &[f32]) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: the two features `interpolate_avx2` is compiled for were just detected.
        #[allow(unsafe_code)]
        return unsafe { interpolate_avx2(input) };
    }
    interpolate_plain(input)
}

/// [`interpolate_2x`] one output at a time.
pub(crate) fn interpolate_plain(input: &[f32]) -> Vec<f32> {
    (0..2 * input.len())
        .map(|n| interpolated(input, n))
        .collect()
}

/// Output `n` of the interpolator.
fn interpolated(input: &[f32], n: usize) -> f32 {
    let mut acc = 0.0_f32;
    for k in (n % 2..HALF_BAND.len().min(n + 1)).step_by(2) {
        acc = HALF_BAND[k].mul_add(input[(n - k) / 2], acc);
    }
    // The factor 2 restores the amplitude lost to the inserted zeros; it is exact.
    2.0 * acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn interpolate_avx2(input: &[f32]) -> Vec<f32> {
    interpolate_lanes(input)
}

/// [`interpolate_plain`] with the chains of [`LANES`] input samples side by side wherever every tap
/// reaches an input sample.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::inline_always)] // inlining compiles it with the caller's target features
#[inline(always)]
fn interpolate_lanes(input: &[f32]) -> Vec<f32> {
    let mut output = vec![0.0; 2 * input.len()];
    let head = 2 * GROUP_DELAY_16K.min(input.len()); // these reach before the start
    for (n, y) in output[..head].iter_mut().enumerate() {
        *y = interpolated(input, n);
    }
    let (blocks, tail) = output[head..].as_chunks_mut::<{ 2 * LANES }>();
    let done = head + blocks.len() * 2 * LANES;
    for (b, block) in blocks.iter_mut().enumerate() {
        let m = head / 2 + b * LANES;
        // The two outputs of an input sample: the even taps and the odd taps.
        let mut acc = [[0.0_f32; LANES]; 2];
        for (k, &tap) in HALF_BAND.iter().enumerate() {
            // input[(n - k) / 2] for n = 2 * (m + lane) + k % 2
            let from = &input[m - k / 2..][..LANES];
            for (acc, &x) in acc[k % 2].iter_mut().zip(from) {
                *acc = tap.mul_add(x, *acc);
            }
        }
        for (lane, pair) in block.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            *pair = [2.0 * acc[0][lane], 2.0 * acc[1][lane]];
        }
    }
    for (n, y) in (done..).zip(tail) {
        *y = interpolated(input, n);
    }
    output
}
