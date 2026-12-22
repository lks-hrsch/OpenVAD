// Copyright (c) 2026 Lukas Hirsch
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What the audio representations of the notebook `09_speed` cost per 16 ms step of one stream, and what the kernel
//! tiers of ADR 0026 gain. A measuring tool, not engine code.
//!
//! ```sh
//! taskset -c 8 cargo run --release --locked -p openvad-core --example frontend_speed > training/notebooks/09_speed.json
//! ```
//!
//! Every kernel is written once over [`Lanes`], so all tiers run the same operations in the same order: 16 partial
//! accumulators per dot product, rows padded with zeros to a multiple of 16, a pairwise tree at the end, and an
//! explicit fused multiply-add. The tool stops if a tier differs from `scalar` in one bit.
//!
//! The tables are built with the f64 functions of the standard library, so their last bit may differ between
//! machines. That is fine for timing; the engine would need committed tables.

// The workspace denies unsafe code; intrinsics need it. The contract of every `unsafe fn` here is the same: the CPU
// has the features of the tier. Slice bounds are checked in debug builds.
#![allow(unsafe_code, unsafe_op_in_unsafe_fn)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::inline_always, // an intrinsic is inlined only once its caller is inside the `target_feature` function
    clippy::many_single_char_names,
    clippy::needless_range_loop, // one index runs over several arrays at once
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::wildcard_imports // of std::arch
)]

#[cfg(target_arch = "x86_64")]
use std::arch::asm;
use std::f64::consts::PI;
use std::hint::black_box;
use std::ops::{Deref, DerefMut};
use std::process::Command;
use std::time::{Duration, Instant};

const RATE: f64 = 16_000.0;
const WINDOW: usize = 512;
const STEP: usize = 256;
const HALF: usize = STEP / 2;
const BINS: usize = STEP + 1;
const BANDS: usize = 40;
const COEFFICIENTS: usize = 13;
const FILTERS: usize = 64; // notebook 04
const TAPS: usize = 401; // notebook 07
const OUTPUTS: usize = 64; // first layer of the model
const KERNEL: usize = 3; // first layer of the model
const FLOOR: f32 = 1e-10; // under the logarithm and the cube root

const fn pad(n: usize) -> usize {
    n.next_multiple_of(16)
}

/// `len` floats that start on a cache line: an unaligned 512-bit load would always touch two.
#[derive(Clone)]
struct Buffer {
    lines: Vec<Line>,
    len: usize,
}

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Line(#[allow(dead_code)] [f32; 16]); // read through the pointers of `Buffer`

impl Buffer {
    fn zeros(len: usize) -> Self {
        let lines = vec![Line([0.0; 16]); len.div_ceil(16)];
        Self { lines, len }
    }
}

impl Deref for Buffer {
    type Target = [f32];
    #[inline(always)]
    fn deref(&self) -> &[f32] {
        // SAFETY: a `Line` is 16 floats without padding, and `len` floats fit into the lines.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.len) }
    }
}

impl DerefMut for Buffer {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as in `deref`.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }
}

/// The vector type of a tier: `N` lanes of `f32`.
trait Lanes: Copy {
    const N: usize;
    unsafe fn splat(x: f32) -> Self;
    unsafe fn load(x: &[f32], at: usize) -> Self;
    unsafe fn store(self, x: &mut [f32], at: usize);
    unsafe fn add(self, b: Self) -> Self;
    unsafe fn sub(self, b: Self) -> Self;
    unsafe fn mul(self, b: Self) -> Self;
    /// `self * b + c`, rounded once.
    unsafe fn mul_add(self, b: Self, c: Self) -> Self;
    /// `c - self * b`, rounded once.
    unsafe fn neg_mul_add(self, b: Self, c: Self) -> Self;
    unsafe fn sqrt(self) -> Self;
    /// `(m, e)` with `self = m * 2^e` and m in [sqrt(1/2), sqrt(2)), for positive normal values.
    unsafe fn split(self) -> (Self, Self);
    /// `self * 2^n`, where `shifted` is n + `ROUND`: its low mantissa bits hold the integer n.
    unsafe fn scale(self, shifted: Self) -> Self;
    unsafe fn reverse(self) -> Self;
    /// The even and the odd elements of `a` followed by `b`.
    unsafe fn unzip(a: Self, b: Self) -> (Self, Self);
    /// A matrix of 16 rows of 16.
    unsafe fn transpose(from: &[f32], to: &mut [f32]);
    /// The canonical tree over 16 accumulators, in the first `16 / N` vectors: i + (i + 8), then 4, 2 and 1 apart.
    unsafe fn sum(accumulators: &[Self; 16]) -> f32;
}

const ROUND: f32 = 12_582_912.0; // 1.5 * 2^23: adding it rounds to an integer, ties to even
const SQRT_HALF: i32 = 0x3f35_04f3;
const EXPONENT: i32 = 0xff80_0000_u32.cast_signed();
const ONE: i32 = 0x3f80_0000;

/// One lane. With `ASM`, the fused operations and the square root are single-lane instructions that the compiler cannot
/// combine: without it, the compiler vectorises the scalar code as soon as it may use FMA instructions.
#[derive(Clone, Copy)]
struct One<const ASM: bool>(f32);

impl<const ASM: bool> Lanes for One<ASM> {
    const N: usize = 1;
    #[inline(always)]
    unsafe fn splat(x: f32) -> Self {
        Self(x)
    }
    #[inline(always)]
    unsafe fn load(x: &[f32], at: usize) -> Self {
        Self(*x.get_unchecked(at))
    }
    #[inline(always)]
    unsafe fn store(self, x: &mut [f32], at: usize) {
        *x.get_unchecked_mut(at) = self.0;
    }
    #[inline(always)]
    unsafe fn add(self, b: Self) -> Self {
        Self(self.0 + b.0)
    }
    #[inline(always)]
    unsafe fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0)
    }
    #[inline(always)]
    unsafe fn mul(self, b: Self) -> Self {
        Self(self.0 * b.0)
    }
    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        if ASM {
            let mut sum = c.0;
            asm!("vfmadd231ss {}, {}, {}", inout(xmm_reg) sum, in(xmm_reg) self.0, in(xmm_reg) b.0, options(pure, nomem, nostack, preserves_flags));
            return Self(sum);
        }
        Self(self.0.mul_add(b.0, c.0))
    }
    #[inline(always)]
    unsafe fn neg_mul_add(self, b: Self, c: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        if ASM {
            let mut sum = c.0;
            asm!("vfnmadd231ss {}, {}, {}", inout(xmm_reg) sum, in(xmm_reg) self.0, in(xmm_reg) b.0, options(pure, nomem, nostack, preserves_flags));
            return Self(sum);
        }
        Self((-self.0).mul_add(b.0, c.0))
    }
    #[inline(always)]
    unsafe fn sqrt(self) -> Self {
        #[cfg(target_arch = "x86_64")]
        if ASM {
            let root;
            asm!("vsqrtss {0}, {1}, {1}", lateout(xmm_reg) root, in(xmm_reg) self.0, options(pure, nomem, nostack, preserves_flags));
            return Self(root);
        }
        Self(self.0.sqrt())
    }
    #[inline(always)]
    unsafe fn split(self) -> (Self, Self) {
        let bits = self.0.to_bits().cast_signed();
        let above = bits.wrapping_sub(SQRT_HALF);
        let mantissa = bits.wrapping_sub(above & EXPONENT);
        (
            Self(f32::from_bits(mantissa.cast_unsigned())),
            Self((above >> 23) as f32),
        )
    }
    #[inline(always)]
    unsafe fn scale(self, shifted: Self) -> Self {
        let power = (shifted.0.to_bits().cast_signed() << 23).wrapping_add(ONE);
        Self(self.0 * f32::from_bits(power.cast_unsigned()))
    }
    #[inline(always)]
    unsafe fn reverse(self) -> Self {
        self
    }
    #[inline(always)]
    unsafe fn unzip(a: Self, b: Self) -> (Self, Self) {
        (a, b)
    }
    #[inline(always)]
    unsafe fn transpose(from: &[f32], to: &mut [f32]) {
        for row in 0..16 {
            for column in 0..16 {
                to[16 * column + row] = from[16 * row + column];
            }
        }
    }
    #[inline(always)]
    unsafe fn sum(accumulators: &[Self; 16]) -> f32 {
        let mut a = accumulators.map(|a| a.0);
        let mut half = 8;
        while half > 0 {
            for i in 0..half {
                a[i] += a[i + half];
            }
            half /= 2;
        }
        a[0]
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{EXPONENT, Lanes, ONE, SQRT_HALF};

    #[derive(Clone, Copy)]
    pub struct Avx2(__m256);
    #[derive(Clone, Copy)]
    pub struct Avx512(__m512);

    /// The last three levels of the tree.
    #[inline(always)]
    unsafe fn sum8(a: __m256) -> f32 {
        let a = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
        let a = _mm_add_ps(a, _mm_movehl_ps(a, a));
        _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps::<1>(a, a)))
    }

    /// Transposes the 8 x 8 block at `from` (rows 16 apart) into the block at `to`.
    #[inline(always)]
    unsafe fn transpose8(from: &[f32], at: usize, to: &mut [f32], to_at: usize) {
        let mut r = [_mm256_setzero_ps(); 8];
        for i in 0..8 {
            r[i] = Avx2::load(from, at + 16 * i).0;
        }
        let mut t = r;
        for i in 0..4 {
            t[2 * i] = _mm256_unpacklo_ps(r[2 * i], r[2 * i + 1]);
            t[2 * i + 1] = _mm256_unpackhi_ps(r[2 * i], r[2 * i + 1]);
        }
        for i in [0, 4] {
            r[i] = _mm256_shuffle_ps::<0x44>(t[i], t[i + 2]);
            r[i + 1] = _mm256_shuffle_ps::<0xee>(t[i], t[i + 2]);
            r[i + 2] = _mm256_shuffle_ps::<0x44>(t[i + 1], t[i + 3]);
            r[i + 3] = _mm256_shuffle_ps::<0xee>(t[i + 1], t[i + 3]);
        }
        for i in 0..4 {
            Avx2(_mm256_permute2f128_ps::<0x20>(r[i], r[i + 4])).store(to, to_at + 16 * i);
            Avx2(_mm256_permute2f128_ps::<0x31>(r[i], r[i + 4])).store(to, to_at + 16 * (i + 4));
        }
    }

    impl Lanes for Avx2 {
        const N: usize = 8;
        #[inline(always)]
        unsafe fn splat(x: f32) -> Self {
            Self(_mm256_set1_ps(x))
        }
        #[inline(always)]
        unsafe fn load(x: &[f32], at: usize) -> Self {
            debug_assert!(at + 8 <= x.len());
            Self(_mm256_loadu_ps(x.as_ptr().add(at)))
        }
        #[inline(always)]
        unsafe fn store(self, x: &mut [f32], at: usize) {
            debug_assert!(at + 8 <= x.len());
            _mm256_storeu_ps(x.as_mut_ptr().add(at), self.0);
        }
        #[inline(always)]
        unsafe fn add(self, b: Self) -> Self {
            Self(_mm256_add_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn sub(self, b: Self) -> Self {
            Self(_mm256_sub_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn mul(self, b: Self) -> Self {
            Self(_mm256_mul_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn mul_add(self, b: Self, c: Self) -> Self {
            Self(_mm256_fmadd_ps(self.0, b.0, c.0))
        }
        #[inline(always)]
        unsafe fn neg_mul_add(self, b: Self, c: Self) -> Self {
            Self(_mm256_fnmadd_ps(self.0, b.0, c.0))
        }
        #[inline(always)]
        unsafe fn sqrt(self) -> Self {
            Self(_mm256_sqrt_ps(self.0))
        }
        #[inline(always)]
        unsafe fn split(self) -> (Self, Self) {
            let bits = _mm256_castps_si256(self.0);
            let above = _mm256_sub_epi32(bits, _mm256_set1_epi32(SQRT_HALF));
            let exponent = _mm256_and_si256(above, _mm256_set1_epi32(EXPONENT));
            (
                Self(_mm256_castsi256_ps(_mm256_sub_epi32(bits, exponent))),
                Self(_mm256_cvtepi32_ps(_mm256_srai_epi32::<23>(above))),
            )
        }
        #[inline(always)]
        unsafe fn scale(self, shifted: Self) -> Self {
            let n = _mm256_slli_epi32::<23>(_mm256_castps_si256(shifted.0));
            let power = _mm256_castsi256_ps(_mm256_add_epi32(n, _mm256_set1_epi32(ONE)));
            Self(_mm256_mul_ps(self.0, power))
        }
        #[inline(always)]
        unsafe fn reverse(self) -> Self {
            let index = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
            Self(_mm256_permutevar8x32_ps(self.0, index))
        }
        #[inline(always)]
        unsafe fn unzip(a: Self, b: Self) -> (Self, Self) {
            // within the 128-bit halves first, then the middle two pairs change places
            let even = _mm256_castps_pd(_mm256_shuffle_ps::<0x88>(a.0, b.0));
            let odd = _mm256_castps_pd(_mm256_shuffle_ps::<0xdd>(a.0, b.0));
            (
                Self(_mm256_castpd_ps(_mm256_permute4x64_pd::<0xd8>(even))),
                Self(_mm256_castpd_ps(_mm256_permute4x64_pd::<0xd8>(odd))),
            )
        }
        #[inline(always)]
        unsafe fn transpose(from: &[f32], to: &mut [f32]) {
            for (row, column) in [(0, 0), (0, 8), (8, 0), (8, 8)] {
                transpose8(from, 16 * row + column, to, 16 * column + row);
            }
        }
        #[inline(always)]
        unsafe fn sum(accumulators: &[Self; 16]) -> f32 {
            sum8(_mm256_add_ps(accumulators[0].0, accumulators[1].0))
        }
    }

    impl Lanes for Avx512 {
        const N: usize = 16;
        #[inline(always)]
        unsafe fn splat(x: f32) -> Self {
            Self(_mm512_set1_ps(x))
        }
        #[inline(always)]
        unsafe fn load(x: &[f32], at: usize) -> Self {
            debug_assert!(at + 16 <= x.len());
            Self(_mm512_loadu_ps(x.as_ptr().add(at)))
        }
        #[inline(always)]
        unsafe fn store(self, x: &mut [f32], at: usize) {
            debug_assert!(at + 16 <= x.len());
            _mm512_storeu_ps(x.as_mut_ptr().add(at), self.0);
        }
        #[inline(always)]
        unsafe fn add(self, b: Self) -> Self {
            Self(_mm512_add_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn sub(self, b: Self) -> Self {
            Self(_mm512_sub_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn mul(self, b: Self) -> Self {
            Self(_mm512_mul_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn mul_add(self, b: Self, c: Self) -> Self {
            Self(_mm512_fmadd_ps(self.0, b.0, c.0))
        }
        #[inline(always)]
        unsafe fn neg_mul_add(self, b: Self, c: Self) -> Self {
            Self(_mm512_fnmadd_ps(self.0, b.0, c.0))
        }
        #[inline(always)]
        unsafe fn sqrt(self) -> Self {
            Self(_mm512_sqrt_ps(self.0))
        }
        #[inline(always)]
        unsafe fn split(self) -> (Self, Self) {
            let bits = _mm512_castps_si512(self.0);
            let above = _mm512_sub_epi32(bits, _mm512_set1_epi32(SQRT_HALF));
            let exponent = _mm512_and_si512(above, _mm512_set1_epi32(EXPONENT));
            (
                Self(_mm512_castsi512_ps(_mm512_sub_epi32(bits, exponent))),
                Self(_mm512_cvtepi32_ps(_mm512_srai_epi32::<23>(above))),
            )
        }
        #[inline(always)]
        unsafe fn scale(self, shifted: Self) -> Self {
            let n = _mm512_slli_epi32::<23>(_mm512_castps_si512(shifted.0));
            let power = _mm512_castsi512_ps(_mm512_add_epi32(n, _mm512_set1_epi32(ONE)));
            Self(_mm512_mul_ps(self.0, power))
        }
        #[inline(always)]
        unsafe fn reverse(self) -> Self {
            let index = _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
            Self(_mm512_permutexvar_ps(index, self.0))
        }
        #[inline(always)]
        unsafe fn unzip(a: Self, b: Self) -> (Self, Self) {
            let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            let odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
            (
                Self(_mm512_permutex2var_ps(a.0, even, b.0)),
                Self(_mm512_permutex2var_ps(a.0, odd, b.0)),
            )
        }
        #[inline(always)]
        unsafe fn transpose(from: &[f32], to: &mut [f32]) {
            let mut r = [_mm512_setzero_ps(); 16];
            for i in 0..16 {
                r[i] = Self::load(from, 16 * i).0;
            }
            // 4 x 4 blocks inside the 128-bit quarters, as for AVX2
            let mut t = r;
            for i in 0..8 {
                t[2 * i] = _mm512_unpacklo_ps(r[2 * i], r[2 * i + 1]);
                t[2 * i + 1] = _mm512_unpackhi_ps(r[2 * i], r[2 * i + 1]);
            }
            for i in [0, 4, 8, 12] {
                r[i] = _mm512_shuffle_ps::<0x44>(t[i], t[i + 2]);
                r[i + 1] = _mm512_shuffle_ps::<0xee>(t[i], t[i + 2]);
                r[i + 2] = _mm512_shuffle_ps::<0x44>(t[i + 1], t[i + 3]);
                r[i + 3] = _mm512_shuffle_ps::<0xee>(t[i + 1], t[i + 3]);
            }
            // then the 4 x 4 matrix of quarters
            for i in 0..4 {
                let low = _mm512_shuffle_f32x4::<0x88>(r[i], r[i + 4]);
                let high = _mm512_shuffle_f32x4::<0xdd>(r[i], r[i + 4]);
                let low2 = _mm512_shuffle_f32x4::<0x88>(r[i + 8], r[i + 12]);
                let high2 = _mm512_shuffle_f32x4::<0xdd>(r[i + 8], r[i + 12]);
                Self(_mm512_shuffle_f32x4::<0x88>(low, low2)).store(to, 16 * i);
                Self(_mm512_shuffle_f32x4::<0x88>(high, high2)).store(to, 16 * (i + 4));
                Self(_mm512_shuffle_f32x4::<0xdd>(low, low2)).store(to, 16 * (i + 8));
                Self(_mm512_shuffle_f32x4::<0xdd>(high, high2)).store(to, 16 * (i + 12));
            }
        }
        #[inline(always)]
        unsafe fn sum(accumulators: &[Self; 16]) -> f32 {
            let a = accumulators[0].0;
            let high = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a)));
            sum8(_mm256_add_ps(_mm512_castps512_ps256(a), high))
        }
    }
}

/// Compiled for the Mac, never run by the author of this file: check the bitwise comparison there first.
#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    use super::{EXPONENT, Lanes, ONE, SQRT_HALF};

    #[derive(Clone, Copy)]
    pub struct Neon(float32x4_t);

    impl Lanes for Neon {
        const N: usize = 4;
        #[inline(always)]
        unsafe fn splat(x: f32) -> Self {
            Self(vdupq_n_f32(x))
        }
        #[inline(always)]
        unsafe fn load(x: &[f32], at: usize) -> Self {
            debug_assert!(at + 4 <= x.len());
            Self(vld1q_f32(x.as_ptr().add(at)))
        }
        #[inline(always)]
        unsafe fn store(self, x: &mut [f32], at: usize) {
            debug_assert!(at + 4 <= x.len());
            vst1q_f32(x.as_mut_ptr().add(at), self.0);
        }
        #[inline(always)]
        unsafe fn add(self, b: Self) -> Self {
            Self(vaddq_f32(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn sub(self, b: Self) -> Self {
            Self(vsubq_f32(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn mul(self, b: Self) -> Self {
            Self(vmulq_f32(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn mul_add(self, b: Self, c: Self) -> Self {
            Self(vfmaq_f32(c.0, self.0, b.0))
        }
        #[inline(always)]
        unsafe fn neg_mul_add(self, b: Self, c: Self) -> Self {
            Self(vfmsq_f32(c.0, self.0, b.0))
        }
        #[inline(always)]
        unsafe fn sqrt(self) -> Self {
            Self(vsqrtq_f32(self.0))
        }
        #[inline(always)]
        unsafe fn split(self) -> (Self, Self) {
            let bits = vreinterpretq_s32_f32(self.0);
            let above = vsubq_s32(bits, vdupq_n_s32(SQRT_HALF));
            let exponent = vandq_s32(above, vdupq_n_s32(EXPONENT));
            (
                Self(vreinterpretq_f32_s32(vsubq_s32(bits, exponent))),
                Self(vcvtq_f32_s32(vshrq_n_s32::<23>(above))),
            )
        }
        #[inline(always)]
        unsafe fn scale(self, shifted: Self) -> Self {
            let n = vshlq_n_s32::<23>(vreinterpretq_s32_f32(shifted.0));
            let power = vreinterpretq_f32_s32(vaddq_s32(n, vdupq_n_s32(ONE)));
            Self(vmulq_f32(self.0, power))
        }
        #[inline(always)]
        unsafe fn reverse(self) -> Self {
            let pairs = vrev64q_f32(self.0);
            Self(vextq_f32::<2>(pairs, pairs))
        }
        #[inline(always)]
        unsafe fn unzip(a: Self, b: Self) -> (Self, Self) {
            (Self(vuzp1q_f32(a.0, b.0)), Self(vuzp2q_f32(a.0, b.0)))
        }
        #[inline(always)]
        unsafe fn transpose(from: &[f32], to: &mut [f32]) {
            for block in 0..16 {
                let (row, column) = (4 * (block / 4), 4 * (block % 4));
                let mut r = [Self::splat(0.0); 4];
                for i in 0..4 {
                    r[i] = Self::load(from, 16 * (row + i) + column);
                }
                let mut t = [vdupq_n_f64(0.0); 4];
                for i in [0, 2] {
                    t[i] = vreinterpretq_f64_f32(vtrn1q_f32(r[i].0, r[i + 1].0));
                    t[i + 1] = vreinterpretq_f64_f32(vtrn2q_f32(r[i].0, r[i + 1].0));
                }
                for i in 0..2 {
                    let first = Self(vreinterpretq_f32_f64(vtrn1q_f64(t[i], t[i + 2])));
                    let second = Self(vreinterpretq_f32_f64(vtrn2q_f64(t[i], t[i + 2])));
                    first.store(to, 16 * (column + i) + row);
                    second.store(to, 16 * (column + i + 2) + row);
                }
            }
        }
        #[inline(always)]
        unsafe fn sum(accumulators: &[Self; 16]) -> f32 {
            let [a, b, c, d, ..] = accumulators;
            let sum = vaddq_f32(vaddq_f32(a.0, c.0), vaddq_f32(b.0, d.0));
            vpadds_f32(vadd_f32(vget_low_f32(sum), vget_high_f32(sum)))
        }
    }
}

/// `R` dot products of `x[at..at + len]` with the rows `first..first + R` of `weights`, `len` a multiple of 16.
/// Several rows at once keep the FMA units busy: one row alone waits for the latency of its accumulators.
#[inline(always)]
unsafe fn dots<V: Lanes, const R: usize>(
    weights: &[f32],
    first: usize,
    x: &[f32],
    at: usize,
    len: usize,
) -> [f32; R] {
    let mut accumulators = [[V::splat(0.0); 16]; R];
    let mut i = 0;
    while i < len {
        for j in 0..16 / V::N {
            let value = V::load(x, at + i + j * V::N);
            for r in 0..R {
                let weight = V::load(weights, (first + r) * len + i + j * V::N);
                accumulators[r][j] = weight.mul_add(value, accumulators[r][j]);
            }
        }
        i += 16;
    }
    let mut out = [0.0; R];
    for r in 0..R {
        out[r] = V::sum(&accumulators[r]);
    }
    out
}

/// `out = weights * x`, row-major, with `x` padded to a multiple of 16.
#[inline(always)]
unsafe fn matvec<V: Lanes>(weights: &[f32], x: &[f32], out: &mut [f32]) {
    let mut row = 0;
    while row + 4 <= out.len() {
        out[row..row + 4].copy_from_slice(&dots::<V, 4>(weights, row, x, 0, x.len()));
        row += 4;
    }
    while row < out.len() {
        out[row] = dots::<V, 1>(weights, row, x, 0, x.len())[0];
        row += 1;
    }
}

// The logarithm's and the exponential's polynomials are this file's own least-squares fits on Chebyshev nodes:
// ln(1 + f) = f - f^2 / 2 + f^3 P(f) and exp(r) = 1 + r + r^2 Q(r). `check` compares both with f64.
const LN: [f32; 9] = [
    7.149_754e-2,
    -1.157_120_1e-1,
    1.166_151_1e-1,
    -1.241_105e-1,
    1.424_993_7e-1,
    -1.666_848e-1,
    2.000_070_8e-1,
    -2.499_999e-1,
    3.333_333e-1,
];
const EXP: [f32; 5] = [
    1.393_454_5e-3,
    8.363_777e-3,
    4.166_645_6e-2,
    1.666_657_3e-1,
    0.5,
];
const LN_OPS: usize = 17;
const EXP_OPS: usize = 12;
const LN2_HIGH: f32 = 0.693_359_4; // few enough bits that a product with an exponent is exact
const LN2_LOW: f32 = -2.121_944_4e-4;

#[inline(always)]
unsafe fn ln<V: Lanes>(x: V) -> V {
    let (m, e) = x.split();
    let f = m.sub(V::splat(1.0));
    let mut p = V::splat(LN[0]);
    for c in &LN[1..] {
        p = p.mul_add(f, V::splat(*c));
    }
    let square = f.mul(f);
    let tail = p.mul(f).mul_add(square, e.mul(V::splat(LN2_LOW)));
    let tail = square.neg_mul_add(V::splat(0.5), tail);
    e.mul_add(V::splat(LN2_HIGH), f.add(tail))
}

#[inline(always)]
unsafe fn exp<V: Lanes>(x: V) -> V {
    let shifted = x.mul_add(V::splat(std::f32::consts::LOG2_E), V::splat(ROUND));
    let n = shifted.sub(V::splat(ROUND));
    let r = n.neg_mul_add(V::splat(LN2_HIGH), x);
    let r = n.neg_mul_add(V::splat(LN2_LOW), r);
    let mut q = V::splat(EXP[0]);
    for c in &EXP[1..] {
        q = q.mul_add(r, V::splat(*c));
    }
    q.mul_add(r.mul(r), r).add(V::splat(1.0)).scale(shifted)
}

/// One part of a front end: `step` does the work of one stream for 16 ms.
trait Kernel: Clone {
    unsafe fn step<V: Lanes>(&mut self);
    fn output(&self) -> &[f32];
}

/// 256 new samples per step from a repeating noise signal.
#[derive(Clone)]
struct Audio {
    signal: Buffer,
    at: usize,
}

impl Audio {
    fn new(signal: Buffer) -> Self {
        assert_eq!(signal.len() % STEP, 0);
        Self { signal, at: 0 }
    }

    /// Shifts the history by one step and appends the new samples at its end (`len` samples long).
    #[inline(always)]
    fn append(&mut self, history: &mut [f32], len: usize) {
        history.copy_within(STEP..len, 0);
        history[len - STEP..len].copy_from_slice(&self.signal[self.at..self.at + STEP]);
        self.at = (self.at + STEP) % self.signal.len();
    }
}

type Complex<V> = (V, V);

#[inline(always)]
unsafe fn rotate<V: Lanes>(a: Complex<V>, w: Complex<V>) -> Complex<V> {
    (
        a.1.neg_mul_add(w.1, a.0.mul(w.0)),
        a.0.mul_add(w.1, a.1.mul(w.0)),
    )
}

/// The DFT of length 4.
#[inline(always)]
unsafe fn butterfly<V: Lanes>([a, b, c, d]: [Complex<V>; 4]) -> [Complex<V>; 4] {
    let (even, even_minus) = ((a.0.add(c.0), a.1.add(c.1)), (a.0.sub(c.0), a.1.sub(c.1)));
    let (odd, odd_minus) = ((b.0.add(d.0), b.1.add(d.1)), (b.0.sub(d.0), b.1.sub(d.1)));
    [
        (even.0.add(odd.0), even.1.add(odd.1)),
        (even_minus.0.add(odd_minus.1), even_minus.1.sub(odd_minus.0)),
        (even.0.sub(odd.0), even.1.sub(odd.1)),
        (even_minus.0.sub(odd_minus.1), even_minus.1.add(odd_minus.0)),
    ]
}

/// The DFTs of length 16 down the columns `column..column + N` of a 16 x 16 matrix.
#[inline(always)]
unsafe fn fft16<V: Lanes>(
    re: &[f32],
    im: &[f32],
    column: usize,
    roots: &[[f32; 2]; 10],
) -> [Complex<V>; 16] {
    let zero = (V::splat(0.0), V::splat(0.0));
    let mut inner = [[zero; 4]; 4];
    for j in 0..4 {
        let mut x = [zero; 4];
        for m in 0..4 {
            let at = 16 * (j + 4 * m) + column;
            x[m] = (V::load(re, at), V::load(im, at));
        }
        let x = butterfly(x);
        for k in 0..4 {
            let [cos, sin] = roots[j * k];
            inner[k][j] = if j * k == 0 {
                x[k]
            } else {
                rotate(x[k], (V::splat(cos), V::splat(sin)))
            };
        }
    }
    let mut out = [zero; 16];
    for k in 0..4 {
        let y = butterfly(inner[k]);
        for m in 0..4 {
            out[k + 4 * m] = y[m];
        }
    }
    out
}

/// Hann window, real FFT of 512 samples and the power of its 257 bins. The FFT is a complex one of 256 = 16 x 16
/// points: columns, twiddles, a transposition, columns again, and the step from the complex to the real spectrum.
#[derive(Clone)]
struct Fft {
    audio: Audio,
    history: Buffer,
    window: Buffer,
    roots16: [[f32; 2]; 10],
    roots256: [Buffer; 2],
    roots512: [Buffer; 2],
    power: Buffer,
}

impl Fft {
    fn new(audio: Audio) -> Self {
        let root = |k: usize, n: usize| {
            let angle = -2.0 * PI * k as f64 / n as f64;
            [angle.cos(), angle.sin()]
        };
        Self {
            audio,
            history: Buffer::zeros(WINDOW),
            window: table(WINDOW, hann),
            roots16: std::array::from_fn(|k| root(k, 16).map(|x| x as f32)),
            roots256: [0, 1].map(|part| table(256, |i| root((i / 16) * (i % 16), 256)[part])),
            roots512: [0, 1].map(|part| table(HALF, |k| root(k, WINDOW)[part])),
            power: Buffer::zeros(pad(BINS)),
        }
    }
}

#[repr(align(64))]
struct Scratch([[f32; pad(BINS)]; 4]);

impl Kernel for Fft {
    #[inline(always)]
    unsafe fn step<V: Lanes>(&mut self) {
        self.audio.append(&mut self.history, WINDOW);
        // On the stack: the compiler vectorises the scalar code only if it knows that these do not overlap.
        let Scratch([re, im, re2, im2]) = &mut Scratch([[0.0; pad(BINS)]; 4]);
        for i in (0..STEP).step_by(V::N) {
            let [a, b] = [2 * i, 2 * i + V::N]
                .map(|at| V::load(&self.history, at).mul(V::load(&self.window, at)));
            let (even, odd) = V::unzip(a, b);
            even.store(re, i);
            odd.store(im, i);
        }
        for column in (0..16).step_by(V::N) {
            let x = fft16::<V>(re, im, column, &self.roots16);
            for k in 0..16 {
                let at = 16 * k + column;
                let root = (
                    V::load(&self.roots256[0], at),
                    V::load(&self.roots256[1], at),
                );
                let y = if k == 0 { x[k] } else { rotate(x[k], root) };
                y.0.store(re2, at);
                y.1.store(im2, at);
            }
        }
        V::transpose(re2, re);
        V::transpose(im2, im);
        for column in (0..16).step_by(V::N) {
            let x = fft16::<V>(re, im, column, &self.roots16);
            for k in 0..16 {
                x[k].0.store(re2, 16 * k + column);
                x[k].1.store(im2, 16 * k + column);
            }
        }
        (re2[256], im2[256]) = (re2[0], im2[0]); // the complex spectrum repeats after 256 bins
        let half = V::splat(0.5);
        for k in (0..HALF).step_by(V::N) {
            let mirrored = 256 - k - (V::N - 1);
            let a = (V::load(re2, k), V::load(im2, k));
            let b = (
                V::load(re2, mirrored).reverse(),
                V::load(im2, mirrored).reverse(),
            );
            // the spectra of the even and of the odd samples
            let even = (a.0.add(b.0).mul(half), a.1.sub(b.1).mul(half));
            let odd = (a.1.add(b.1).mul(half), b.0.sub(a.0).mul(half));
            let root = (V::load(&self.roots512[0], k), V::load(&self.roots512[1], k));
            let odd = rotate(odd, root);
            let low = (even.0.add(odd.0), even.1.add(odd.1));
            let high = (even.0.sub(odd.0), even.1.sub(odd.1));
            low.0
                .mul_add(low.0, low.1.mul(low.1))
                .store(&mut self.power, k);
            high.0
                .mul_add(high.0, high.1.mul(high.1))
                .reverse()
                .store(&mut self.power, mirrored);
        }
        self.power[HALF] = re2[HALF].mul_add(re2[HALF], im2[HALF] * im2[HALF]);
    }
    fn output(&self) -> &[f32] {
        &self.power[..BINS]
    }
}

#[derive(Clone, Copy)]
enum Function {
    Sqrt,
    Ln,
    /// exp(ln(x) / 3) with the polynomials that PCEN needs anyway; a cube root of its own could be cheaper.
    CubeRoot,
}

#[derive(Clone)]
struct Compress {
    function: Function,
    input: Buffer,
    out: Buffer,
    n: usize,
}

impl Compress {
    fn new(function: Function, n: usize, noise: &mut Noise) -> Self {
        // powers between 1e-9 and 1e3, evenly in decibels
        let input = table(n, |_| 10.0_f64.powf(noise.uniform() * 12.0 - 9.0));
        Self {
            function,
            input,
            out: Buffer::zeros(pad(n)),
            n,
        }
    }
}

impl Kernel for Compress {
    #[inline(always)]
    unsafe fn step<V: Lanes>(&mut self) {
        let floor = V::splat(FLOOR);
        match self.function {
            Function::Sqrt => {
                for i in (0..self.n).step_by(V::N) {
                    V::load(&self.input, i).sqrt().store(&mut self.out, i);
                }
            }
            Function::Ln => {
                for i in (0..self.n).step_by(V::N) {
                    ln(V::load(&self.input, i).add(floor)).store(&mut self.out, i);
                }
            }
            Function::CubeRoot => {
                for i in (0..self.n).step_by(V::N) {
                    let log = ln(V::load(&self.input, i).add(floor));
                    exp(log.mul(V::splat(1.0 / 3.0))).store(&mut self.out, i);
                }
            }
        }
    }
    fn output(&self) -> &[f32] {
        &self.out[..self.n]
    }
}

/// A full matrix times one frame: gammatone weights and the DCT.
#[derive(Clone)]
struct Dense {
    weights: Buffer,
    input: Buffer,
    out: Buffer,
}

impl Dense {
    fn new(rows: &[Vec<f64>], noise: &mut Noise) -> Self {
        let input = table(rows[0].len(), |_| noise.uniform());
        Self {
            weights: padded(rows),
            input,
            out: Buffer::zeros(rows.len()),
        }
    }
}

impl Kernel for Dense {
    #[inline(always)]
    unsafe fn step<V: Lanes>(&mut self) {
        matvec::<V>(&self.weights, &self.input, &mut self.out);
    }
    fn output(&self) -> &[f32] {
        &self.out
    }
}

/// Band weights that are zero outside one range of bins: mel triangles and the cut gammatone weights.
#[derive(Clone)]
struct Sparse {
    /// First bin, number of bins (a multiple of 16) and where the weights start.
    bands: Vec<(usize, usize, usize)>,
    weights: Buffer,
    input: Buffer,
    out: Buffer,
}

impl Sparse {
    fn new(rows: &[Vec<f64>], noise: &mut Noise) -> Self {
        let (mut bands, mut weights) = (Vec::new(), Vec::new()); // rows of different lengths
        for row in rows {
            let first = row.iter().position(|w| *w > 0.0).expect("an empty band");
            let last = row.iter().rposition(|w| *w > 0.0).expect("an empty band");
            let len = pad(last + 1 - first);
            let first = first.min(pad(BINS) - len);
            bands.push((first, len, weights.len()));
            weights.extend((first..first + len).map(|k| row.get(k).copied().unwrap_or(0.0)));
        }
        let input = table(BINS, |_| noise.uniform());
        let out = Buffer::zeros(rows.len());
        Self {
            bands,
            weights: table(weights.len(), |i| weights[i]),
            input,
            out,
        }
    }
}

impl Kernel for Sparse {
    #[inline(always)]
    unsafe fn step<V: Lanes>(&mut self) {
        for (out, &(first, len, start)) in self.out.iter_mut().zip(&self.bands) {
            *out = dots::<V, 1>(&self.weights[start..], 0, &self.input, first, len)[0];
        }
    }
    fn output(&self) -> &[f32] {
        &self.out
    }
}

/// The gammatone bank in the time domain: per band three complex taps, four equal complex one-pole filters in a row
/// (one filter of order 4 would not survive f32), the squared magnitude, and the squared Hann window over it.
#[derive(Clone)]
struct Gammatone {
    audio: Audio,
    history: Buffer, // the three samples before the step, then the step
    window: Buffer,  // squared
    pole: [Buffer; 2],
    taps: [[Buffer; 2]; 3],
    filters: [[Buffer; 2]; 4],
    next: Buffer, // the first half of the next frame
    out: Buffer,
}

impl Gammatone {
    fn new(audio: Audio) -> Self {
        let centres = erb_centres();
        let poles: Vec<_> = centres.iter().map(|hz| gammatone_pole(*hz)).collect();
        let split =
            |f: &dyn Fn(usize) -> [f64; 2]| [0, 1].map(|part| table(BANDS, |band| f(band)[part]));
        // a gain of 1 at the centre frequency
        let gain: Vec<_> = centres
            .iter()
            .map(|hz| gammatone_power(*hz, *hz).sqrt().recip())
            .collect();
        let taps = [1.0, 4.0, 1.0];
        Self {
            audio,
            history: Buffer::zeros(3 + STEP),
            window: table(WINDOW, |n| hann(n).powi(2)),
            pole: split(&|band| poles[band]),
            taps: std::array::from_fn(|tap| {
                split(&|band| {
                    let mut power = poles[band];
                    for _ in 0..tap {
                        power = complex_mul(power, poles[band]);
                    }
                    power.map(|part| part * taps[tap] * gain[band])
                })
            }),
            filters: std::array::from_fn(|_| std::array::from_fn(|_| Buffer::zeros(pad(BANDS)))),
            next: Buffer::zeros(pad(BANDS)),
            out: Buffer::zeros(pad(BANDS)),
        }
    }
}

impl Kernel for Gammatone {
    #[inline(always)]
    unsafe fn step<V: Lanes>(&mut self) {
        self.audio.append(&mut self.history, 3 + STEP);
        for band in (0..BANDS).step_by(V::N) {
            let pole = (V::load(&self.pole[0], band), V::load(&self.pole[1], band));
            let zero = (V::splat(0.0), V::splat(0.0));
            let (mut taps, mut state) = ([zero; 3], [zero; 4]);
            for i in 0..3 {
                taps[i] = (
                    V::load(&self.taps[i][0], band),
                    V::load(&self.taps[i][1], band),
                );
            }
            for i in 0..4 {
                state[i] = (
                    V::load(&self.filters[i][0], band),
                    V::load(&self.filters[i][1], band),
                );
            }
            let (mut energy, mut next) = (V::load(&self.next, band), V::splat(0.0));
            for n in 0..STEP {
                let x = V::splat(self.history[n + 2]);
                let mut y = (taps[0].0.mul(x), taps[0].1.mul(x));
                for i in 1..3 {
                    let x = V::splat(self.history[n + 2 - i]);
                    y = (taps[i].0.mul_add(x, y.0), taps[i].1.mul_add(x, y.1));
                }
                for s in &mut state {
                    let re = pole.1.neg_mul_add(s.1, pole.0.mul_add(s.0, y.0));
                    let im = pole.1.mul_add(s.0, pole.0.mul_add(s.1, y.1));
                    y = (re, im);
                    *s = y;
                }
                let power = y.0.mul_add(y.0, y.1.mul(y.1));
                energy = power.mul_add(V::splat(self.window[STEP + n]), energy);
                next = power.mul_add(V::splat(self.window[n]), next);
            }
            for i in 0..4 {
                state[i].0.store(&mut self.filters[i][0], band);
                state[i].1.store(&mut self.filters[i][1], band);
            }
            energy.store(&mut self.out, band);
            next.store(&mut self.next, band);
        }
    }
    fn output(&self) -> &[f32] {
        &self.out[..BANDS]
    }
}

/// The learned front end of notebook 04: 64 filters of 512 samples at stride 256, and the square.
#[derive(Clone)]
struct Conv1d {
    audio: Audio,
    history: Buffer,
    weights: Buffer,
    out: Buffer,
}

impl Kernel for Conv1d {
    #[inline(always)]
    unsafe fn step<V: Lanes>(&mut self) {
        self.audio.append(&mut self.history, WINDOW);
        matvec::<V>(&self.weights, &self.history, &mut self.out);
        for y in self.out.iter_mut() {
            *y *= *y;
        }
    }
    fn output(&self) -> &[f32] {
        &self.out
    }
}

/// LEAF, notebook 07: 40 complex Gabor filters of 401 samples at every sample, and the squared modulus.
#[derive(Clone)]
struct Gabor {
    audio: Audio,
    history: Buffer,
    weights: Buffer, // per band the real and the imaginary filter
    power: Buffer,   // bands x STEP
}

impl Gabor {
    fn new(audio: Audio) -> Self {
        let corners = mel_corners();
        let mut rows = Vec::new();
        for band in 0..BANDS {
            let half_width = (corners[band + 2] - corners[band]) / 2.0;
            let sigma = 2.0_f64.ln().sqrt() * RATE / (PI * half_width);
            for quadrature in [0.0, PI / 2.0] {
                rows.push(
                    (0..TAPS)
                        .map(|tap| {
                            let t = tap as f64 - (TAPS / 2) as f64;
                            let envelope = gaussian(t, sigma);
                            // smaller tails cannot change an f32 sum and would only be slow denormals
                            let kept = envelope > 1e-12 * gaussian(0.0, sigma);
                            let phase = 2.0 * PI * corners[band + 1] / RATE * t - quadrature;
                            if kept { envelope * phase.cos() } else { 0.0 }
                        })
                        .collect::<Vec<_>>(),
                );
            }
        }
        Self {
            audio,
            history: Buffer::zeros(TAPS - 1 + STEP + 16),
            weights: padded(&rows),
            power: Buffer::zeros(BANDS * STEP),
        }
    }
}

impl Kernel for Gabor {
    #[inline(always)]
    unsafe fn step<V: Lanes>(&mut self) {
        self.audio.append(&mut self.history, TAPS - 1 + STEP);
        for band in (0..BANDS).step_by(2) {
            for n in 0..STEP {
                let [re, im, re2, im2] =
                    dots::<V, 4>(&self.weights, 2 * band, &self.history, n, pad(TAPS));
                self.power[band * STEP + n] = f32::mul_add(re, re, im * im);
                self.power[(band + 1) * STEP + n] = f32::mul_add(re2, re2, im2 * im2);
            }
        }
    }
    fn output(&self) -> &[f32] {
        &self.power
    }
}

/// LEAF's pooling: per band a Gaussian of 401 samples over the power, once per step.
#[derive(Clone)]
struct Pool {
    input: Buffer,   // bands x STEP
    history: Buffer, // bands x pad(TAPS)
    weights: Buffer,
    out: Buffer,
}

impl Kernel for Pool {
    #[inline(always)]
    unsafe fn step<V: Lanes>(&mut self) {
        for band in 0..BANDS {
            let history = &mut self.history[band * pad(TAPS)..][..pad(TAPS)];
            history.copy_within(STEP..TAPS, 0);
            history[TAPS - STEP..TAPS].copy_from_slice(&self.input[band * STEP..][..STEP]);
            self.out[band] = dots::<V, 1>(&self.weights, band, history, 0, pad(TAPS))[0];
        }
    }
    fn output(&self) -> &[f32] {
        &self.out
    }
}

/// Per-channel energy normalisation with the parameters LEAF starts from (notebook 07).
#[derive(Clone)]
struct Pcen {
    input: Buffer,
    smooth: Buffer,
    out: Buffer,
}

impl Kernel for Pcen {
    #[inline(always)]
    unsafe fn step<V: Lanes>(&mut self) {
        let [keep, alpha, delta, root] = [0.937, -0.96, 2.0, 0.5].map(|x| V::splat(x));
        let floor = V::splat(FLOOR);
        for band in (0..BANDS).step_by(V::N) {
            let energy = V::load(&self.input, band);
            let smooth = V::load(&self.smooth, band);
            let smooth = smooth.sub(energy).mul_add(keep, energy);
            smooth.store(&mut self.smooth, band);
            let gain = exp(ln(smooth.add(floor)).mul(alpha));
            let value = exp(ln(energy.mul_add(gain, delta)).mul(root));
            value
                .sub(V::splat(std::f32::consts::SQRT_2))
                .store(&mut self.out, band);
        }
    }
    fn output(&self) -> &[f32] {
        &self.out[..BANDS]
    }
}

/// The model's first layer, `conv1` of `inferencing/openvad` with its normalisation folded into a bias.
#[derive(Clone)]
struct Layer {
    inputs: usize,
    frame: Buffer,
    context: Buffer, // KERNEL frames, padded
    weights: Buffer,
    bias: Buffer,
    out: Buffer,
}

impl Layer {
    fn new(inputs: usize, noise: &mut Noise) -> Self {
        Self {
            inputs,
            frame: noise.vector(inputs),
            context: Buffer::zeros(pad(KERNEL * inputs)),
            weights: noise.matrix(OUTPUTS, KERNEL * inputs),
            bias: noise.vector(OUTPUTS),
            out: Buffer::zeros(OUTPUTS),
        }
    }
}

impl Kernel for Layer {
    #[inline(always)]
    unsafe fn step<V: Lanes>(&mut self) {
        let end = KERNEL * self.inputs;
        self.context.copy_within(self.inputs..end, 0);
        self.context[end - self.inputs..end].copy_from_slice(&self.frame[..self.inputs]);
        matvec::<V>(&self.weights, &self.context, &mut self.out);
        for (y, bias) in self.out.iter_mut().zip(self.bias.iter()) {
            let value = *y + bias;
            *y = if value > 0.0 { value } else { 0.0 };
        }
    }
    fn output(&self) -> &[f32] {
        &self.out
    }
}

/// xorshift64: the same numbers on every machine.
struct Noise(u64);

impl Noise {
    /// In [0, 1).
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }
    /// Values in [-0.1, 0.1).
    fn vector(&mut self, n: usize) -> Buffer {
        table(n, |_| 0.2 * self.uniform() - 0.1)
    }
    /// `padded` rows of the same.
    fn matrix(&mut self, rows: usize, columns: usize) -> Buffer {
        let rows: Vec<Vec<f64>> = (0..rows)
            .map(|_| (0..columns).map(|_| 0.2 * self.uniform() - 0.1).collect())
            .collect();
        padded(&rows)
    }
}

/// `n` values, filled with zeros to a multiple of 16.
fn table(n: usize, f: impl FnMut(usize) -> f64) -> Buffer {
    let mut buffer = Buffer::zeros(pad(n));
    for (x, value) in buffer.iter_mut().zip((0..n).map(f)) {
        *x = value as f32;
    }
    buffer
}

/// Rows one after the other, each filled with zeros to a multiple of 16.
fn padded(rows: &[Vec<f64>]) -> Buffer {
    let width = pad(rows[0].len());
    table(rows.len() * width, |i| {
        rows[i / width].get(i % width).copied().unwrap_or(0.0)
    })
}

fn hann(n: usize) -> f64 {
    0.5 - 0.5 * (2.0 * PI * n as f64 / WINDOW as f64).cos()
}

fn gaussian(t: f64, sigma: f64) -> f64 {
    (-t * t / (2.0 * sigma * sigma)).exp() / ((2.0 * PI).sqrt() * sigma)
}

fn complex_mul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// `BANDS` centres and the two edges, evenly spaced on the mel scale from 0 to 8 kHz (notebook 03).
fn mel_corners() -> Vec<f64> {
    let top = 2595.0 * (1.0 + RATE / 2.0 / 700.0).log10();
    (0..BANDS + 2)
        .map(|i| 700.0 * (10.0_f64.powf(top * i as f64 / (BANDS + 1) as f64 / 2595.0) - 1.0))
        .collect()
}

fn mel_weights() -> Vec<Vec<f64>> {
    let corners = mel_corners();
    (0..BANDS)
        .map(|band| {
            let (low, centre, high) = (corners[band], corners[band + 1], corners[band + 2]);
            (0..BINS)
                .map(|k| {
                    let hz = k as f64 * RATE / WINDOW as f64;
                    ((hz - low) / (centre - low))
                        .min((high - hz) / (high - centre))
                        .max(0.0)
                })
                .collect()
        })
        .collect()
}

/// `BANDS` centres on the equivalent rectangular bandwidth scale from 50 to 8000 Hz (notebook 06).
fn erb_centres() -> Vec<f64> {
    let scale = |hz: f64| 21.4 * (1.0 + 0.00437 * hz).log10();
    let (low, high) = (scale(50.0), scale(RATE / 2.0));
    (1..=BANDS)
        .map(|i| low + (high - low) * i as f64 / (BANDS + 1) as f64)
        .map(|e| (10.0_f64.powf(e / 21.4) - 1.0) / 0.00437)
        .collect()
}

fn gammatone_pole(centre: f64) -> [f64; 2] {
    let decay = (-2.0 * PI * 1.019 * 24.7 * (1.0 + 0.00437 * centre) / RATE).exp();
    let angle = 2.0 * PI * centre / RATE;
    [decay * angle.cos(), decay * angle.sin()]
}

/// The squared magnitude response at `hz` of (p/z + 4 p^2/z^2 + p^3/z^3) / (1 - p/z)^4.
fn gammatone_power(centre: f64, hz: f64) -> f64 {
    let angle = 2.0 * PI * hz / RATE;
    let u = complex_mul(gammatone_pole(centre), [angle.cos(), -angle.sin()]);
    let square = complex_mul(u, u);
    let cube = complex_mul(square, u);
    let numerator: f64 = (0..2)
        .map(|i| (u[i] + 4.0 * square[i] + cube[i]).powi(2))
        .sum();
    numerator / ((1.0 - u[0]).powi(2) + u[1].powi(2)).powi(4)
}

/// Each row adds up to 1. `cut` drops what is more than 40 dB below the peak.
fn gammatone_weights(cut: bool) -> Vec<Vec<f64>> {
    let mut rows = Vec::new();
    for centre in erb_centres() {
        let row: Vec<f64> = (0..BINS)
            .map(|k| gammatone_power(centre, k as f64 * RATE / WINDOW as f64))
            .collect();
        let peak = row.iter().copied().fold(0.0, f64::max);
        let kept = |w: f64| if cut && w <= 1e-4 * peak { 0.0 } else { w };
        let sum: f64 = row.iter().map(|w| kept(*w)).sum();
        rows.push(row.iter().map(|w| kept(*w) / sum).collect());
    }
    rows
}

fn dct_weights() -> Vec<Vec<f64>> {
    (0..COEFFICIENTS)
        .map(|k| {
            let scale = if k == 0 { 1.0 } else { 2.0 } / BANDS as f64;
            (0..BANDS)
                .map(|n| {
                    scale.sqrt() * (PI * k as f64 * (2 * n + 1) as f64 / (2 * BANDS) as f64).cos()
                })
                .collect()
        })
        .collect()
}

fn nonzero(rows: &[Vec<f64>]) -> usize {
    rows.iter().flatten().filter(|w| **w != 0.0).count()
}

#[derive(Clone, Copy, PartialEq)]
enum Tier {
    /// As shipped: compiled for the generic baseline of the target.
    Scalar,
    /// One lane at a time with FMA instructions: what the width of the registers gains is measured against this.
    #[cfg(target_arch = "x86_64")]
    OneLane,
    /// The code of `Scalar` with FMA instructions allowed, which the compiler then vectorises.
    #[cfg(target_arch = "x86_64")]
    ScalarFma,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Tier {
    #[cfg(target_arch = "x86_64")]
    fn supported() -> Vec<(Self, &'static str)> {
        let mut tiers = vec![(Self::Scalar, "scalar")];
        if is_x86_feature_detected!("fma") {
            tiers.push((Self::OneLane, "one_lane"));
            tiers.push((Self::ScalarFma, "scalar_fma"));
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            tiers.push((Self::Avx2, "avx2"));
        }
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
        {
            tiers.push((Self::Avx512, "avx512"));
        }
        tiers
    }
    #[cfg(target_arch = "aarch64")]
    fn supported() -> Vec<(Self, &'static str)> {
        vec![(Self::Scalar, "scalar"), (Self::Neon, "neon")]
    }

    /// Only for a tier of `supported`.
    fn run<K: Kernel>(self, kernel: &mut K, steps: usize) {
        // SAFETY: `supported` found the features of the tier on this CPU.
        unsafe {
            match self {
                Self::Scalar => run::<One<false>, K>(kernel, steps),
                #[cfg(target_arch = "x86_64")]
                Self::OneLane => run_fma::<true, K>(kernel, steps),
                #[cfg(target_arch = "x86_64")]
                Self::ScalarFma => run_fma::<false, K>(kernel, steps),
                #[cfg(target_arch = "x86_64")]
                Self::Avx2 => run_avx2(kernel, steps),
                #[cfg(target_arch = "x86_64")]
                Self::Avx512 => run_avx512(kernel, steps),
                #[cfg(target_arch = "aarch64")]
                Self::Neon => run::<arm::Neon, K>(kernel, steps),
            }
        }
    }
}

#[inline(always)]
unsafe fn run<V: Lanes, K: Kernel>(kernel: &mut K, steps: usize) {
    for _ in 0..steps {
        black_box(&mut *kernel).step::<V>();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn run_fma<const ASM: bool, K: Kernel>(kernel: &mut K, steps: usize) {
    run::<One<ASM>, K>(kernel, steps);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_avx2<K: Kernel>(kernel: &mut K, steps: usize) {
    run::<x86::Avx2, K>(kernel, steps);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn run_avx512<K: Kernel>(kernel: &mut K, steps: usize) {
    run::<x86::Avx512, K>(kernel, steps);
}

/// What one step costs on paper. `macs` counts as notebooks 03 to 07 do; `other` is the rest of the arithmetic:
/// polynomials, square roots, squares.
struct Cost {
    macs: usize,
    other: usize,
    table_bytes: usize,
    state_bytes: usize,
}

const ROUNDS: usize = 10;
const SLICE: Duration = Duration::from_millis(40); // per tier and round

/// Checks a part bit for bit on every tier, times it, and returns its JSON object.
fn measure<K: Kernel>(name: &str, kernel: &K, cost: &Cost) -> String {
    let tiers = Tier::supported();
    let bits = |tier: Tier| {
        let mut kernel = kernel.clone();
        let mut bits: Vec<u32> = Vec::new();
        for _ in 0..4 {
            tier.run(&mut kernel, 1);
            bits.extend(kernel.output().iter().map(|x| x.to_bits()));
        }
        bits
    };
    let expected = bits(Tier::Scalar);
    for (tier, tier_name) in &tiers {
        assert!(
            bits(*tier) == expected,
            "{name}: {tier_name} differs from scalar"
        );
    }

    let mut kernels = vec![kernel.clone(); tiers.len()];
    let mut times = vec![Vec::new(); tiers.len()];
    let timed = |tier: Tier, kernel: &mut K, steps: usize| {
        let start = Instant::now();
        tier.run(kernel, steps);
        start.elapsed()
    };
    // Reading the clock takes some 20 ns, so a batch lasts 2 us at least, by the quickest of five runs.
    let mut batches = Vec::new();
    for ((tier, _), kernel) in tiers.iter().zip(&mut kernels) {
        let mut batch = 1;
        while (0..5).map(|_| timed(*tier, kernel, batch)).min() < Some(Duration::from_micros(2)) {
            batch *= 2;
        }
        batches.push(batch);
    }
    // The tiers take turns, so that a change of clock or load meets all of them.
    for _ in 0..ROUNDS {
        for (i, (tier, _)) in tiers.iter().enumerate() {
            let start = Instant::now();
            while start.elapsed() < SLICE {
                let batch = timed(*tier, &mut kernels[i], batches[i]);
                times[i].push(batch.as_nanos() as f64 / batches[i] as f64);
            }
        }
    }
    let mut results = Vec::new();
    for ((times, batch), (_, tier_name)) in times.iter_mut().zip(&batches).zip(&tiers) {
        times.sort_by(f64::total_cmp);
        let quantile = |q: usize| times[(times.len() - 1) * q / 100];
        results.push(format!(
            r#""{tier_name}": {{"median_ns": {:.1}, "p95_ns": {:.1}, "steps_per_batch": {batch}, "batches": {}}}"#,
            quantile(50),
            quantile(95),
            times.len()
        ));
    }
    eprintln!(
        "{name}: all tiers agree bit for bit\n  {}",
        results.join("\n  ")
    );
    let Cost {
        macs,
        other,
        table_bytes,
        state_bytes,
    } = cost;
    format!(
        r#""{name}": {{"macs": {macs}, "other_ops": {other}, "table_bytes": {table_bytes}, "state_bytes": {state_bytes},
      "bitwise_equal": true, "tiers": {{
        {}}}}}"#,
        results.join(",\n        ")
    )
}

fn bytes(tables: &[&[f32]]) -> usize {
    tables.iter().map(|t| size_of_val(*t)).sum()
}

fn after<K: Kernel>(mut kernel: K, steps: usize) -> K {
    Tier::Scalar.run(&mut kernel, steps);
    kernel
}

/// The largest relative and absolute error of `got` against f64.
fn errors(got: &[f32], want: impl Fn(usize) -> f64) -> (f64, f64) {
    got.iter()
        .enumerate()
        .fold((0.0, 0.0), |(relative, absolute), (i, got)| {
            let error = (f64::from(*got) - want(i)).abs();
            (relative.max(error / want(i).abs()), absolute.max(error))
        })
}

/// Compares the scalar kernels with closed forms and direct sums in f64. The other tiers equal them bit for bit.
fn check(noise: &mut Noise) -> String {
    // the FFT against the sum that defines it, after a whole window has gone in
    let signal = noise.vector(WINDOW);
    let fft = after(Fft::new(Audio::new(signal.clone())), 2);
    let direct = |k: usize| {
        (0..2)
            .map(|part| {
                (0..WINDOW)
                    .map(|n| {
                        let angle = 2.0 * PI * (n * k % WINDOW) as f64 / WINDOW as f64;
                        hann(n)
                            * f64::from(signal[n])
                            * if part == 0 { angle.cos() } else { angle.sin() }
                    })
                    .sum::<f64>()
                    .powi(2)
            })
            .sum::<f64>()
    };
    let peak = (0..BINS).map(direct).fold(0.0, f64::max);
    let fft_error = errors(fft.output(), direct).1 / peak;

    let x = |kernel: &Compress, i: usize| f64::from(kernel.input[i] + FLOOR);
    let log = after(Compress::new(Function::Ln, 100_000, noise), 1);
    let ln_error = errors(log.output(), |i| x(&log, i).ln()).1;
    let root = after(Compress::new(Function::CubeRoot, 100_000, noise), 1);
    let cube_root_error = errors(root.output(), |i| x(&root, i).cbrt()).0;

    // band weights against the full matrix
    let rows = gammatone_weights(true);
    let bands = after(Sparse::new(&rows, noise), 1);
    let product = |band: usize| {
        rows[band]
            .iter()
            .zip(bands.input.iter())
            .map(|(w, x)| w * f64::from(*x))
            .sum()
    };
    let sparse_error = errors(bands.output(), product).0;

    // A tone of amplitude 1 at a band's centre leaves a complex filter of gain 1 with the power 1/4.
    let tone = |hz: f64| {
        Audio::new(table(62 * STEP, |n| {
            (2.0 * PI * hz * n as f64 / RATE).sin()
        }))
    };
    let window: f64 = (0..WINDOW).map(|n| hann(n).powi(2)).sum();
    let gammatone = after(Gammatone::new(tone(erb_centres()[20])), 60).out[20];
    let gammatone_error = (f64::from(gammatone) / window / 0.25 - 1.0).abs();
    let gabor = after(Gabor::new(tone(mel_corners()[21])), 60).power[20 * STEP];
    let gabor_error = (f64::from(gabor) / 0.25 - 1.0).abs();

    assert!(fft_error < 1e-6, "FFT: {fft_error:e} of the peak");
    assert!(ln_error < 2e-6, "ln: {ln_error:e}");
    assert!(cube_root_error < 2e-6, "cube root: {cube_root_error:e}");
    assert!(sparse_error < 1e-6, "band weights: {sparse_error:e}");
    assert!(gammatone_error < 0.02, "gammatone: {gammatone_error:e}");
    assert!(gabor_error < 0.02, "Gabor: {gabor_error:e}");
    format!(
        r#"{{"fft_error_of_peak": {fft_error:.1e}, "ln_absolute_error": {ln_error:.1e}, "cube_root_relative_error": {cube_root_error:.1e}}}"#
    )
}

fn parts(noise: &mut Noise) -> Vec<String> {
    let audio = Audio::new(noise.vector(64 * STEP));
    let float = size_of::<f32>();
    let history = (WINDOW - STEP) * float;
    let mut parts = Vec::new();

    let fft = Fft::new(audio.clone());
    let [cos256, sin256] = &fft.roots256;
    let [cos512, sin512] = &fft.roots512;
    let cost = Cost {
        // window, 1024 radix-2 butterflies and 256 rotations of 4, and the power, as in notebook 06
        macs: WINDOW + 4 * 1024 + 4 * 256 + 2 * BINS,
        other: 0,
        table_bytes: bytes(&[&fft.window, cos256, sin256, cos512, sin512])
            + size_of_val(&fft.roots16),
        state_bytes: history,
    };
    parts.push(measure("fft_power", &fft, &cost));

    for (name, function, n, ops) in [
        ("sqrt_257", Function::Sqrt, BINS, 1),
        ("ln_40", Function::Ln, BANDS, LN_OPS),
        ("ln_64", Function::Ln, FILTERS, LN_OPS),
        ("ln_257", Function::Ln, BINS, LN_OPS),
        (
            "cube_root_40",
            Function::CubeRoot,
            BANDS,
            LN_OPS + 1 + EXP_OPS,
        ),
        (
            "cube_root_257",
            Function::CubeRoot,
            BINS,
            LN_OPS + 1 + EXP_OPS,
        ),
    ] {
        let cost = Cost {
            macs: 0,
            other: n * ops,
            table_bytes: 0,
            state_bytes: 0,
        };
        parts.push(measure(name, &Compress::new(function, n, noise), &cost));
    }

    for (name, rows) in [
        ("mel_40", mel_weights()),
        ("gammatone_cut", gammatone_weights(true)),
    ] {
        let kernel = Sparse::new(&rows, noise);
        let table_bytes = bytes(&[&kernel.weights]) + size_of_val(&*kernel.bands);
        let cost = Cost {
            macs: nonzero(&rows),
            other: 0,
            table_bytes,
            state_bytes: 0,
        };
        parts.push(measure(name, &kernel, &cost));
    }
    for (name, rows) in [
        ("gammatone_dense", gammatone_weights(false)),
        ("dct_13", dct_weights()),
    ] {
        let kernel = Dense::new(&rows, noise);
        let table_bytes = bytes(&[&kernel.weights]);
        let cost = Cost {
            macs: rows.len() * rows[0].len(),
            other: 0,
            table_bytes,
            state_bytes: 0,
        };
        parts.push(measure(name, &kernel, &cost));
    }

    let kernel = Gammatone::new(audio.clone());
    let cost = Cost {
        macs: 26 * BANDS * STEP, // 6 for the taps, 16 for the poles, 2 for the power, 2 for the window (notebook 06)
        other: 0,
        table_bytes: bytes(&[&kernel.window]) + 8 * BANDS * float,
        state_bytes: 9 * BANDS * float + 3 * float,
    };
    parts.push(measure("gammatone_time", &kernel, &cost));

    let kernel = Conv1d {
        audio: audio.clone(),
        history: Buffer::zeros(WINDOW),
        weights: noise.matrix(FILTERS, WINDOW),
        out: Buffer::zeros(FILTERS),
    };
    let table_bytes = bytes(&[&kernel.weights]);
    let cost = Cost {
        macs: FILTERS * WINDOW,
        other: FILTERS,
        table_bytes,
        state_bytes: history,
    };
    parts.push(measure("conv1d_64", &kernel, &cost));

    let kernel = Gabor::new(audio);
    let cost = Cost {
        macs: 2 * BANDS * TAPS * STEP + 2 * BANDS * STEP,
        other: 0,
        table_bytes: bytes(&[&kernel.weights]),
        state_bytes: (TAPS - 1) * float,
    };
    parts.push(measure("leaf_filters", &kernel, &cost));
    let widths = vec![
        (0..TAPS)
            .map(|t| gaussian(t as f64 - 200.0, 80.0))
            .collect();
        BANDS
    ];
    let kernel = Pool {
        input: table(BANDS * STEP, |_| noise.uniform()),
        history: Buffer::zeros(BANDS * pad(TAPS)),
        weights: padded(&widths),
        out: Buffer::zeros(BANDS),
    };
    let table_bytes = bytes(&[&kernel.weights]);
    let state_bytes = BANDS * (TAPS - STEP) * float;
    let cost = Cost {
        macs: BANDS * TAPS,
        other: 0,
        table_bytes,
        state_bytes,
    };
    parts.push(measure("leaf_pooling", &kernel, &cost));
    let input = table(BANDS, |_| noise.uniform());
    let kernel = Pcen {
        input,
        smooth: table(BANDS, |_| 0.1),
        out: Buffer::zeros(pad(BANDS)),
    };
    let cost = Cost {
        macs: 4 * BANDS, // smoother, gain and offset (notebook 07)
        other: BANDS * 2 * (LN_OPS + 1 + EXP_OPS),
        table_bytes: 4 * BANDS * float, // learned per band, although this kernel uses one value for all
        state_bytes: BANDS * float,
    };
    parts.push(measure("pcen_40", &kernel, &cost));

    for inputs in [BINS, FILTERS, BANDS, COEFFICIENTS] {
        let kernel = Layer::new(inputs, noise);
        let cost = Cost {
            macs: OUTPUTS * KERNEL * inputs,
            other: 2 * OUTPUTS,
            table_bytes: bytes(&[&kernel.weights, &kernel.bias]),
            state_bytes: (KERNEL - 1) * inputs * float,
        };
        parts.push(measure(&format!("layer_{inputs}"), &kernel, &cost));
    }
    parts
}

/// The trimmed text of a file, or "unknown".
fn read(path: &str) -> String {
    std::fs::read_to_string(path)
        .map_or_else(|_| "unknown".to_owned(), |text| text.trim().to_owned())
}

/// The value of the first line of `text` that starts with `key`, after its colon.
fn field(text: &str, key: &str) -> String {
    text.lines()
        .find(|line| line.starts_with(key))
        .and_then(|line| line.split_once(':'))
        .map_or_else(
            || "unknown".to_owned(),
            |(_, value)| value.trim().to_owned(),
        )
}

fn output_of(program: &str, arguments: &[&str]) -> String {
    Command::new(program)
        .args(arguments)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map_or_else(|| "unknown".to_owned(), |text| text.trim().to_owned())
}

fn main() {
    if cfg!(any(target_feature = "avx", target_feature = "fma")) {
        eprintln!(
            "built with a target-cpu or target-feature: `scalar` is not the shipped baseline"
        );
        std::process::exit(1);
    }
    let load = read("/proc/loadavg");
    let load = load.split(' ').take(3).collect::<Vec<_>>().join(" ");
    let cpus = field(&read("/proc/self/status"), "Cpus_allowed_list");
    if cpus.contains(['-', ',']) {
        eprintln!("not pinned (allowed CPUs: {cpus}): start it with `taskset -c <cpu>`");
        std::process::exit(1);
    }
    let changed = output_of(
        "git",
        &["status", "--porcelain", "inferencing/openvad-core"],
    );
    let cpu = field(&read("/proc/cpuinfo"), "model name");
    let policy = format!("/sys/devices/system/cpu/cpu{cpus}/cpufreq/scaling_governor");
    let metadata = [
        ("machine", read("/proc/sys/kernel/hostname")),
        ("cpu", cpu),
        ("pinned_to_cpu", cpus),
        ("governor", read(&policy)),
        ("boost", read("/sys/devices/system/cpu/cpufreq/boost")),
        ("load_average_at_start", load),
        ("kernel", read("/proc/sys/kernel/osrelease")),
        ("compiler", output_of("rustc", &["--version"])),
        (
            "target",
            format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        ),
        ("rustflags", std::env::var("RUSTFLAGS").unwrap_or_default()),
        ("commit", output_of("git", &["rev-parse", "HEAD"])),
        (
            "engine_crate_changed_since_commit",
            (!changed.is_empty()).to_string(),
        ),
        ("date", output_of("date", &["-u", "+%Y-%m-%dT%H:%MZ"])),
    ];
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    let checks = check(&mut noise);
    let parts = parts(&mut noise);
    println!("{{");
    for (key, value) in metadata {
        println!("  {key:?}: {value:?},");
    }
    println!("  \"threads\": 1,\n  \"step_samples\": {STEP},\n  \"checks\": {checks},");
    println!("  \"parts\": {{\n    {}\n  }}\n}}", parts.join(",\n    "));
}
