//! The device path of the middle-out join (CubeCL: CUDA, and Vulkan through
//! SPIR-V or WGSL), base 64, shape (4, 10), `u64` masks: its first stage,
//! the tops of a slice.
//!
//! # The tops stage, and what it proves
//!
//! A slice is one value `pip` of digits 4–8 of n (30 bits). Its tops are
//! queued on one stream without a synchronisation; the host then reads the
//! slice's account words (`A_*`, below) and compares each with what it
//! queued.
//!
//! | stage | kernels | hands on | account (compared with) |
//! |---|---|---|---|
//! | tops | `tops5` (once per 64 slices), `tops1`, `tscan`, `tops2`, `tdigz2`, `toprec2` | tops by segment (`tmask`, `thd`, `tmhi`, `tseg`), probe digits (`tdig`), production's top records | `A_T1_EXAM` (= the 64-slice level's count), `A_T1_CERT`, `A_T2_PLACED`, `A_TDIG`, `A_TREC` (each = the tops certified), `A_TSCAN` (= 1) |
//!
//! Every account word starts at 0 and none may stay 0 for a stage that ran,
//! so a launch that did not run or a failed allocation is an error, not a
//! slice without tops. What no account can see (a wrong certificate: work
//! that ran and computed wrongly) is what the comparison with the host's
//! tops ([`slice_tops`]) exists for.
//!
//! # Data layouts
//!
//! - **Top**: `thd = h | d << 16` (lead `h` in `[2^15, 2^16)`, unit `d`),
//!   `tmask` its certified digits, `tmhi` the certificate's digits at
//!   positions ≥ 12; sorted into segments `tseg[(d·63 + ct)·2] .. [+1]` by
//!   (unit, `h mod 63`). `tdig` holds each top's digits as 20 6-bit fields,
//!   5 per word in 4 words, padded with its first digit (OR is idempotent);
//!   at most `MAXPOP` = 17 are read.
//! - **Production's top record** (`TOP_REC_WORDS` = 8 words per top):
//!   `P = n div 64^5` in words 0–1 and `w6 = P mod 64^5` in word 6, as
//!   production's `cubecl_join::check_kernel` reads them.
//! - **Account** (`acc`, `ACC_WORDS` words, one buffer per slice): the `A_*`
//!   words of the table above.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::unreadable_literal,
    clippy::collapsible_if,
    clippy::collapsible_else_if,
    clippy::manual_is_multiple_of,
    clippy::trivially_copy_pass_by_ref,
    clippy::doc_markdown,
    clippy::if_not_else,
    clippy::items_after_statements,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::needless_pass_by_value,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::erasing_op,
    clippy::identity_op,
    clippy::assign_op_pattern,
    clippy::manual_div_ceil,
    clippy::semicolon_if_nothing_returned,
    clippy::explicit_iter_loop,
    clippy::needless_late_init,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::bool_to_int_with_if,
    clippy::uninlined_format_args,
    // kernel code (`#[cube]`) spells these out, so that the generated
    // device code stays the code whose exactness was measured
    clippy::manual_midpoint,
    clippy::manual_range_contains,
    clippy::manual_rotate,
)]

use super::cpu::key_digits;
use crate::cubecl_join::TOP_REC_WORDS;
use anyhow::{Result, anyhow, ensure};
use cubecl::prelude::*;
use cubecl::server::Handle;
use std::sync::Mutex;

const M: u32 = 63;
const NROOT: usize = 8;
const ROOTS: [u32; NROOT] = [0, 6, 21, 27, 35, 42, 48, 62];
const MASK60: u64 = (1u64 << 60) - 1;
/// Threads per cube.
const NT: u32 = 256;
pub const PMAX: u32 = 576;
/// Digits of a top mask the kernel reads: a top's popcount must fit.
///
/// 17 is the most a top can certify at base 64:
/// a top's interval is 2^24 n wide with n >= 2^75, so over it n² moves by
/// at least 2^100 > 64^16 and n³ by at least 3·2^174 > 64^29; only digits
/// 17–25 of n² (9) and 30–37 of n³ (8) can agree at both ends. Every slice
/// seen has a 17-digit top, so the margin is 0 and none is needed. This
/// does not hold for other bases.
pub const MAXPOP: u32 = 17;
/// Per-slice account (`acc`, one buffer per slice): what every stage ran, compared by the host with what it queued.
/// Every word starts at 0, and no word may stay 0 for a slice whose stage ran.
/// `tops1`: valid parents examined (= the 64-slice level's `l5n[0]`) and tops certified (= `tstat[0]`).
const A_T1_EXAM: usize = 0;
const A_T1_CERT: usize = 1;
/// `tscan` ran (1).
const A_TSCAN: usize = 2;
/// `tops2`: tops placed (= `tstat[0]`); `tdigz2`, `toprec2`: rows written (= `tstat[0]`).
const A_T2_PLACED: usize = 3;
const A_TDIG: usize = 4;
const A_TREC: usize = 5;
const ACC_WORDS: usize = 20;
/// Grid of the per-slice top kernels (a grid-stride loop over the valid parents).
const TOPS_CUBES: u32 = 1024;
/// Nice numbers a group may report.
const NICE_CAP: u32 = 4096;

/// The tops of a slice on the device (base 64, f0 4, k 10): one thread per
/// prefix (unit d, lead h), the certificate by 32-bit limbs and shifts (the
/// function of `cpu::top_cert`; n² has 26 digits and n³ 38 over the whole
/// base, so the lengths always agree), then a count per segment (d, h mod
/// 63), a scan, and a scatter into the segments. The order inside a
/// segment is the device's; nothing downstream depends on it.
mod dtops {
    use super::{A_T1_CERT, A_T1_EXAM, A_T2_PLACED, A_TDIG, A_TREC, A_TSCAN, MAXPOP};
    use cubecl::prelude::*;

    /// `r = x·y` for little-endian 32-bit limbs (comptime sizes).
    #[cube]
    fn mul(
        x: &Array<u32>,
        y: &Array<u32>,
        r: &mut Array<u32>,
        #[comptime] nx: u32,
        #[comptime] ny: u32,
    ) {
        let mut acc = Array::<u64>::new(comptime!((nx + ny) as usize));
        #[unroll]
        for k in 0..comptime!(nx + ny) {
            acc[k as usize] = 0u64;
        }
        #[unroll]
        for i in 0..nx {
            #[unroll]
            for j in 0..ny {
                let p = u64::cast_from(x[i as usize]) * u64::cast_from(y[j as usize]);
                acc[comptime!(i + j) as usize] += p & 0xFFFF_FFFFu64;
                acc[comptime!(i + j + 1) as usize] += p >> 32u64;
            }
        }
        let mut carry = 0u64;
        #[unroll]
        for k in 0..comptime!(nx + ny) {
            let v = acc[k as usize] + carry;
            r[k as usize] = u32::cast_from(v & 0xFFFF_FFFFu64);
            carry = v >> 32u64;
        }
    }

    /// Base-64 digit j (comptime) of a limb array.
    #[cube]
    fn dg(x: &Array<u32>, #[comptime] j: u32) -> u32 {
        let w = comptime!((6 * j) / 32);
        let o = comptime!((6 * j) % 32);
        let mut v = x[w as usize] >> o;
        if comptime!(o > 26) {
            v |= x[comptime!(w + 1) as usize] << comptime!(32 - o);
        }
        v & 63u32
    }

    /// One power's part of the certificate: digits top..=10 while x and y
    /// agree; (mask, its digits at positions >= 12, repeated).
    #[cube]
    fn cert_pow(
        x: &Array<u32>,
        y: &Array<u32>,
        mask_in: u64,
        mhi_in: u64,
        #[comptime] top: u32,
    ) -> (u64, u64, bool) {
        let mut mask = mask_in;
        let mut mhi = mhi_in;
        let mut live = true;
        let mut bad = false;
        #[unroll]
        for s in 0..comptime!(top - 9) {
            let dx = dg(x, comptime!(top - s));
            let dy = dg(y, comptime!(top - s));
            if live {
                if dx != dy {
                    live = false;
                } else {
                    let bit = 1u64 << u64::cast_from(dx);
                    if (mask & bit) != 0u64 {
                        bad = true;
                        live = false;
                    }
                    mask |= bit;
                    if comptime!(top - s >= 12) {
                        mhi |= bit;
                    }
                }
            }
        }
        (mask, mhi, bad)
    }

    /// The top hierarchy's coarser level, once per 64 slices (digits 5-8 =
    /// `q`): thread i = d·2^15 + (h − 2^15) certifies the prefix n div 2^30
    /// = h·2^30 + d·2^24 + q over its 2^30 n; the valid ones are appended to
    /// `l5` (h | d << 16), their count in `l5n[0]`. A slice's top (digit 4
    /// added) can only be valid under a valid parent: its interval is inside
    /// the parent's, so its certificate holds the parent's digits.
    #[cube(launch_unchecked)]
    pub fn tops5_kernel(l5: &mut Array<u32>, l5n: &mut Array<Atomic<u32>>, q: u32) {
        let i = ABSOLUTE_POS_X;
        if i < 2_097_152u32 {
            let d = i >> 15u32;
            let h = 32768u32 + (i & 32767u32);
            // p = h·2^30 + d·2^24 + q, a = p·2^30, c = a + 2^30 − 1, in 32-bit limbs
            let p = (u64::cast_from(h) << 30u64) | (u64::cast_from(d) << 24u64) | u64::cast_from(q);
            let mut a = Array::<u32>::new(3usize);
            let mut c = Array::<u32>::new(3usize);
            a[0] = u32::cast_from((p & 3u64) << 30u64);
            a[1] = u32::cast_from((p >> 2u64) & 0xFFFF_FFFFu64);
            a[2] = u32::cast_from(p >> 34u64);
            c[0] = a[0] | 0x3FFF_FFFFu32;
            c[1] = a[1];
            c[2] = a[2];
            let mut a2 = Array::<u32>::new(6usize);
            let mut c2 = Array::<u32>::new(6usize);
            mul(&a, &a, &mut a2, 3u32, 3u32);
            mul(&c, &c, &mut c2, 3u32, 3u32);
            let mut a3 = Array::<u32>::new(9usize);
            let mut c3 = Array::<u32>::new(9usize);
            mul(&a2, &a, &mut a3, 6u32, 3u32);
            mul(&c2, &c, &mut c3, 6u32, 3u32);
            let (m1, h1, bad1) = cert_pow(&a2, &c2, 0u64, 0u64, 25u32);
            let (_m2, _h2, bad2) = cert_pow(&a3, &c3, m1, h1, 37u32);
            if !bad1 && !bad2 {
                let slot = l5n[0usize].fetch_add(1u32);
                l5[slot as usize] = h | (d << 16u32);
            }
        }
        // positive evidence: cubes done (= the grid)
        if UNIT_POS_X == 0u32 {
            l5n[1usize].fetch_add(1u32);
        }
    }

    /// Thread i < l5n: the slice's top under the i-th valid parent of `l5`
    /// (the parent's lead h and unit d, the slice's digit 4): certificate,
    /// then a count in segc[d·63 + h mod 63].
    #[cube(launch_unchecked)]
    pub fn tops1_kernel(
        tm: &mut Array<u64>,
        thm: &mut Array<u64>,
        tv: &mut Array<u32>,
        segc: &mut Array<Atomic<u32>>,
        tstat: &mut Array<Atomic<u32>>,
        l5: &Array<u32>,
        l5n: &Array<u32>,
        pip: u32,
        // F_POP12 (64): the popcount limit checked as 12 instead of MAXPOP
        fault: u32,
        acc: &mut Array<Atomic<u32>>,
    ) {
        let n5 = l5n[0usize];
        let plim = select((fault & 64u32) != 0u32, 12u32, MAXPOP);
        let mut i = ABSOLUTE_POS_X;
        let mut exam = 0u32;
        let mut cert = 0u32;
        while i < n5 {
            exam += 1u32;
            let hd = l5[i as usize];
            let d = hd >> 16u32;
            let h = hd & 0xFFFFu32;
            // p = h·2^36 + d·2^30 + pip, a = p·2^24, c = a + 2^24 − 1, in 32-bit limbs
            let p =
                (u64::cast_from(h) << 36u64) | (u64::cast_from(d) << 30u64) | u64::cast_from(pip);
            let mut a = Array::<u32>::new(3usize);
            let mut c = Array::<u32>::new(3usize);
            a[0] = u32::cast_from((p & 0xFFu64) << 24u64);
            a[1] = u32::cast_from((p >> 8u64) & 0xFFFF_FFFFu64);
            a[2] = u32::cast_from(p >> 40u64);
            c[0] = a[0] | 0x00FF_FFFFu32;
            c[1] = a[1];
            c[2] = a[2];
            let mut a2 = Array::<u32>::new(6usize);
            let mut c2 = Array::<u32>::new(6usize);
            mul(&a, &a, &mut a2, 3u32, 3u32);
            mul(&c, &c, &mut c2, 3u32, 3u32);
            let mut a3 = Array::<u32>::new(9usize);
            let mut c3 = Array::<u32>::new(9usize);
            mul(&a2, &a, &mut a3, 6u32, 3u32);
            mul(&c2, &c, &mut c3, 6u32, 3u32);
            let (m1, h1, bad1) = cert_pow(&a2, &c2, 0u64, 0u64, 25u32);
            let (m2, h2, bad2) = cert_pow(&a3, &c3, m1, h1, 37u32);
            let ok = !bad1 && !bad2;
            tv[i as usize] = select(ok, 1u32, 0u32);
            if ok {
                cert += 1u32;
                tm[i as usize] = m2;
                thm[i as usize] = h2;
                segc[(d * 63u32 + h % 63u32) as usize].fetch_add(1u32);
                if m2.count_ones() > plim {
                    tstat[1usize].fetch_add(1u32);
                }
            }
            i += CUBE_COUNT_X * CUBE_DIM_X;
        }
        // positive evidence: valid parents examined (= l5n[0]) and tops certified (= tscan's sum)
        let pe = plane_sum(exam);
        let pc = plane_sum(cert);
        if UNIT_POS_PLANE == 0u32 {
            if pe > 0u32 {
                acc[A_T1_EXAM].fetch_add(pe);
            }
            if pc > 0u32 {
                acc[A_T1_CERT].fetch_add(pc);
            }
        }
    }

    /// One cube of 1,024: segment starts (tseg pairs), cursors, the top count
    /// in tstat[0] and the prefixes certified (the valid parents) in tstat[2].
    #[cube(launch_unchecked)]
    pub fn tscan_kernel(
        segc: &Array<u32>,
        tseg: &mut Array<u32>,
        cur: &mut Array<Atomic<u32>>,
        tstat: &mut Array<u32>,
        l5n: &Array<u32>,
        acc: &mut Array<Atomic<u32>>,
    ) {
        let mut sums = SharedMemory::<u32>::new(1024usize);
        let t = UNIT_POS_X;
        if t == 0u32 {
            tstat[2usize] = l5n[0usize];
            acc[A_TSCAN].fetch_add(1u32);
        }
        let mut local = 0u32;
        if t < 1008u32 {
            for j in 0..4u32 {
                local += segc[(t * 4u32 + j) as usize];
            }
        }
        sums[t as usize] = local;
        sync_cube();
        let mut step = 1u32;
        while step < 1024u32 {
            let mut v = sums[t as usize];
            if t >= step {
                v += sums[(t - step) as usize];
            }
            sync_cube();
            sums[t as usize] = v;
            sync_cube();
            step *= 2u32;
        }
        if t < 1008u32 {
            let mut run = sums[t as usize] - local;
            for j in 0..4u32 {
                let k = t * 4u32 + j;
                tseg[(2u32 * k) as usize] = run;
                cur[k as usize].store(run);
                run += segc[k as usize];
                tseg[(2u32 * k + 1u32) as usize] = run;
            }
            if t == 1007u32 {
                tstat[0usize] = run;
            }
        }
    }

    /// Each certified prefix into its segment: tmask and thd = h | d << 16,
    /// and tmhi, the prefilter's mask (its digits at positions >= 12).
    #[cube(launch_unchecked)]
    pub fn tops2_kernel(
        tm: &Array<u64>,
        thm: &Array<u64>,
        tv: &Array<u32>,
        cur: &mut Array<Atomic<u32>>,
        tmask: &mut Array<u64>,
        thd: &mut Array<u32>,
        tmhi: &mut Array<u64>,
        l5: &Array<u32>,
        l5n: &Array<u32>,
        cap: u32,
        acc: &mut Array<Atomic<u32>>,
    ) {
        let n5 = l5n[0usize];
        let mut i = ABSOLUTE_POS_X;
        let mut placed = 0u32;
        while i < n5 {
            if tv[i as usize] == 1u32 {
                let hd = l5[i as usize];
                let d = hd >> 16u32;
                let h = hd & 0xFFFFu32;
                let slot = cur[(d * 63u32 + h % 63u32) as usize].fetch_add(1u32);
                if slot < cap {
                    tmask[slot as usize] = tm[i as usize];
                    thd[slot as usize] = h | (d << 16u32);
                    tmhi[slot as usize] = thm[i as usize];
                    placed += 1u32;
                }
            }
            i += CUBE_COUNT_X * CUBE_DIM_X;
        }
        // positive evidence: tops placed (= tstat[0])
        let pp = plane_sum(placed);
        if UNIT_POS_PLANE == 0u32 && pp > 0u32 {
            acc[A_T2_PLACED].fetch_add(pp);
        }
    }

    /// tdigz with the top count read on the device (tstat[0]).
    #[cube(launch_unchecked)]
    pub fn tdigz2_kernel(
        tmask: &Array<u64>,
        tdig: &mut Array<u32>,
        hist: &mut Array<u32>,
        lcnt: &mut Array<u32>,
        tstat: &Array<u32>,
        cap: u32,
        acc: &mut Array<Atomic<u32>>,
    ) {
        let i = ABSOLUTE_POS_X;
        if i < 16128u32 {
            hist[i as usize] = 0u32;
        }
        if i == 0u32 {
            lcnt[0usize] = 0u32;
        }
        let live = i < min(tstat[0usize], cap);
        let mut xm = 0u64;
        if live {
            xm = tmask[i as usize];
        }
        // positive evidence: rows written (= tstat[0]). A top with an empty mask has no digit to pad its row with
        // (its first digit would be 64, which spills into the next 6-bit field and reads as digits 0 and 1): its row
        // is not counted, so the rows law fails loudly. Unreachable at base 64: n²'s digit 25 and n³'s digit 37
        // would both have to change inside one 2^24-wide top interval.
        let rows = plane_sum(select(live && xm != 0u64, 1u32, 0u32));
        if UNIT_POS_PLANE == 0u32 && rows > 0u32 {
            acc[A_TDIG].fetch_add(rows);
        }
        if live {
            let mut x = xm;
            let first = x.trailing_zeros();
            let mut dw = Array::<u32>::new(4usize);
            #[unroll]
            for k in 0..4u32 {
                dw[k as usize] = 0u32;
            }
            #[unroll]
            for k in 0..20u32 {
                let v = select(x != 0u64, x.trailing_zeros(), first);
                x &= x - select(x != 0u64, 1u64, 0u64);
                dw[comptime!(k / 5) as usize] |= v << comptime!(6 * (k % 5));
            }
            #[unroll]
            for k in 0..4u32 {
                tdig[(i * 4u32 + k) as usize] = dw[k as usize];
            }
        }
    }

    /// toprec with the top count read on the device.
    #[cube(launch_unchecked)]
    pub fn toprec2_kernel(
        thd: &Array<u32>,
        top_rec: &mut Array<u32>,
        tstat: &Array<u32>,
        pip_hi: u32,
        cap: u32,
        acc: &mut Array<Atomic<u32>>,
    ) {
        let i = ABSOLUTE_POS_X;
        let live = i < min(tstat[0usize], cap);
        // positive evidence: rows written (= tstat[0])
        let rows = plane_sum(select(live, 1u32, 0u32));
        if UNIT_POS_PLANE == 0u32 && rows > 0u32 {
            acc[A_TREC].fetch_add(rows);
        }
        if live {
            let h = thd[i as usize] & 0xFFFFu32;
            let d = thd[i as usize] >> 16u32;
            let w6 = (d << 24u32) | pip_hi;
            let o = 8u32 * i;
            top_rec[o as usize] = ((h & 3u32) << 30u32) | w6;
            top_rec[(o + 1u32) as usize] = h >> 2u32;
            top_rec[(o + 2u32) as usize] = 0u32;
            top_rec[(o + 3u32) as usize] = 0u32;
            top_rec[(o + 4u32) as usize] = 0u32;
            top_rec[(o + 5u32) as usize] = 0u32;
            top_rec[(o + 6u32) as usize] = w6;
            top_rec[(o + 7u32) as usize] = 0u32;
        }
    }
}

// ------------------------------------------------------------------------------------------------ host: tops

/// `a·b` for `a, b < 2^128`, as 4 little-endian words.
fn mul_wide(a: u128, b: u128) -> [u64; 4] {
    let (a0, a1) = (a as u64 as u128, a >> 64);
    let (b0, b1) = (b as u64 as u128, b >> 64);
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 64) + (p01 as u64 as u128) + (p10 as u64 as u128);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    [p00 as u64, mid as u64, hi as u64, (hi >> 64) as u64]
}

/// `x·b` for a 256-bit `x` and `b < 2^128` (the product must fit 256 bits).
fn mul_4x2(x: [u64; 4], b: u128) -> [u64; 4] {
    let mut r = [0u64; 4];
    let bw = [b as u64, (b >> 64) as u64];
    for i in 0..4 {
        let mut carry = 0u128;
        for (j, &bj) in bw.iter().enumerate() {
            if i + j >= 4 {
                debug_assert!(x[i] == 0 || bj == 0 || carry == 0);
                break;
            }
            let cur = r[i + j] as u128 + x[i] as u128 * bj as u128 + carry;
            r[i + j] = cur as u64;
            carry = cur >> 64;
        }
        if i + 2 < 4 {
            let cur = r[i + 2] as u128 + carry;
            r[i + 2] = cur as u64;
            debug_assert!(cur >> 64 == 0 || i + 3 < 4);
            if i + 3 < 4 {
                r[i + 3] += (cur >> 64) as u64;
            }
        }
    }
    r
}

fn bitlen(x: &[u64; 4]) -> u32 {
    for i in (0..4).rev() {
        if x[i] != 0 {
            return 64 * i as u32 + 64 - x[i].leading_zeros();
        }
    }
    0
}

/// Base-64 digit `j` of a 256-bit number.
fn digit64(x: &[u64; 4], j: u32) -> u32 {
    let bit = 6 * j;
    let (w, o) = ((bit / 64) as usize, bit % 64);
    let mut v = x[w] >> o;
    if o > 58 && w + 1 < 4 {
        v |= x[w + 1] << (64 - o);
    }
    (v & 63) as u32
}

/// One power's part of a top certificate (digits at positions >= 10 equal
/// from the top down); false if a digit repeats.
fn cert_part(x: &[u64; 4], y: &[u64; 4], mask: &mut u64, mhi: &mut u64) -> bool {
    let lx = bitlen(x).div_ceil(6);
    if lx != bitlen(y).div_ceil(6) {
        return true;
    }
    let mut j = lx;
    while j > 10 {
        j -= 1;
        let dx = digit64(x, j);
        if dx != digit64(y, j) {
            break;
        }
        let bit = 1u64 << dx;
        if *mask & bit != 0 {
            return false;
        }
        *mask |= bit;
        if j >= 12 {
            *mhi |= bit;
        }
    }
    true
}

/// The certificate of the base-64 top interval `[a, c]` at kpos 10 (the same
/// function as `cpu::top_cert`, by shifts; tested against it).
pub fn top_cert_b64(a: u128, c: u128) -> Option<u64> {
    top_cert_b64_split(a, c).map(|x| x.0)
}

/// [`top_cert_b64`] and its digits at positions `>= 12` (the prefilter's
/// `mhi`, `cpu::top_cert_split` at 10, 12).
pub fn top_cert_b64_split(a: u128, c: u128) -> Option<(u64, u64)> {
    let (mut mask, mut mhi) = (0u64, 0u64);
    let (a2, c2) = (mul_wide(a, a), mul_wide(c, c));
    if !cert_part(&a2, &c2, &mut mask, &mut mhi) {
        return None;
    }
    let (a3, c3) = (mul_4x2(a2, a), mul_4x2(c2, c));
    if !cert_part(&a3, &c3, &mut mask, &mut mhi) {
        return None;
    }
    Some((mask, mhi))
}

/// The depth-4 roots (r4 with distinct digits 0–3 of r4² and r4³ mod 2^60), ascending.
fn root_mask(r4: u64) -> u64 {
    let s = r4.wrapping_mul(r4) & MASK60;
    let c = s.wrapping_mul(r4) & MASK60;
    let mut m = 0u64;
    for j in 0..4 {
        let a = 1u64 << ((s >> (6 * j)) & 63);
        let b = 1u64 << ((c >> (6 * j)) & 63);
        if (m & a) != 0 || (m & b) != 0 || a == b {
            return 0;
        }
        m |= a | b;
    }
    m
}

/// The mask of the parent of root r4 in slice pip (0 if a digit 0–8 repeats).
fn parent_mask(r4: u64, pip: u64) -> u64 {
    let r = r4 + (pip << 24);
    let s = r.wrapping_mul(r) & MASK60;
    let c = s.wrapping_mul(r) & MASK60;
    let mut m = 0u64;
    for j in 0..9 {
        m |= (1u64 << ((s >> (6 * j)) & 63)) | (1u64 << ((c >> (6 * j)) & 63));
    }
    if m.count_ones() == 18 { m } else { 0 }
}

/// Every depth-4 root, ascending (9,298,544 of them).
pub fn depth4_roots() -> Vec<u32> {
    (0..(1u32 << 24))
        .filter(|&r| root_mask(r as u64) != 0)
        .collect()
}

/// A slice's tops, as the device reads them.
pub struct SliceTops {
    pub pip: u64,
    /// Masks, sorted by (unit d, h mod 63), leads ascending inside.
    pub tmask: Vec<u64>,
    /// h | d << 16 per top, same order.
    pub thd: Vec<u32>,
    /// The certificate's digits at positions >= 12 (the prefilter's), same order.
    pub tmhi: Vec<u64>,
    /// Segments [(d·63 + ct)·2], [+1] of the sorted tops.
    pub tseg: Vec<u32>,
    /// The 8 key digits of the parents' sort.
    pub rank: [u32; 8],
    pub tested: u64,
    /// The largest top popcount, and the largest probe count of a job.
    pub maxpop: u32,
    pub maxprobe: u32,
}

/// Leads of a base-64 unit: h in [2^15, 2^16).
const H_LO: u64 = 1 << 15;
const H_HI: u64 = 1 << 16;
/// One root in this many feeds the key's parent digit counts.
const KEY_SAMPLE: usize = 16;

/// The tops of slice `pip` (digits 4–8), every unit; the key from the
/// tops' digit counts and a 1/16 sample of the parents'.
pub fn slice_tops(pip: u64, roots: &[u32]) -> SliceTops {
    let mut by: Vec<Vec<(u64, u32, u64)>> = vec![Vec::new(); 64 * 63];
    let mut tested = 0u64;
    let mut ft = vec![0u64; 64];
    let mut maxpop = 0;
    for d in 0..64u64 {
        for h in H_LO..H_HI {
            let p = (h << 36) | (d << 30) | pip;
            let a = (p as u128) << 24;
            tested += 1;
            if let Some((m, mh)) = top_cert_b64_split(a, a + (1 << 24) - 1) {
                by[(d * 63 + h % 63) as usize].push((m, (h as u32) | ((d as u32) << 16), mh));
                maxpop = maxpop.max(m.count_ones());
                let mut x = m;
                while x != 0 {
                    ft[x.trailing_zeros() as usize] += 1;
                    x &= x - 1;
                }
            }
        }
    }
    let mut tmask = Vec::new();
    let mut thd = Vec::new();
    let mut tmhi = Vec::new();
    let mut tseg = vec![0u32; 64 * 63 * 2];
    for (s, v) in by.iter().enumerate() {
        tseg[2 * s] = tmask.len() as u32;
        for &(m, x, mh) in v {
            tmask.push(m);
            thd.push(x);
            tmhi.push(mh);
        }
        tseg[2 * s + 1] = tmask.len() as u32;
    }
    let mut maxprobe = 0;
    for c in 0..63u32 {
        for d in 0..64u32 {
            let cc = (c + d) % M;
            let mut n = 0;
            for &r in &ROOTS {
                let ct = (r + M - cc) % M;
                let s = ((d * M + ct) * 2) as usize;
                n += tseg[s + 1] - tseg[s];
            }
            maxprobe = maxprobe.max(n);
        }
    }
    let mut fp = vec![0u64; 64];
    for &r4 in roots.iter().step_by(KEY_SAMPLE) {
        let mut x = parent_mask(r4 as u64, pip);
        while x != 0 {
            fp[x.trailing_zeros() as usize] += 1;
            x &= x - 1;
        }
    }
    let rank: [u32; 8] = key_digits(64, &fp, &ft).try_into().expect("8 key digits");
    SliceTops {
        pip,
        tmask,
        thd,
        tmhi,
        tseg,
        rank,
        tested,
        maxpop,
        maxprobe,
    }
}

// ------------------------------------------------------------------------------------------------ host: device

/// Capacities of the device buffers (per launch batch unless noted).
#[derive(Clone, Copy, Debug)]
pub struct Caps {
    /// Parents of a slice.
    pub parents: u32,
    /// Tops of a slice.
    pub tops: u32,
    /// Survivors of a whole slice (a batch gets its share, plus slack).
    pub survivors: u32,
    /// Classes per launch batch (63: one launch per slice; lavapipe: 4).
    pub classes: u32,
    /// Nice numbers the device may report before a read (or, with
    /// `probe`, every survivor the check rebuilds).
    pub nice: u32,
    /// Tests: run the check in production's probe mode (it writes every n
    /// it rebuilds from the list entry and the top record).
    pub probe: bool,
    /// The prefilter's arithmetic; `None`: [`PrefilterForm::for_runtime`].
    pub prefilter: Option<PrefilterForm>,
}

/// The arithmetic of the expansion's middle-digit prefilter. Both forms compute the same predicate (the device
/// tests compare each with the CPU reference); they differ only in speed, by compiler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefilterForm {
    /// 32-bit limbs and the digits' one-hot bits in pairs of 32-bit words (`pf`): the faster form on CUDA (an
    /// RTX 3080), where a 64-bit variable shift costs two funnel shifts and a select.
    Limbs32,
    /// 24-bit limbs and each digit's one-hot bit by one 64-bit shift (`pf24`): every product fits AMD's full-rate
    /// 24-bit multiplies (measured with RADV's compiler for the RX 9070 XT, through SPIR-V).
    Limbs24,
}

impl PrefilterForm {
    /// The form for runtime `R`: [`Self::Limbs32`] on CUDA, where it was measured faster; [`Self::Limbs24`] on
    /// every other runtime (wgpu through SPIR-V, WGSL or Metal, and HIP).
    #[must_use]
    pub fn for_runtime<R: Runtime>() -> Self {
        #[cfg(feature = "cubecl-cuda")]
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<cubecl::cuda::CudaRuntime>() {
            return Self::Limbs32;
        }
        Self::Limbs24
    }
}

impl Caps {
    /// Measured b64 slices hold 1.04M parents, 239k tops and 11.8M
    /// survivors: about twice that.
    #[must_use]
    pub fn b64(classes: u32) -> Self {
        Caps {
            parents: 2_100_000,
            tops: 480_000,
            survivors: 24_000_000,
            classes,
            nice: NICE_CAP,
            probe: false,
            prefilter: None,
        }
    }
}

/// A slice's tops on the device.
struct SliceBufs {
    tmh: Handle,
    tsegh: Handle,
    thdh: Handle,
    /// The tops' prefilter masks.
    tmhih: Handle,
}

/// A slice's device tops, queued: its buffers, top status, account and 64-slice level.
struct DevPrep {
    sb: SliceBufs,
    tstat: Handle,
    acc: Handle,
    l5n: Handle,
}

/// The device side: kernels compiled for one plane width, buffers allocated
/// once and reused by every slice.
pub struct GpuJoin<R: Runtime> {
    client: ComputeClient<R>,
    caps: Caps,
    /// Each top's digits for the probes (`tdig`).
    g_tdig: Handle,
    /// The next stage's digit histogram and list count, zeroed by `tdigz2`.
    histh: Handle,
    lcnt: Handle,
    top_rec: Handle,
    /// Device tops: every prefix's mask, prefilter mask and validity.
    tm: Handle,
    thm: Handle,
    tv: Handle,
    /// The top hierarchy: the valid parents (digits 5-12 fixed) of the
    /// current 64 slices, and (digits 5-8, their count) once queued.
    l5: Handle,
    l5cur: Mutex<Option<(u32, Handle)>>,
}

impl<R: Runtime> GpuJoin<R> {
    /// # Errors
    /// A device whose plane width the kernel does not take.
    pub fn new(client: ComputeClient<R>, caps: Caps) -> Result<Self> {
        let w = client.properties().hardware.plane_size_max;
        ensure!(
            [8u32, 16, 32, 64].contains(&w),
            "middle-out: plane width {w} not supported"
        );
        let mk = |v: Vec<u32>| client.create(cubecl::bytes::Bytes::from_elems(v));
        let nt = caps.tops as usize;
        let e = |bytes: usize| client.empty(bytes);
        Ok(Self {
            caps,
            g_tdig: e(nt * 16),
            histh: mk(vec![0u32; 16128]),
            lcnt: mk(vec![0u32; 1]),
            top_rec: e(nt * TOP_REC_WORDS as usize * 4),
            tm: e(8 << 21),
            thm: e(8 << 21),
            tv: e(4 << 21),
            l5: e(4 << 21),
            l5cur: Mutex::new(None),
            client,
        })
    }

    fn mk(&self, v: Vec<u32>) -> Handle {
        self.client.create(cubecl::bytes::Bytes::from_elems(v))
    }

    fn rd(&self, h: &Handle) -> Result<Vec<u32>> {
        Ok(u32::from_bytes(
            &self
                .client
                .read_one(h.clone())
                .map_err(|e| anyhow!("read: {e:?}"))?,
        )
        .to_vec())
    }
    /// Device tops of a slice; its buffers and top status.
    fn queue_dev_prep(&self, pip: u64) -> DevPrep {
        let nt = self.caps.tops as usize;
        let c = &self.client;
        let a = |h: &Handle, n: usize| unsafe { ArrayArg::from_raw_parts(h.clone(), n) };
        let segc = self.mk(vec![0u32; 4032]);
        let tstat = self.mk(vec![0u32; 3]);
        let acc = self.mk(vec![0u32; ACC_WORDS]);
        let full = 1u32 << 21;
        // the slice's 64-slice group's valid parents, made once per group (the stream orders their reuse)
        let q = (pip >> 6) as u32;
        let l5n = {
            let mut cur = self.l5cur.lock().expect("l5cur");
            match &*cur {
                Some((cq, h)) if *cq == q => h.clone(),
                _ => {
                    // (valid parents, cubes done)
                    let h = self.mk(vec![0u32; 2]);
                    unsafe {
                        dtops::tops5_kernel::launch_unchecked::<R>(
                            &self.client,
                            CubeCount::Static(full / NT, 1, 1),
                            CubeDim::new_1d(NT),
                            ArrayArg::from_raw_parts(self.l5.clone(), full as usize),
                            ArrayArg::from_raw_parts(h.clone(), 2),
                            q,
                        );
                    }
                    *cur = Some((q, h.clone()));
                    h
                }
            }
        };
        let tsegh = self.client.empty(4032 * 2 * 4);
        let tmh = self.client.empty(nt * 8);
        let thdh = self.client.empty(nt * 4);
        let tmhih = self.client.empty(nt * 8);
        let cur = self.client.empty(4032 * 4);
        unsafe {
            dtops::tops1_kernel::launch_unchecked::<R>(
                c,
                CubeCount::Static(TOPS_CUBES, 1, 1),
                CubeDim::new_1d(NT),
                a(&self.tm, full as usize),
                a(&self.thm, full as usize),
                a(&self.tv, full as usize),
                a(&segc, 4032),
                a(&tstat, 3),
                a(&self.l5, full as usize),
                a(&l5n, 1),
                pip as u32,
                0u32,
                a(&acc, ACC_WORDS),
            );
            dtops::tscan_kernel::launch_unchecked::<R>(
                c,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1024),
                a(&segc, 4032),
                a(&tsegh, 4032 * 2),
                a(&cur, 4032),
                a(&tstat, 3),
                a(&l5n, 1),
                a(&acc, ACC_WORDS),
            );
            dtops::tops2_kernel::launch_unchecked::<R>(
                c,
                CubeCount::Static(TOPS_CUBES, 1, 1),
                CubeDim::new_1d(NT),
                a(&self.tm, full as usize),
                a(&self.thm, full as usize),
                a(&self.tv, full as usize),
                a(&cur, 4032),
                a(&tmh, nt),
                a(&thdh, nt),
                a(&tmhih, nt),
                a(&self.l5, full as usize),
                a(&l5n, 1),
                nt as u32,
                a(&acc, ACC_WORDS),
            );
            dtops::tdigz2_kernel::launch_unchecked::<R>(
                c,
                CubeCount::Static((nt as u32).max(16128).div_ceil(NT), 1, 1),
                CubeDim::new_1d(NT),
                a(&tmh, nt),
                a(&self.g_tdig, nt * 4),
                a(&self.histh, 16128),
                a(&self.lcnt, 1),
                a(&tstat, 3),
                nt as u32,
                a(&acc, ACC_WORDS),
            );
            dtops::toprec2_kernel::launch_unchecked::<R>(
                c,
                CubeCount::Static((nt as u32).div_ceil(NT), 1, 1),
                CubeDim::new_1d(NT),
                a(&thdh, nt),
                a(&self.top_rec, nt * 8),
                a(&tstat, 3),
                (pip >> 6) as u32,
                nt as u32,
                a(&acc, ACC_WORDS),
            );
        }
        DevPrep {
            sb: SliceBufs {
                tmh,
                tsegh,
                thdh,
                tmhih,
            },
            tstat,
            acc,
            l5n,
        }
    }

    /// One slice's tops made on the device, after its account has been compared with what was queued: the tops
    /// `(h | d << 16, mask, prefilter mask)` in the device's order, and the segment bounds (`tseg`).
    ///
    /// # Errors
    /// Device errors, more tops than the cap, a top over `MAXPOP` digits, or a failed account.
    #[allow(clippy::type_complexity)]
    pub fn run_tops_dev(&self, pip: u64) -> Result<(Vec<(u32, u64, u64)>, Vec<u32>)> {
        let DevPrep {
            sb,
            tstat,
            acc,
            l5n,
        } = self.queue_dev_prep(pip);
        cubecl::future::block_on(self.client.sync()).map_err(|e| anyhow!("sync: {e:?}"))?;
        let v = self.rd(&tstat)?;
        ensure!(
            v[0] <= self.caps.tops,
            "middle-out: {} tops > cap {}",
            v[0],
            self.caps.tops
        );
        ensure!(
            v[1] == 0,
            "middle-out: {} tops of more than {MAXPOP} digits",
            v[1]
        );
        Self::check_tops(pip, &self.rd(&acc)?, &self.rd(&l5n)?, v[0])?;
        let ntops = v[0] as usize;
        let thd = self.rd(&sb.thdh)?;
        let tmw = self.rd(&sb.tmh)?;
        let tmhiw = self.rd(&sb.tmhih)?;
        let word = |w: &[u32], i: usize| u64::from(w[2 * i]) | u64::from(w[2 * i + 1]) << 32;
        let tops = (0..ntops)
            .map(|i| (thd[i], word(&tmw, i), word(&tmhiw, i)))
            .collect();
        Ok((tops, self.rd(&sb.tsegh)?))
    }

    /// The tops stage's account `a` of slice `pip` against what was queued: the 64-slice level `l` (valid
    /// parents, cubes done) and the slice's `ntops`.
    fn check_tops(pip: u64, a: &[u32], l: &[u32], ntops: u32) -> Result<()> {
        let fail = |what: &str, got: u64, want: u64| -> Result<()> {
            ensure!(
                got == want,
                "middle-out: slice {pip}: {what}: {got}, want {want} (account {a:?})"
            );
            Ok(())
        };
        fail(
            "tops5 cubes done",
            u64::from(l[1]),
            u64::from((1u32 << 21) / NT),
        )?;
        fail(
            "tops1 valid parents examined",
            u64::from(a[A_T1_EXAM]),
            u64::from(l[0]),
        )?;
        fail(
            "tops1 tops certified",
            u64::from(a[A_T1_CERT]),
            u64::from(ntops),
        )?;
        fail("tscan ran", u64::from(a[A_TSCAN]), 1)?;
        fail(
            "tops2 tops placed",
            u64::from(a[A_T2_PLACED]),
            u64::from(ntops),
        )?;
        fail("tdigz2 rows", u64::from(a[A_TDIG]), u64::from(ntops))?;
        fail("toprec2 rows", u64::from(a[A_TREC]), u64::from(ntops))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midout::Coord;
    use crate::midout::cpu::{Base, Shape, top_cert, top_cert_split, unit_tops};

    #[test]
    fn top_cert_b64_equals_the_reference() {
        let coord = Coord::for_base(64).unwrap();
        let base = Base::new(&coord);
        let mut x = 0x1234_5678_9abc_def1u64;
        let mut n_some = 0;
        for i in 0..20_000u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let h = H_LO + x % (H_HI - H_LO);
            let low = (x >> 20) & ((1 << 36) - 1);
            let p = (h << 36) | if i % 2 == 0 { low } else { low & !0xFFF };
            let a = (p as u128) << 24;
            let c = a + (1 << 24) - 1;
            let want = top_cert::<u64>(&base, a, c, 10);
            assert_eq!(top_cert_b64(a, c), want, "p {p}");
            assert_eq!(
                top_cert_b64_split(a, c),
                top_cert_split::<u64>(&base, a, c, 10, 12),
                "p {p}: prefilter mask"
            );
            n_some += usize::from(want.is_some());
        }
        assert!(n_some > 1000);
    }

    #[test]
    fn slice_tops_equal_the_reference_units() {
        let coord = Coord::for_base(64).unwrap();
        let base = Base::new(&coord);
        let pip = 712_012_851u64;
        let st = slice_tops(pip, &[]);
        for d in [0u64, 17, 63] {
            let mut tested = 0;
            let want = unit_tops::<u64>(
                &base,
                Shape { f0: 4, k: 10 },
                u128::from(pip + (d << 30)),
                &mut tested,
            );
            let mut got: Vec<(u128, u64, u64)> = (0..st.tmask.len())
                .filter(|&i| u64::from(st.thd[i] >> 16) == d)
                .map(|i| (u128::from(st.thd[i] & 0xFFFF), st.tmask[i], st.tmhi[i]))
                .collect();
            got.sort_unstable();
            let w: Vec<(u128, u64, u64)> = want.iter().map(|t| (t.h, t.mask, t.mhi)).collect();
            assert_eq!(got, w, "unit {d}");
        }
        assert_eq!(st.tmask.len(), 238_813);
        assert_eq!(st.tested, 1 << 21);
    }

    fn device() -> Option<crate::cubecl_backend::CubeclContext> {
        #[cfg(feature = "cubecl-cuda")]
        if std::env::var("MIDOUT_CUDA").is_ok() {
            return crate::cubecl_backend::CubeclContext::new_cuda(0).ok();
        }
        crate::cubecl_backend::CubeclContext::new_default().ok()
    }

    /// Tier (b): the device's tops of base-64 slices equal the host's ([`slice_tops`]): every (lead, unit), its
    /// certified mask and its prefilter mask, and the bounds of every segment. Two slices of one 64-slice group
    /// (the second reuses the group's valid parents) and one of the next group; `MIDOUT_GPU_SLICES` (a comma
    /// list of digit-4..8 values) instead.
    #[test]
    #[ignore = "needs a GPU (lavapipe will do; MIDOUT_CUDA=1 for CUDA)"]
    fn cubecl_midout_device_tops_equal_host() {
        let ctx = device().expect("a device");
        let pips: Vec<u64> = std::env::var("MIDOUT_GPU_SLICES")
            .unwrap_or_else(|_| "712012851,712012850,712012915".into())
            .split(',')
            .map(|s| s.parse().unwrap())
            .collect();
        macro_rules! go {
            ($client:expr) => {{
                let gj = GpuJoin::new($client, Caps::b64(4)).unwrap();
                println!("device {}", ctx.device_name());
                for &pip in &pips {
                    let st = slice_tops(pip, &[]);
                    let (mut tops, tseg) = gj.run_tops_dev(pip).unwrap();
                    let mut htops: Vec<(u32, u64, u64)> = (0..st.tmask.len())
                        .map(|i| (st.thd[i], st.tmask[i], st.tmhi[i]))
                        .collect();
                    htops.sort_unstable();
                    tops.sort_unstable();
                    assert_eq!(tops.len(), htops.len(), "slice {pip}: top counts");
                    assert!(
                        tops == htops,
                        "slice {pip}: device tops differ from the host's"
                    );
                    assert!(
                        tseg == st.tseg,
                        "slice {pip}: device segments differ from the host's"
                    );
                    println!("slice {pip}: device tops = host tops ({})", tops.len());
                }
            }};
        }
        match &ctx {
            crate::cubecl_backend::CubeclContext::Wgpu { client, .. } => go!(client.clone()),
            #[cfg(feature = "cubecl-cuda")]
            crate::cubecl_backend::CubeclContext::Cuda { client, .. } => go!(client.clone()),
            #[allow(unreachable_patterns)]
            _ => panic!("unsupported runtime"),
        }
    }
}
