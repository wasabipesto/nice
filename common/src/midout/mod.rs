//! The middle-out join: a nice-only search whose work unit is a range of a
//! per-base coordinate instead of a range of n.
//!
//! - [`coord`]: the work unit. A field is `(base, v_start, v_size)` of a
//!   coordinate named in the claim; base 64's default fixes a few central
//!   digits of n (5–7) and nothing else. It defines what a field is and
//!   nothing of how one is searched.
//! - [`cpu`]: the join's exact CPU reference (any base 3–128, generic masks),
//!   the oracle for a device path and for audits.
//! - `gpu` (feature `cubecl`): the device path at base 64.
//!
//! A search of a field returns its nice numbers and two exact counters,
//! `survivors` and `checked` ([`cpu::FieldOutcome`]); both are properties of
//! (shape, field).
//!
//! # Tests
//!
//! - **(a) ordinary** (not ignored, CPU only, seconds): the coordinate
//!   (bijection, padding, the digits a field fixes), the CPU reference
//!   against brute force on small bases, the top certificate. They run in
//!   every `cargo test` (the device module's ones with `--features cubecl`).
//! - **(b) device, CI-sized** (`#[ignore]`, named `cubecl_midout_*`): a
//!   few base-64 slices' tops against the host's. CI's lavapipe job runs
//!   them with both compilers: `cargo test --release --features cubecl -p
//!   nice_common -- --ignored` (WGSL) and `--features cubecl-spirv ... --
//!   --ignored cubecl_` (SPIR-V). On a CUDA card: `--features cubecl-cuda`
//!   and `MIDOUT_CUDA=1`.
//! - **(c) long** (feature `midout-box-tests`, in no default or umbrella
//!   set, so CI never builds them): the CPU reference on every slice of the
//!   small bases and on real slices of bases 64 and 65. Their sizes come
//!   from `MIDOUT_*` variables, each documented on its test.

pub mod arith;
pub mod coord;
pub mod cpu;
#[cfg(feature = "cubecl")]
pub mod gpu;
pub mod mask;

pub use coord::Coord;
pub use cpu::{FieldOutcome, Shape};
