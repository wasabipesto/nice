//! The middle-out join: a nice-only search whose work unit is a range of a
//! per-base coordinate instead of a range of n. The client's `midout` mode
//! (`nice_client midout`) searches it; the API stores its fields
//! (`db_util::midout`) and reads submissions with [`validate`].
//!
//! - [`coord`]: the work unit. A field is `(base, v_start, v_size)` of a
//!   coordinate named in the claim; base 64's default fixes a few central
//!   digits of n (5–7) and nothing else. It defines what a field is and
//!   nothing of how one is searched.
//! - [`cpu`]: the join's exact CPU reference (any base 3–128, generic masks),
//!   the oracle for a device path and for audits.
//! - `gpu` (feature `cubecl`): the device path at base 64.
//! - `route` (feature `cubecl`): one entry point for the client's mode (the
//!   path per base, telemetry).
//! - [`validate`]: the server's reading of a submission: the body, and its
//!   checks against the claim's field that need no database.
//! - [`wire`]: the mode's endpoints (`GET /claim/midout`, `POST
//!   /submit/midout`) with their types and statuses, and the guard every
//!   other mode applies to a claim.
//!
//! The examples of `nice_common` that go with it: `midout_bench` (whole
//! base-64 fields on one device, in fs per admissible n), with the feature
//! `midout-bench`; `midout_fields` (a work list for the development server
//! `scripts/midout_coordinator.py`, which serves the mode's two endpoints on
//! one machine). Each prints its options with `--help`.
//!
//! A search of a field returns its nice numbers and two exact counters,
//! `survivors` and `checked` ([`cpu::FieldOutcome`]); both are properties of
//! (shape, field).
//!
//! # Tests
//!
//! - **(a) ordinary** (not ignored, CPU only, seconds): the coordinate
//!   (bijection, padding, the digits a field fixes), the CPU reference
//!   against brute force on small bases, the top certificate, the wire, a
//!   sampled coordinate partition. They run in every `cargo test` (the device
//!   module's ones with `--features cubecl`). The client's `midout_route`
//!   tests belong here too: the mode's options, and its loop driven with the
//!   CPU reference on bases 10 and 20 against the development server on
//!   127.0.0.1 (they need `python3`, and say so when they skip for want of
//!   it).
//! - **(b) device, CI-sized** (`#[ignore]`, named `cubecl_midout_*`): one
//!   base-64 slice's first batch against the CPU reference (its device tops
//!   against the host's; with and without shared parents), the check's
//!   rebuild of one class, and every fault loud on one slice. 4 classes per
//!   batch (lavapipe's bindings are at most 128 MiB). CI's lavapipe job runs
//!   them with both compilers: `cargo test --release --features cubecl -p
//!   nice_common -- --ignored` (WGSL) and `--features cubecl-spirv ... --
//!   --ignored cubecl_` (SPIR-V). On a CUDA card: `--features cubecl-cuda`
//!   and `MIDOUT_CUDA=1`.
//! - **(c) card-only or long** (feature `midout-box-tests`, in no default or
//!   umbrella set, so CI never builds them): the CPU reference on every slice
//!   of the small bases and on real slices of bases 64 and 65; whole base-64
//!   slices and fields on the device, the CUDA audits (key and group
//!   independence) and the full coordinate partition. Their sizes come from
//!   `MIDOUT_*` and `AUDIT_*` variables, each documented on its test; for
//!   example `MIDOUT_CUDA=1 cargo test --release -p nice_common --features
//!   cubecl-cuda,midout-box-tests --lib -- --ignored gpu_slices_equal_cpu`.

pub mod arith;
pub mod coord;
pub mod cpu;
#[cfg(feature = "cubecl")]
pub mod gpu;
pub mod mask;
#[cfg(feature = "cubecl")]
pub mod route;
pub mod validate;
pub mod wire;

pub use coord::Coord;
pub use cpu::{FieldOutcome, Shape};
