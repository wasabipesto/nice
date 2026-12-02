//! The middle-out join: a nice-only search whose work unit is a range of a
//! per-base coordinate instead of a range of n.
//!
//! - [`coord`]: the work unit. A field is `(base, v_start, v_size)` of a
//!   coordinate named in the claim; base 64's default fixes a few central
//!   digits of n (5–7) and nothing else. It defines what a field is and
//!   nothing of how one is searched.
//!
//! # Tests
//!
//! - **(a) ordinary** (not ignored, CPU only, seconds): the coordinate
//!   (bijection, padding, the digits a field fixes). They run in every
//!   `cargo test`.

pub mod coord;

pub use coord::Coord;
