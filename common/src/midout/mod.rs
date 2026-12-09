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
//!   the oracle for both device paths and for audits.
//! - `gpu` (feature `cubecl`): the device path at base 64.
//! - `gpu_wide` (feature `cubecl`): the device path with two-word masks,
//!   bases 65–70 (and any base up to 70 in its tests).
//! - `route` (feature `cubecl`): one entry point for the client's mode (the
//!   path per base, telemetry).
//! - [`validate`]: the server's reading of a submission: the body, and its
//!   checks against the claim's field that need no database.
//! - [`wire`]: the mode's endpoints (`GET /claim/midout`, `POST
//!   /submit/midout`) with their types and statuses, and the guard every
//!   other mode applies to a claim.
//!
//! The examples of `nice_common` that go with it: `midout_bench` (whole
//! base-64 fields on one device, in fs per admissible n) and
//! `midout_wide_bench` (the wide path, bases 64–70), both with the feature
//! `midout-bench`; `midout_fields` (a work list for the development server
//! `scripts/midout_coordinator.py`, which serves the mode's two endpoints on
//! one machine). Each prints its options with `--help`.
//!
//! A search of a field returns its nice numbers and two exact counters,
//! `survivors` and `checked` ([`cpu::FieldOutcome`]); both are properties of
//! (shape, field), so the route reports them with the shape (`"shape": [f0,
//! k]` in its telemetry).
//!
//! # Tests: three tiers
//!
//! - **(a) ordinary** (not ignored, CPU only, seconds): the coordinate, the
//!   CPU reference against brute force on small bases, the top certificate,
//!   the wire and route logic, a sampled coordinate partition. They run in
//!   every `cargo test` (the device modules' ones with `--features cubecl`).
//!   The client's `midout_route` tests belong here too: the mode's options,
//!   and its loop driven with the CPU reference on bases 10 and 20 against
//!   the development server on 127.0.0.1 (they need `python3`, and say so
//!   when they skip for want of it).
//! - **(b) device, CI-sized** (`#[ignore]`, named `cubecl_midout_*`): one
//!   base-64 slice's first batch against the CPU reference (with and without
//!   shared parents), the check's rebuild of one class, every fault loud on
//!   one slice, and a base-40 slice and its faults on the wide path; 4
//!   classes per batch (lavapipe's bindings are at most 128 MiB). CI's
//!   lavapipe job runs them with both compilers: `cargo test --release
//!   --features cubecl -p nice_common -- --ignored` (WGSL) and
//!   `--features cubecl-spirv ... -- --ignored cubecl_` (SPIR-V). On a CUDA
//!   card: `--features cubecl-cuda` and `MIDOUT_CUDA=1`.
//! - **(c) card-only or long** (feature `midout-box-tests`, in no default
//!   or umbrella set; CI compiles them in `just lint` and never runs them):
//!   whole slices and fields, both coordinates against each other, the CUDA
//!   audits (sweep, key and group independence, out-of-memory) and the full
//!   coordinate partition. Their sizes come from `MIDOUT_*` and `AUDIT_*`
//!   variables, each documented on its test; for example `MIDOUT_CUDA=1
//!   cargo test --release -p nice_common --features
//!   cubecl-cuda,midout-box-tests --lib -- --ignored gpu_slices_equal_cpu`.

/// The operator's notes for the middle-out tables: the rollout and each
/// undo, resetting fields, disqualifying, what to watch. Printed by
/// `scripts/insert_midout_fields.rs --help`, and at the top of
/// `schema/migrations/2026-12-02_midout.sql` (a test keeps the two equal).
pub const OPERATOR_NOTES: &str = r#"OPERATING THE MIDDLE-OUT TABLES

Rollout, in this order:
1. schema/migrations/2026-12-02_midout.sql, between scheduled jobs runs.
   It gives up after 5 s rather than queue behind a jobs transaction
   that writes `bases`; if it does, nothing has changed: apply it again.
2. The API with /claim/midout and /submit/midout (204 until a base exists).
3. The jobs binary with the middle-out pass, before any insertion.
4. scripts/insert_midout_fields.rs for each base (64, then 65). It refuses
   a base no client build searches unless given --any-coordinate.
5. First claims from one machine; then the client release.

Undo, in the reverse order (B is the base). Clients may still be running,
so 0 comes first: it stops the claims on B, and 5 and 4 then lock B's
fields before deleting, so that no claim or submission can be added under
them and the claims' and submissions' foreign keys cannot fail.
0. Close B to new claims:
     UPDATE midout_fields SET last_claim_time = '9999-12-31'
       WHERE base_id = B AND check_level = 0;
   (A date far ahead, not 'infinity', which the API cannot read.) A claim
   handed out before can still be submitted, and is recorded until
   5 or 4 runs; one submitted while they run waits for them, then fails
   (503, and 404 once retried: the client stops). To open B again:
     UPDATE midout_fields SET last_claim_time = NULL
       WHERE base_id = B AND check_level = 0;
5. Claims and submissions of a base, and its fields back to unsearched,
   after 0 (the fields stay closed):
     BEGIN;
     SELECT COUNT(*) FROM (SELECT 1 FROM midout_fields
       WHERE base_id = B FOR UPDATE) AS locked;
     DELETE FROM midout_submissions WHERE field_id IN
       (SELECT id FROM midout_fields WHERE base_id = B);
     DELETE FROM midout_claims WHERE field_id IN
       (SELECT id FROM midout_fields WHERE base_id = B);
     UPDATE midout_fields SET check_level = 0, canon_submission_id = NULL,
       last_claim_time = '9999-12-31' WHERE base_id = B;
     COMMIT;
   then `just jobs-full`.
4. A base's rows, with its claims and submissions, after 0:
     BEGIN;
     SELECT COUNT(*) FROM (SELECT 1 FROM midout_fields
       WHERE base_id = B FOR UPDATE) AS locked;
     DELETE FROM midout_submissions WHERE field_id IN
       (SELECT id FROM midout_fields WHERE base_id = B);
     DELETE FROM midout_claims WHERE field_id IN
       (SELECT id FROM midout_fields WHERE base_id = B);
     DELETE FROM midout_fields WHERE base_id = B;
     DELETE FROM midout_chunks WHERE base_id = B;
     DELETE FROM midout_bases WHERE base_id = B;
     DELETE FROM bases WHERE id = B;
     COMMIT;
   then `just jobs-full`. Delete the chunks with the fields: the script
   refuses a base that has chunks and no fields.
3. The previous jobs binary, only once no middle-out rows remain (4 and 5
   undone), then `just jobs-full`. A jobs binary from before the middle-out
   pass must not run `--full` while middle-out rows exist: it rewrites
   those bases' `bases` rows as unsearched (minimum_cl 255) and deletes
   the middle-out credit.
2. The previous API binary; middle-out clients then stop on 404.
1. The tables, and the middle-out credit, once 4 is done for every base
   (else the jobs take the bases left in `bases` for n-range bases):
     BEGIN;
     DROP TABLE midout_submissions, midout_claims, midout_fields,
       midout_chunks, midout_bases, midout_job_state;
     DELETE FROM cache_search_daily_totals WHERE search_mode = 'midout';
     COMMIT;
   then `just jobs-full`. The current jobs binary runs without the tables
   (it warns and skips the middle-out pass).

Resetting a field (or a whole base: `WHERE base_id = B`) to unsearched:
     UPDATE midout_fields SET check_level = 0, canon_submission_id = NULL,
       last_claim_time = NULL WHERE id = F;
   The chunk statistics and the base's row are recomputed only by
   `just jobs-full`: run it afterwards. Reset a field before deleting its
   canon submission, never after: a searched field without its canon row
   is reported by the jobs at ERROR and refuses later submissions (409).

Disqualifying submissions (`UPDATE midout_submissions SET disqualified =
true WHERE ...`, then `just jobs-full`) removes their credit only: the
fields they searched stay searched. To also put the fields of a faulty
client version V back to unsearched, then run `just jobs-full`:
     BEGIN;
     UPDATE midout_fields f SET check_level = 0,
       canon_submission_id = NULL, last_claim_time = NULL
     FROM midout_submissions s
     WHERE s.id = f.canon_submission_id AND s.client_version = 'V';
     UPDATE midout_fields f SET check_level = 1
     WHERE f.check_level = 2
       AND NOT EXISTS (SELECT 1 FROM midout_submissions s
         WHERE s.field_id = f.id AND s.matches_canon
           AND s.client_version <> 'V' AND NOT s.disqualified);
     COMMIT;
(The second statement takes back to level 1 every double-checked field
whose only agreeing checks came from V or were disqualified.)

What to watch: the API logs at ERROR a check that disagrees with its
canon, a submission for a field whose canon is missing, and a refused
body that reports nice numbers; at WARN every recorded nice number, every
canon with a zero counter at base 64 or above, and telemetry dropped for
a NUL in it. Of a request these lines copy at most 8 nice numbers (and
their count) and 64 characters of a string, as named fields after the
message. Each jobs run prints one "Middle-out totals" line; once, at
ERROR and WARN, the disagreements and nice numbers of the submissions
since the last run that reported (a run that fails before its end leaves
them to the next); and on every run, at ERROR until fixed, the searched
fields without their canon row and each chunk whose fields do not hold
its range.

Running the tests that need a database (on a scratch PostgreSQL built from
schema/schema.sql, never a shared one: the tests truncate and reset what
they use). Set NICE_TEST_DATABASE_URL to it, then
  cargo test --release --workspace
  cargo test --release -p nice_common --features database --test '*'
Without the variable those tests say they skip and pass. CI's test job
runs the default members (nice_client, nice_common) without a database,
so the API's and the jobs' tests run only this way. The client's tests
on a local stack (client/src/midout_route/tests/local_api.rs) also need
NICE_TEST_MIDOUT_DB, NICE_TEST_MIDOUT_API, NICE_TEST_MIDOUT_JOBS,
NICE_TEST_MIDOUT_API_BIN and NICE_TEST_MIDOUT_API_PORT, as that file
says."#;

pub mod arith;
pub mod coord;
pub mod cpu;
#[cfg(feature = "cubecl")]
pub mod gpu;
#[cfg(feature = "cubecl")]
pub mod gpu_wide;
pub mod mask;
#[cfg(feature = "cubecl")]
pub mod route;
pub mod validate;
pub mod wire;

pub use coord::Coord;
pub use cpu::{FieldOutcome, Shape};

#[cfg(test)]
mod tests {
    /// The migration's header carries [`super::OPERATOR_NOTES`] verbatim.
    #[test]
    fn the_migration_carries_the_operator_notes() {
        let sql = include_str!("../../../schema/migrations/2026-12-02_midout.sql");
        let begin = sql.find("-- BEGIN OPERATOR NOTES").expect("begin marker");
        let end = sql.find("-- END OPERATOR NOTES").expect("end marker");
        let notes: Vec<&str> = sql[begin..end]
            .lines()
            .skip(1)
            .map(|l| l.strip_prefix("-- ").unwrap_or(l.trim_start_matches("--")))
            .collect();
        assert_eq!(notes.join("\n"), super::OPERATOR_NOTES);
    }
}
