//! The mode's own loop and HTTP code (`run_loop`, `HttpApi`) against a
//! running API binary and its `PostgreSQL` on this machine, searching every
//! field with the exact CPU reference join (`midout::cpu`): small bases,
//! which no device path searches.
//!
//! Skipped unless these name a local stack (every address must be on this
//! machine; nothing here has a default):
//! - `NICE_TEST_MIDOUT_DB`: the database's URL (read and reset with `psql`),
//!   holding bases 10, 12 and 13 inserted by `scripts/insert_midout_fields.rs`
//!   and nothing else; the tests reset those bases to unsearched;
//! - `NICE_TEST_MIDOUT_API`: the API running on that database (the whole
//!   search of the three bases);
//! - `NICE_TEST_MIDOUT_JOBS`: the jobs binary, run against that database;
//! - `NICE_TEST_MIDOUT_API_BIN`, `NICE_TEST_MIDOUT_API_PORT`: an API binary
//!   the restart test starts, kills and starts again on that port (by its
//!   PID), on the same database.
//!
//! The two tests on the stack reset the same database: run them one at a
//! time (`--test-threads 1`). A third checks the brute force itself against
//! the CPU reference and needs no stack.
//!
//! The counts of every field are compared with a brute-force enumeration
//! written here in plain integers, sharing nothing with the join: the
//! definitions of `midout::cpu`'s module documentation (a root class mod
//! `b − 1`, a certified top, a certified bottom, disjoint masks; the
//! prefilter; nice numbers), applied to every n of the base's range.

use super::*;
use std::collections::BTreeMap;
use std::process::Command;

/// The exact CPU reference join as the loop's search, for fields that no
/// device path searches (`field_of` refuses them) and that are small enough
/// for it.
struct CpuReference {
    /// A pause after each field (the restart test's fields must take time).
    pause: Duration,
}

/// The largest base this search takes: the CPU reference is for small
/// fields, and a claim of a larger base is refused rather than searched for
/// hours.
const CPU_REFERENCE_MAX_BASE: u32 = 32;

impl FieldSearcher for CpuReference {
    fn accept(&mut self, c: &CoordClaim) -> Result<(Coord, u128, u128)> {
        ensure!(
            field_of(c).is_err(),
            "claim {}: a device path searches coordinate '{}' of base {}",
            c.claim_id,
            c.coordinate,
            c.base
        );
        ensure!(
            c.base <= CPU_REFERENCE_MAX_BASE,
            "claim {}: base {} is too large for the CPU reference",
            c.claim_id,
            c.base
        );
        let (k0, k1, q0) = wire::parse_coordinate_id(&c.coordinate)?;
        field_in(&Coord::with_digits(c.base, k0, k1, q0)?, c)
    }

    fn search(
        &mut self,
        _c: &CoordClaim,
        coord: &Coord,
        v_start: u128,
        v_size: u128,
    ) -> Result<Searched> {
        let shape = Shape::for_coord(coord);
        let (outcome, _) = cpu::search_field::<u64>(coord, shape, v_start, v_size, 1)?;
        std::thread::sleep(self.pause);
        Ok(Searched {
            outcome,
            shape,
            join: json!({"path": "cpu"}),
            extra: json!({"device": "the CPU reference"}),
        })
    }
}

/// `HttpApi`, recording every submission handed to it and every claim it
/// answered with a field.
struct Recording {
    http: HttpApi,
    claims: Arc<Mutex<Vec<CoordClaim>>>,
    submitted: Arc<Mutex<Vec<Submission>>>,
}

impl Api for Recording {
    fn claim(&self) -> BoxFut<ClaimAnswer> {
        let (f, log) = (self.http.claim(), self.claims.clone());
        Box::pin(async move {
            let a = f.await?;
            if let ClaimAnswer::Field(c) = &a {
                log.lock().unwrap().push(c.clone());
            }
            Ok(a)
        })
    }

    fn submit(&self, s: Submission) -> BoxFut<Reply> {
        self.submitted.lock().unwrap().push(s.clone());
        self.http.submit(s)
    }
}

fn recording(api_base: &str, max_retries: u32) -> Recording {
    Recording {
        http: HttpApi::new(api_base, max_retries).unwrap(),
        claims: Arc::default(),
        submitted: Arc::default(),
    }
}

/// The variable `name`, or `None` (the test is then skipped).
fn var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// Whether a database URL names a server on this machine.
fn local_db(url: &str) -> bool {
    url.split_once('@')
        .map(|(_, rest)| rest.split(['/', ':']).next().unwrap_or(""))
        .is_some_and(|h| matches!(h, "127.0.0.1" | "localhost" | "[::1]"))
}

/// The local stack's database, or `None` (skipped).
fn database() -> Option<String> {
    let Some(db) = var("NICE_TEST_MIDOUT_DB") else {
        eprintln!("SKIPPED: NICE_TEST_MIDOUT_DB is not set");
        return None;
    };
    assert!(
        local_db(&db),
        "NICE_TEST_MIDOUT_DB must name a database on this machine"
    );
    Some(db)
}

/// Run `sql` with `psql` and return its rows, fields split on `|`.
fn psql(db: &str, sql: &str) -> Vec<Vec<String>> {
    let out = Command::new("psql")
        .args([db, "-X", "-q", "-At", "-v", "ON_ERROR_STOP=1", "-c", sql])
        .output()
        .expect("psql");
    assert!(
        out.status.success(),
        "psql: {sql}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| l.split('|').map(str::to_string).collect())
        .collect()
}

fn one(db: &str, sql: &str) -> String {
    let rows = psql(db, sql);
    assert_eq!(rows.len(), 1, "{sql}: {rows:?}");
    rows[0][0].clone()
}

/// The three bases, unsearched: no claim, no submission, no credit.
const BASES: [u32; 3] = [10, 12, 13];

fn reset(db: &str) {
    let bases = "(10, 12, 13)";
    psql(
        db,
        &format!(
            "BEGIN;
             DROP TRIGGER IF EXISTS midout_test_slow_claim ON midout_claims;
             DROP TRIGGER IF EXISTS midout_test_slow_submission ON midout_submissions;
             DROP FUNCTION IF EXISTS midout_test_slow();
             DELETE FROM midout_submissions;
             DELETE FROM midout_claims;
             UPDATE midout_fields SET check_level = 0, canon_submission_id = NULL, last_claim_time = NULL;
             UPDATE midout_chunks SET checked_niceonly = 0, checked_twice = 0, minimum_cl = 0;
             UPDATE bases SET checked_niceonly = 0, checked_detailed = 0, minimum_cl = 0 WHERE id IN {bases};
             DELETE FROM cache_search_daily_totals WHERE search_mode = 'midout';
             UPDATE midout_job_state SET last_submission_id = 0, last_reported_submission_id = 0;
             COMMIT;"
        ),
    );
    // the database holds the three bases and nothing else middle-out
    let per_base = psql(
        db,
        "SELECT base_id, coordinate, (SELECT COUNT(*) FROM midout_fields f WHERE f.base_id = b.base_id)
         FROM midout_bases b ORDER BY base_id",
    );
    assert_eq!(
        per_base,
        vec![
            vec!["10".to_string(), "midout:0,1,0".into(), "10".into()],
            vec!["12".to_string(), "midout:1,2,1".into(), "12".into()],
            vec!["13".to_string(), "midout:1,2,1".into(), "13".into()],
        ],
        "the database must hold bases 10, 12, 13 as scripts/insert_midout_fields.rs inserts them"
    );
}

fn num(s: &str) -> u128 {
    s.parse().unwrap_or_else(|_| panic!("not an integer: {s}"))
}

/// A field row: `(id, base, coordinate, v_start, v_size, n_count)`.
type FieldRow = (u64, u32, String, u128, u128, u128);

fn fields(db: &str) -> Vec<FieldRow> {
    psql(
        db,
        "SELECT id, base_id, coordinate, v_start, v_size, n_count FROM midout_fields ORDER BY id",
    )
    .into_iter()
    .map(|r| {
        (
            r[0].parse().unwrap(),
            r[1].parse().unwrap(),
            r[2].clone(),
            num(&r[3]),
            num(&r[4]),
            num(&r[5]),
        )
    })
    .collect()
}

// ------------------------------------------------------------- brute force

/// Base-`b` digits of `x`, least significant first (none for 0).
fn digits(mut x: u128, b: u128) -> Vec<u128> {
    let mut v = Vec::new();
    while x > 0 {
        v.push(x % b);
        x /= b;
    }
    v
}

/// What a field holds and what a search of it must report, by brute force.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct Expected {
    n_count: u128,
    survivors: u64,
    checked: u64,
    slices: u64,
    nice: Vec<u128>,
}

/// Every n of base `b`'s range `[start, end)` under coordinate
/// `(k0, k1, q0)` and the shape `(f0, k)`, sorted into the fields
/// `[v_start, v_start + v_size)` of `fs` by the coordinate's formula.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
fn brute_force(
    b: u128,
    (start, end): (u128, u128),
    (k0, k1, q0): (u32, u32, u32),
    (f0, k): (u32, u32),
    fs: &[(u128, u128)],
) -> Vec<Expected> {
    let pw = |e: u32| b.pow(e);
    let h0 = start / pw(k1);
    let hn = (end - 1) / pw(k1) - h0 + 1;
    let v_of = |n: u128| {
        let (h, key, low) = (n / pw(k1), (n % pw(k1)) / pw(k0), n % pw(k0));
        start + key * (hn * pw(k0)) + (h - h0) * pw(k0) + low
    };
    let m = b - 1;
    let target = (b * m / 2) % m;
    let root = |n: u128| {
        let r = n % m;
        (r * r + r * r * r) % m == target
    };
    // the digits of n² and n³ at positions >= k common to every n of the top's interval, from the top down
    // (a power whose length changes gives none); None if one repeats. Also the part at positions >= k + 2.
    let top = |n: u128| -> Option<(Vec<u128>, Vec<u128>)> {
        let p = n / pw(f0);
        let a = (p * pw(f0)).max(start);
        let c = (p * pw(f0) + pw(f0) - 1).min(end - 1);
        let (mut all, mut hi) = (Vec::new(), Vec::new());
        for e in [2, 3] {
            let (da, dc) = (digits(a.pow(e), b), digits(c.pow(e), b));
            if da.len() != dc.len() {
                continue;
            }
            for j in (k as usize..da.len()).rev() {
                if da[j] != dc[j] {
                    break;
                }
                if all.contains(&da[j]) {
                    return None;
                }
                all.push(da[j]);
                if j >= k as usize + 2 {
                    hi.push(da[j]);
                }
            }
        }
        Some((all, hi))
    };
    // the low k digits of r² and r³ (r = n mod b^k), all distinct
    let bottom = |n: u128| -> Option<Vec<u128>> {
        let r = n % pw(k);
        let mut seen = Vec::new();
        for x in [r * r, r * r * r] {
            let d = digits(x, b);
            for j in 0..k as usize {
                let dj = d.get(j).copied().unwrap_or(0);
                if seen.contains(&dj) {
                    return None;
                }
                seen.push(dj);
            }
        }
        Some(seen)
    };
    // the digits at positions 0..k + 2 of n² and n³ are distinct, and those at k, k + 1 miss the top's digits
    // at positions >= k + 2 (no prefilter while n² may have no digit at k + 1)
    let prefilter = |n: u128, hi: &[u128]| {
        if n < pw((k + 2).div_ceil(2)) {
            return true;
        }
        let mm = pw(k + 2);
        let r = n % mm;
        let mut seen = Vec::new();
        for x in [r * r % mm, r * r % mm * r % mm] {
            let d = digits(x, b);
            for j in 0..(k + 2) as usize {
                let dj = d.get(j).copied().unwrap_or(0);
                if seen.contains(&dj) || (j >= k as usize && hi.contains(&dj)) {
                    return false;
                }
                seen.push(dj);
            }
        }
        true
    };
    let nice = |n: u128| {
        let mut d = digits(n * n, b);
        d.extend(digits(n * n * n, b));
        let mut s = d.clone();
        s.sort_unstable();
        s.dedup();
        d.len() == usize::try_from(b).unwrap() && s.len() == d.len()
    };
    // a one-quantum field fixes digits [q0, k1); a slice fixes [f0, k − 1): the free digits [f0, q0) and
    // [k1, k − 1) make the field's slices
    let slices_per_quantum = pw(q0 - f0) * pw(k - 1 - k1);
    let quantum = hn * pw(q0);
    let mut out: Vec<Expected> = fs
        .iter()
        .map(|&(_, v_size)| Expected {
            slices: u64::try_from(v_size / quantum * slices_per_quantum).unwrap(),
            ..Default::default()
        })
        .collect();
    for n in start..end {
        let v = v_of(n);
        let i = fs
            .iter()
            .position(|&(s, z)| v >= s && v < s + z)
            .unwrap_or_else(|| panic!("n {n} (v {v}) in no field"));
        let e = &mut out[i];
        e.n_count += 1;
        if nice(n) {
            e.nice.push(n);
        }
        if !root(n) {
            continue;
        }
        let (Some((tm, hi)), Some(bm)) = (top(n), bottom(n)) else {
            continue;
        };
        if tm.iter().any(|d| bm.contains(d)) {
            continue;
        }
        e.survivors += 1;
        if prefilter(n, &hi) {
            e.checked += 1;
        }
    }
    out
}

/// The brute force of every field in the database, by field id.
fn expected_of(db: &str, rows: &[FieldRow]) -> BTreeMap<u64, Expected> {
    let mut by_id = BTreeMap::new();
    for b in BASES {
        let r = &psql(
            db,
            &format!("SELECT range_start, range_end FROM bases WHERE id = {b}"),
        )[0];
        let mine: Vec<&FieldRow> = rows.iter().filter(|f| f.1 == b).collect();
        let (k0, k1, q0) = wire::parse_coordinate_id(&mine[0].2).unwrap();
        let shape = (k0, k1 + 1);
        let fs: Vec<(u128, u128)> = mine.iter().map(|f| (f.3, f.4)).collect();
        let ex = brute_force(
            u128::from(b),
            (num(&r[0]), num(&r[1])),
            (k0, k1, q0),
            shape,
            &fs,
        );
        for (f, e) in mine.iter().zip(ex) {
            assert_eq!(e.n_count, f.5, "field {}: n_count", f.0);
            by_id.insert(f.0, e);
        }
    }
    by_id
}

/// The field of a submission or claim, by its value.
fn field_id(rows: &[FieldRow], base: u32, v_start: u128) -> u64 {
    rows.iter()
        .find(|f| f.1 == base && f.3 == v_start)
        .map_or_else(|| panic!("no field of base {base} at {v_start}"), |f| f.0)
}

/// The database after a whole search: every field at level 1 with one
/// canon, a submission of that field equal to the brute force; one accepted
/// submission per claim; the nice numbers where they are read from (the
/// submissions whose `numbers` are not empty).
fn check_searched(db: &str, rows: &[FieldRow], want: &BTreeMap<u64, Expected>) {
    let canons = psql(
        db,
        "SELECT f.id, f.check_level, s.field_id, s.numbers, s.shape, s.survivors, s.checked, s.slices,
                s.matches_canon IS NULL, s.disqualified
         FROM midout_fields f LEFT JOIN midout_submissions s ON s.id = f.canon_submission_id ORDER BY f.id",
    );
    assert_eq!(canons.len(), rows.len());
    for r in &canons {
        let id: u64 = r[0].parse().unwrap();
        let e = &want[&id];
        assert_eq!(r[1], "1", "field {id}: level");
        assert_eq!(
            r[2], r[0],
            "field {id}: its canon is a submission of another field"
        );
        let nice: Vec<String> = e.nice.iter().map(|n| format!("\"{n}\"")).collect();
        assert_eq!(
            r[3],
            format!("[{}]", nice.join(", ")),
            "field {id}: numbers"
        );
        assert_eq!(
            (r[5].as_str(), r[6].as_str(), r[7].as_str()),
            (
                e.survivors.to_string().as_str(),
                e.checked.to_string().as_str(),
                e.slices.to_string().as_str()
            ),
            "field {id}: counters against brute force"
        );
        assert_eq!((r[8].as_str(), r[9].as_str()), ("t", "f"), "field {id}");
    }
    // a field has one canon, a claim one accepted submission at most
    assert_eq!(
        one(
            db,
            "SELECT COUNT(*) FROM midout_submissions WHERE matches_canon IS NULL"
        ),
        rows.len().to_string()
    );
    assert_eq!(
        one(
            db,
            "SELECT COUNT(*) FROM (SELECT claim_id FROM midout_submissions GROUP BY claim_id HAVING COUNT(*) > 1) x"
        ),
        "0"
    );
    // the nice numbers are read from midout_submissions where numbers <> '[]': exactly 69, in base 10's
    // field of last digit 9 (v_start 101), recorded once
    let found = psql(
        db,
        "SELECT f.base_id, f.v_start, s.numbers FROM midout_submissions s JOIN midout_fields f ON f.id = s.field_id
         WHERE s.numbers <> '[]' ORDER BY s.id",
    );
    assert_eq!(
        found,
        vec![vec!["10".to_string(), "101".into(), "[\"69\"]".into()]]
    );
}

/// The progress the jobs write: each chunk's `checked_niceonly` and
/// `checked_twice` are the `n_count` of its fields at level >= 1 and >= 2,
/// `minimum_cl` their lowest level; each base's `checked_niceonly` the sum
/// of its chunks', `minimum_cl` their lowest, `checked_detailed` 0; the
/// credit stays behind the margin of 10,000 submissions.
fn check_progress(db: &str) {
    let chunks = psql(
        db,
        "SELECT c.id, c.checked_niceonly, c.checked_twice, c.minimum_cl,
                (SELECT SUM(n_count) FILTER (WHERE check_level >= 1) FROM midout_fields f WHERE f.chunk_id = c.id),
                (SELECT COALESCE(SUM(n_count) FILTER (WHERE check_level >= 2), 0) FROM midout_fields f WHERE f.chunk_id = c.id),
                (SELECT MIN(check_level) FROM midout_fields f WHERE f.chunk_id = c.id),
                c.range_size
         FROM midout_chunks c ORDER BY c.id",
    );
    assert_eq!(chunks.len(), 35);
    for c in &chunks {
        assert_eq!(
            (&c[1], &c[2], &c[3]),
            (&c[4], &c[5], &c[6]),
            "chunk {}: (checked_niceonly, checked_twice, minimum_cl) against its fields",
            c[0]
        );
        assert_eq!(
            (&c[1], c[3].as_str()),
            (&c[7], "1"),
            "chunk {}: searched once",
            c[0]
        );
    }
    let bases = psql(
        db,
        "SELECT id, checked_niceonly, checked_detailed, minimum_cl, range_size,
                (SELECT SUM(checked_niceonly) FROM midout_chunks c WHERE c.base_id = b.id),
                (SELECT MIN(minimum_cl) FROM midout_chunks c WHERE c.base_id = b.id),
                numbers
         FROM bases b ORDER BY id",
    );
    assert_eq!(bases.len(), 3);
    for r in &bases {
        assert_eq!(
            (&r[1], r[2].as_str(), &r[3]),
            (&r[5], "0", &r[6]),
            "base {}",
            r[0]
        );
        assert_eq!((&r[1], r[3].as_str()), (&r[4], "1"), "base {}", r[0]);
        // the n-range modes' notable numbers are not fed by middle-out results
        assert_eq!(r[7], "[]", "base {}", r[0]);
    }
    // 35 submissions are inside the 10,000-id margin: no credit yet, the cursor stays at 0
    assert_eq!(
        one(
            db,
            "SELECT COUNT(*) FROM cache_search_daily_totals WHERE search_mode = 'midout'"
        ),
        "0"
    );
    assert_eq!(
        one(db, "SELECT last_submission_id FROM midout_job_state"),
        "0"
    );
}

fn run_jobs(db: &str, full: bool) {
    let jobs = var("NICE_TEST_MIDOUT_JOBS").expect("NICE_TEST_MIDOUT_JOBS");
    let mut cmd = Command::new(&jobs);
    if full {
        cmd.arg("--full");
    }
    let out = cmd
        .env("DATABASE_URL", db)
        .output()
        .expect("the jobs binary");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    eprintln!(
        "--- nice_jobs{}:\n{text}",
        if full { " --full" } else { "" }
    );
    assert!(out.status.success(), "the jobs failed: {text}");
    assert!(
        text.contains("Skipped middle-out bases: [10, 12, 13]"),
        "{text}"
    );
}

fn quiet_logger() {
    let _ = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .is_test(true)
        .try_init();
}

/// Every field of bases 10, 12 and 13 claimed, searched with the CPU
/// reference and submitted by the mode's loop over HTTP; then the jobs.
#[test]
fn every_field_of_three_small_bases_through_the_local_api() {
    let Some(db) = database() else { return };
    let Some(api_base) = var("NICE_TEST_MIDOUT_API") else {
        eprintln!("SKIPPED: NICE_TEST_MIDOUT_API is not set");
        return;
    };
    assert!(
        is_loopback_base(&api_base),
        "NICE_TEST_MIDOUT_API must be on this machine"
    );
    quiet_logger();
    reset(&db);
    let rows = fields(&db);
    let want = expected_of(&db, &rows);
    // the brute force itself: base 10's only nice number is 69, base 12 has none
    let nice: Vec<(u32, u128)> = rows
        .iter()
        .flat_map(|f| want[&f.0].nice.iter().map(move |&n| (f.1, n)))
        .collect();
    assert_eq!(nice, vec![(10, 69)]);

    let rt = runtime();
    let api = recording(&api_base, 10);
    let mut s = CpuReference {
        pause: Duration::ZERO,
    };
    let sum = run_loop(rt.handle(), &api, &mut s, &cfg(true), &ok).unwrap();
    assert_eq!(sum.searched, 35);
    assert_eq!(sum.replies, vec![ReplyStatus::Canon; 35]);
    // handed out in the order of the claim (base, id); each submission reported the brute force's counts
    let subs = api.submitted.lock().unwrap().clone();
    let order: Vec<u64> = subs
        .iter()
        .map(|x| field_id(&rows, x.field.base, x.field.v_start))
        .collect();
    assert_eq!(order, (1..=35).collect::<Vec<_>>());
    for x in &subs {
        let id = field_id(&rows, x.field.base, x.field.v_start);
        let e = &want[&id];
        assert_eq!(
            (
                x.survivors,
                x.checked,
                x.slices,
                &x.nice_numbers,
                x.field.range_size
            ),
            (e.survivors, e.checked, e.slices, &e.nice, e.n_count),
            "field {id}: the submission against brute force"
        );
    }
    let with_69: Vec<&Submission> = subs.iter().filter(|x| !x.nice_numbers.is_empty()).collect();
    assert_eq!(with_69.len(), 1);
    assert_eq!(
        (with_69[0].field.base, with_69[0].nice_numbers.clone()),
        (10, vec![69])
    );
    // base 12: nothing found, and nothing passes the predicate either
    assert!(
        subs.iter()
            .filter(|x| x.field.base == 12)
            .all(|x| x.nice_numbers.is_empty())
    );
    check_searched(&db, &rows, &want);
    assert_eq!(one(&db, "SELECT COUNT(*) FROM midout_claims"), "35");
    // nothing left: a run without --repeat says so and ends
    let again = run_loop(rt.handle(), &api, &mut s, &cfg(false), &ok).unwrap();
    assert_eq!(again, Summary::default());

    run_jobs(&db, false);
    check_progress(&db);
    run_jobs(&db, true);
    check_progress(&db);
    let survivors: u64 = want.values().map(|e| e.survivors).sum();
    eprintln!(
        "35 fields, {survivors} survivors, {} checked; base 10's 69 recorded",
        want.values().map(|e| e.checked).sum::<u64>()
    );
}

/// The time of day (UTC, seconds since midnight) for the restart test's log.
fn stamp() -> String {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    let s = t.as_secs() % 86_400;
    format!(
        "{:02}:{:02}:{:02}.{:03} UTC",
        s / 3600,
        s / 60 % 60,
        s % 60,
        t.subsec_millis()
    )
}

/// An API on `port` over the database `db`, started from `bin`; its PID is
/// logged. Killed by that PID on drop.
struct LocalApi {
    child: std::process::Child,
}

impl LocalApi {
    fn start(bin: &str, db: &str, port: &str, log: &std::path::Path) -> Self {
        let out = || {
            std::fs::File::options()
                .append(true)
                .create(true)
                .open(log)
                .unwrap()
        };
        let child = Command::new(bin)
            .env("DATABASE_URL", db)
            .env("ROCKET_ADDRESS", "127.0.0.1")
            .env("ROCKET_PORT", port)
            // a killed instance's connections close with it, but two instances overlap for a moment
            .env("DATABASE_POOL_SIZE", "10")
            .stdout(out())
            .stderr(out())
            .spawn()
            .expect("the API binary");
        eprintln!("{}: API started, PID {}", stamp(), child.id());
        // killed on drop, also if it never comes up
        let me = Self { child };
        // up when its port takes a connection (nothing is claimed by that)
        let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        for _ in 0..600 {
            if std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(100)).is_ok() {
                eprintln!("{}: API listening", stamp());
                return me;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        panic!("the API did not start on {addr} (log {})", log.display());
    }

    /// SIGKILL, by the recorded PID.
    fn kill(mut self) {
        let pid = self.child.id();
        self.child.kill().unwrap();
        let _ = self.child.wait();
        eprintln!("{}: API killed (SIGKILL), PID {pid}", stamp());
    }
}

impl Drop for LocalApi {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The API killed (SIGKILL, by its PID) and started again, twice, while the
/// loop runs under `--repeat` with fields that take 0.3 s each, and the
/// commit of every claim and submission made to last a second (a deferred
/// trigger sleeps), so that a kill lands inside one: the database finishes
/// that commit after the API is gone, and the reply is lost. The claims and
/// submissions caught by the outage are retried on the usual ladder (a lost
/// submission comes back `already_recorded`); every field ends with exactly
/// one canon equal to the brute force. A field whose claim was recorded but
/// whose reply the kill lost is held until its claim ages; it is then
/// handed out again (aged here by moving its claim time back two hours) and
/// searched.
#[test]
fn the_api_killed_and_restarted_mid_run() {
    let Some(db) = database() else { return };
    let (Some(bin), Some(port)) = (
        var("NICE_TEST_MIDOUT_API_BIN"),
        var("NICE_TEST_MIDOUT_API_PORT"),
    ) else {
        eprintln!("SKIPPED: NICE_TEST_MIDOUT_API_BIN or NICE_TEST_MIDOUT_API_PORT is not set");
        return;
    };
    quiet_logger();
    reset(&db);
    let rows = fields(&db);
    let want = expected_of(&db, &rows);
    psql(
        &db,
        "CREATE FUNCTION midout_test_slow() RETURNS trigger LANGUAGE plpgsql AS
           'BEGIN PERFORM pg_sleep(1); RETURN NEW; END';
         CREATE CONSTRAINT TRIGGER midout_test_slow_claim AFTER INSERT ON midout_claims
           DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION midout_test_slow();
         CREATE CONSTRAINT TRIGGER midout_test_slow_submission AFTER INSERT ON midout_submissions
           DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION midout_test_slow();",
    );
    let log = std::env::temp_dir().join(format!("nice-midout-restart-{}.log", std::process::id()));
    let base = format!("http://127.0.0.1:{port}");
    let mut server = LocalApi::start(&bin, &db, &port, &log);
    let api = recording(&base, 10);
    let (claims, submitted) = (api.claims.clone(), api.submitted.clone());
    let runner = std::thread::spawn(move || {
        let rt = runtime();
        let mut s = CpuReference {
            pause: Duration::from_millis(300),
        };
        let r = run_loop(rt.handle(), &api, &mut s, &cfg(true), &ok);
        eprintln!("{}: the loop ended", stamp());
        r
    });
    for (up, down) in [(2_500, 5_000), (4_000, 3_000)] {
        std::thread::sleep(Duration::from_millis(up));
        server.kill();
        std::thread::sleep(Duration::from_millis(down));
        server = LocalApi::start(&bin, &db, &port, &log);
    }
    let sum = runner
        .join()
        .unwrap()
        .expect("the loop rode out both outages");
    eprintln!(
        "first run: {} searched, replies {:?}",
        sum.searched, sum.replies
    );
    assert!(
        sum.replies
            .iter()
            .all(|r| matches!(r, ReplyStatus::Canon | ReplyStatus::AlreadyRecorded))
    );
    // claims recorded whose reply was lost: held, unsearched, until they age
    let held = psql(
        &db,
        "SELECT id FROM midout_fields WHERE check_level = 0 AND last_claim_time IS NOT NULL ORDER BY id",
    );
    let never = one(
        &db,
        "SELECT COUNT(*) FROM midout_fields WHERE check_level = 0 AND last_claim_time IS NULL",
    );
    eprintln!("after the first run: fields held by a lost claim {held:?}, never claimed {never}");
    psql(
        &db,
        "DROP TRIGGER midout_test_slow_claim ON midout_claims;
         DROP TRIGGER midout_test_slow_submission ON midout_submissions;
         DROP FUNCTION midout_test_slow();",
    );
    assert_eq!(never, "0", "a field was never handed out");
    psql(
        &db,
        "BEGIN;
         UPDATE midout_claims SET claim_time = claim_time - INTERVAL '2 hours'
          WHERE field_id IN (SELECT id FROM midout_fields WHERE check_level = 0);
         UPDATE midout_fields SET last_claim_time = last_claim_time - INTERVAL '2 hours' WHERE check_level = 0;
         COMMIT;",
    );
    let rt = runtime();
    let api = recording(&base, 10);
    let mut s = CpuReference {
        pause: Duration::ZERO,
    };
    let second = run_loop(rt.handle(), &api, &mut s, &cfg(true), &ok).unwrap();
    assert_eq!(usize::try_from(second.searched).unwrap(), held.len());
    assert_eq!(second.replies, vec![ReplyStatus::Canon; held.len()]);
    check_searched(&db, &rows, &want);
    // every claim the client was answered was searched and submitted; every claim without a submission is
    // one whose reply was lost (its field searched under a later claim)
    let answered: Vec<u128> = claims.lock().unwrap().iter().map(|c| c.claim_id).collect();
    let sent: Vec<u128> = submitted
        .lock()
        .unwrap()
        .iter()
        .map(|x| x.claim_id)
        .collect();
    let mut sent_sorted = sent.clone();
    sent_sorted.sort_unstable();
    sent_sorted.dedup();
    assert_eq!(
        sent_sorted.len(),
        sent.len(),
        "a claim submitted twice by the loop"
    );
    assert_eq!(
        answered.len(),
        sent.len(),
        "a claim answered but not searched"
    );
    let orphans = psql(
        &db,
        "SELECT c.id, c.field_id FROM midout_claims c LEFT JOIN midout_submissions s ON s.claim_id = c.id
         WHERE s.id IS NULL ORDER BY c.id",
    );
    eprintln!("claims without a submission (replies lost to the kills): {orphans:?}");
    assert_eq!(orphans.len(), held.len());
    for o in &orphans {
        assert!(held.iter().any(|h| h[0] == o[1]), "claim {o:?}");
    }
    drop(server);
}

/// The brute force above against the CPU reference on every field of two
/// larger bases, where the counts are not mostly zero (no API needed): a
/// check of the brute force itself.
#[test]
fn the_brute_force_equals_the_cpu_reference_on_bases_20_and_24() {
    for (b, (k0, k1, q0)) in [(20u32, (2, 3, 2)), (24, (1, 3, 2))] {
        let coord = Coord::with_digits(b, k0, k1, q0).unwrap();
        let q = coord.quantum();
        let nq = (coord.v_end() - coord.start()) / q;
        let fs: Vec<(u128, u128)> = (0..nq).map(|t| (coord.start() + t * q, q)).collect();
        let shape = Shape::for_coord(&coord);
        let ex = brute_force(
            u128::from(b),
            (coord.start(), coord.end()),
            (k0, k1, q0),
            (shape.f0, shape.k),
            &fs,
        );
        let (mut surv, mut nonzero) = (0, 0);
        for (&(v, z), e) in fs.iter().zip(&ex) {
            let (o, _) = cpu::search_field::<u64>(&coord, shape, v, z, 1).unwrap();
            assert_eq!(
                (
                    o.survivors,
                    o.checked,
                    o.slices,
                    &o.nice,
                    coord.n_count(v, z).unwrap()
                ),
                (e.survivors, e.checked, e.slices, &e.nice, e.n_count),
                "base {b} field at {v}"
            );
            surv += e.survivors;
            nonzero += u64::from(e.survivors > 0);
        }
        eprintln!("base {b}: {nq} fields, {surv} survivors in {nonzero} of them");
        assert!(surv > 100, "base {b}: too few survivors to check anything");
    }
}
