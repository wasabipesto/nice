//! Integration tests for the middle-out claim and insert queries against a
//! real `PostgreSQL`.
//!
//! Skipped unless `NICE_TEST_DATABASE_URL` is set. That is deliberately *not*
//! `DATABASE_URL`: every test here truncates the tables. Point it at a scratch
//! database with `schema/schema.sql` loaded (see `claim_queries.rs`). The
//! tests share one `#[test]` entry point so that they run serially against a
//! database they fully own.
//!
//! The submit path is tested through the endpoint, in the API crate
//! (`api/src/midout.rs`).
//!
//! Requires `--features database`; without it this file compiles to nothing.

#![cfg(feature = "database")]

use chrono::{DateTime, TimeDelta, Utc};
use diesel::pg::PgConnection;
use diesel::prelude::*;
use diesel::sql_query;
use nice_common::base_range::get_base_range_u128;
use nice_common::db_util::midout::{
    MidoutFieldRecord, insert_midout_base, insert_midout_chunk, insert_midout_fields,
    try_claim_midout_field,
};
use nice_common::midout::coord::Coord;
use std::sync::Barrier;

const B64: &str = "midout:4,8,5";

fn claim_cutoff() -> DateTime<Utc> {
    Utc::now() - TimeDelta::hours(1)
}

fn claim(conn: &mut PgConnection) -> Option<MidoutFieldRecord> {
    try_claim_midout_field(conn, claim_cutoff(), "test")
        .expect("claim should execute")
        .map(|(c, f)| {
            assert_eq!(c.field_id, f.field_id);
            assert!(
                c.claim_id >= 1_000_000_000_000_000,
                "claim id {}",
                c.claim_id
            );
            f
        })
}

#[derive(QueryableByName)]
struct Count {
    #[diesel(sql_type = diesel::sql_types::BigInt)]
    n: i64,
}

fn count(conn: &mut PgConnection, sql: &str) -> i64 {
    sql_query(sql).get_result::<Count>(conn).expect(sql).n
}

/// Empty every table, and give `bases` rows for 64 and 65.
fn reset(conn: &mut PgConnection) {
    sql_query("TRUNCATE fields, chunks, bases RESTART IDENTITY CASCADE")
        .execute(conn)
        .expect("truncate");
    for b in [64u32, 65] {
        let r = get_base_range_u128(b).unwrap().unwrap();
        sql_query(format!(
            "INSERT INTO bases (id, range_start, range_end, range_size) VALUES ({b}, {}, {}, {})",
            r.first(),
            r.end(),
            r.end() - r.first()
        ))
        .execute(conn)
        .expect("insert base");
    }
}

/// Make `b` a middle-out base with its default coordinate and one chunk;
/// the chunk id.
fn midout_base(conn: &mut PgConnection, b: u32) -> u32 {
    let c = Coord::for_base(b).unwrap();
    let id = format!("midout:{},{},{}", c.k0(), c.k1(), c.q0());
    insert_midout_base(conn, b, &id).unwrap();
    insert_midout_chunk(conn, b, c.start(), c.v_end(), c.end() - c.start()).unwrap()
}

/// One-quantum fields `ts` of base `b`, as `(v_start, v_size)`.
fn quanta(b: u32, ts: impl IntoIterator<Item = u128>) -> Vec<(u128, u128)> {
    let c = Coord::for_base(b).unwrap();
    let q = c.quantum();
    ts.into_iter().map(|t| (c.start() + t * q, q)).collect()
}

/// Claims come in `(base_id, id)` order: every base-64 field before any of
/// base 65, though base 65's were inserted first (lower ids). Each claim's
/// field is what was inserted, `n_count` from the coordinate.
fn claim_order(conn: &mut PgConnection) {
    reset(conn);
    let c65 = midout_base(conn, 65);
    let c64 = midout_base(conn, 64);
    insert_midout_fields(conn, 65, c65, &quanta(65, [0, 1, 2])).unwrap();
    insert_midout_fields(conn, 64, c64, &quanta(64, [5, 3, 4])).unwrap();
    let got: Vec<(u32, u128)> = std::iter::from_fn(|| claim(conn))
        .map(|f| (f.base, f.field_id))
        .collect();
    assert_eq!(
        got,
        vec![(64, 4), (64, 5), (64, 6), (65, 1), (65, 2), (65, 3)]
    );

    let coord65 = Coord::for_base(65).unwrap();
    let f = nice_common::db_util::midout::get_midout_field_by_id(conn, 1).unwrap();
    assert_eq!(f.coordinate, "midout:4,8,5");
    assert_eq!(f.n_count, coord65.n_count(f.v_start, f.v_size).unwrap());
    assert!(f.n_count < f.v_size, "base 65's first field is padded");
    let f = nice_common::db_util::midout::get_midout_field_by_id(conn, 4).unwrap();
    assert_eq!((f.n_count, f.v_size), (1 << 57, 1 << 57));
    // inserted sorted by v_start: id 4 is quantum 3
    assert_eq!(f.v_start, (1u128 << 75) + 3 * (1 << 57));
    let claim = f.claim(7);
    assert_eq!(
        (claim.range_start, claim.range_end, claim.range_size),
        (f.v_start, f.v_start + f.v_size, f.n_count)
    );
}

/// 8 threads × 100 claims, each on its own connection, never share a field.
fn concurrent_claims_never_share(url: &str, conn: &mut PgConnection) {
    const THREADS: usize = 8;
    const PER_THREAD: usize = 100;
    reset(conn);
    let chunk = midout_base(conn, 64);
    insert_midout_fields(conn, 64, chunk, &quanta(64, 0..1000)).unwrap();
    let barrier = Barrier::new(THREADS);
    let mut seen: Vec<u128> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                s.spawn(|| {
                    let mut c = PgConnection::establish(url).expect("connect");
                    barrier.wait();
                    (0..PER_THREAD)
                        .map(|_| claim(&mut c).expect("a field").field_id)
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    seen.sort_unstable();
    let total = seen.len();
    seen.dedup();
    assert_eq!(total, THREADS * PER_THREAD);
    assert_eq!(seen.len(), total, "a field was handed out twice");
    // The lowest 800 ids, as the order says, and one claim row per claim.
    assert_eq!(seen, (1..=800).collect::<Vec<u128>>());
    assert_eq!(
        count(
            conn,
            "SELECT COUNT(DISTINCT field_id) AS n FROM midout_claims"
        ),
        800
    );
    assert_eq!(count(conn, "SELECT COUNT(*) AS n FROM midout_claims"), 800);
}

/// Aged claims are freed and handed out again in order; live ones are held;
/// a searched field is never handed out, whatever its claim's age.
fn aged_claims_freed(conn: &mut PgConnection) {
    reset(conn);
    let chunk = midout_base(conn, 64);
    insert_midout_fields(conn, 64, chunk, &quanta(64, 0..10)).unwrap();
    for want in 1..=10 {
        assert_eq!(claim(conn).unwrap().field_id, want);
    }
    assert_eq!(claim(conn), None, "every field is held");
    sql_query(
        "UPDATE midout_fields SET last_claim_time = NOW() - INTERVAL '61 minutes' WHERE id IN (7, 3, 9)",
    )
    .execute(conn)
    .unwrap();
    sql_query(
        "UPDATE midout_fields SET check_level = 1, last_claim_time = NOW() - INTERVAL '2 hours' WHERE id = 9",
    )
    .execute(conn)
    .unwrap();
    sql_query(
        "UPDATE midout_fields SET last_claim_time = NOW() - INTERVAL '59 minutes' WHERE id = 5",
    )
    .execute(conn)
    .unwrap();
    assert_eq!(claim(conn).unwrap().field_id, 3);
    assert_eq!(claim(conn).unwrap().field_id, 7);
    assert_eq!(claim(conn), None, "5 is still live, 9 is searched");
    assert_eq!(count(conn, "SELECT COUNT(*) AS n FROM midout_claims"), 12);
}

#[derive(QueryableByName)]
struct Plan {
    #[diesel(sql_type = diesel::sql_types::Text)]
    plan: String,
}

/// The executed plan of the claim's statement (prepared, generic plan, as
/// the API's bound statement runs), rolled back. On a connection of its own,
/// so that the prepared statement goes with it.
fn claim_plan(url: &str) -> serde_json::Value {
    let mut conn = PgConnection::establish(url).expect("connect");
    let mut out = None;
    let _ = conn.transaction::<(), diesel::result::Error, _>(|c| {
        sql_query("SET LOCAL plan_cache_mode = force_generic_plan").execute(c)?;
        sql_query(
            "PREPARE midout_claim(timestamptz) AS
             WITH c AS (
                 SELECT id FROM midout_fields
                 WHERE check_level = 0 AND (last_claim_time IS NULL OR last_claim_time <= $1)
                 ORDER BY base_id, id
                 FOR NO KEY UPDATE SKIP LOCKED
                 LIMIT 1
             )
             UPDATE midout_fields f SET last_claim_time = NOW()
             FROM c WHERE f.id = c.id
             RETURNING f.*",
        )
        .execute(c)?;
        sql_query(
            "CREATE FUNCTION pg_temp.claim_plan() RETURNS text AS $$
             DECLARE r text;
             BEGIN
                 EXECUTE 'EXPLAIN (ANALYZE, FORMAT JSON) EXECUTE midout_claim(NOW() - INTERVAL ''1 hour'')' INTO r;
                 RETURN r;
             END $$ LANGUAGE plpgsql",
        )
        .execute(c)?;
        let p: Plan = sql_query("SELECT pg_temp.claim_plan() AS plan").get_result(c)?;
        out = Some(p.plan);
        Err(diesel::result::Error::RollbackTransaction)
    });
    serde_json::from_str(&out.expect("a plan")).unwrap()
}

/// Every plan node, depth first.
fn nodes(v: &serde_json::Value, out: &mut Vec<serde_json::Value>) {
    if let Some(p) = v.get("Plan") {
        nodes(p, out);
    }
    if v.get("Node Type").is_some() {
        out.push(v.clone());
    }
    if let Some(ps) = v.get("Plans").and_then(|p| p.as_array()) {
        for p in ps {
            nodes(p, out);
        }
    }
    if let Some(a) = v.as_array() {
        for x in a {
            nodes(x, out);
        }
    }
}

/// The claim reads `idx_midout_fields_cl0` in order and passes only the live
/// claims at its front: with 15,000 searched fields below them (outside the
/// partial index) and 500 live claims, the walk filters exactly those 500,
/// and with every unsearched field held it filters exactly the held ones
/// and answers none.
fn bounded_scan(url: &str, conn: &mut PgConnection) {
    reset(conn);
    let chunk = midout_base(conn, 64);
    insert_midout_fields(conn, 64, chunk, &quanta(64, 0..20_000)).unwrap();
    sql_query("UPDATE midout_fields SET check_level = 1 WHERE id <= 15000")
        .execute(conn)
        .unwrap();
    sql_query("UPDATE midout_fields SET last_claim_time = NOW() WHERE id > 15000 AND id <= 15500")
        .execute(conn)
        .unwrap();
    sql_query("ANALYZE midout_fields").execute(conn).unwrap();

    let index_node = |plan: &serde_json::Value| {
        let mut all = Vec::new();
        nodes(plan, &mut all);
        assert!(
            !all.iter()
                .any(|n| n["Node Type"] == "Seq Scan" && n["Relation Name"] == "midout_fields"),
            "a sequential scan of midout_fields: {plan}"
        );
        all.into_iter()
            .find(|n| n["Index Name"] == "idx_midout_fields_cl0")
            .unwrap_or_else(|| panic!("the claim does not read idx_midout_fields_cl0: {plan}"))
    };

    let plan = claim_plan(url);
    let scan = index_node(&plan);
    assert_eq!(scan["Rows Removed by Filter"], 500, "{scan}");
    assert_eq!(scan["Actual Rows"], 1, "{scan}");
    assert_eq!(claim(conn).unwrap().field_id, 15_501);

    sql_query("UPDATE midout_fields SET last_claim_time = NOW() WHERE check_level = 0")
        .execute(conn)
        .unwrap();
    let plan = claim_plan(url);
    let scan = index_node(&plan);
    assert_eq!(scan["Rows Removed by Filter"], 5_000, "{scan}");
    assert_eq!(scan["Actual Rows"], 0, "{scan}");
    assert_eq!(claim(conn), None);
}

/// Overlapping fields are refused, against the base's fields and within one
/// list; a refused list writes nothing; fields that are not whole quanta of
/// the coordinate are refused; adjacent fields are accepted. The database
/// itself refuses a second field at the same `v_start`.
fn overlapping_inserts_refused(conn: &mut PgConnection) {
    reset(conn);
    let chunk = midout_base(conn, 64);
    let c = Coord::for_base(64).unwrap();
    let q = c.quantum();
    let at = |t: u128| c.start() + t * q;
    insert_midout_fields(conn, 64, chunk, &quanta(64, [0, 1, 2, 10, 20])).unwrap();
    let fields = |conn: &mut PgConnection| count(conn, "SELECT COUNT(*) AS n FROM midout_fields");

    for (what, list) in [
        ("the same field", vec![(at(1), q)]),
        ("a field reaching into the next", vec![(at(9), 2 * q)]),
        ("a field starting inside another", vec![(at(10), 2 * q)]),
        ("a field covering two", vec![(at(0), 3 * q)]),
        ("a field before one, reaching in", vec![(at(19), 3 * q)]),
        ("a good field with a bad one", vec![(at(5), q), (at(2), q)]),
        (
            "two that overlap each other",
            vec![(at(30), 2 * q), (at(31), q)],
        ),
        ("not whole quanta", vec![(at(40) + 1, q)]),
        ("half a quantum", vec![(at(41), q / 2)]),
        ("outside the coordinate", vec![(c.v_end(), q)]),
    ] {
        let e = insert_midout_fields(conn, 64, chunk, &list);
        assert!(e.is_err(), "{what} was accepted");
        assert_eq!(fields(conn), 5, "{what}: a refused list wrote rows");
    }
    insert_midout_fields(
        conn,
        64,
        chunk,
        &[(at(3), q), (at(4), 6 * q), (at(11), 9 * q)],
    )
    .expect("adjacent fields");
    assert_eq!(fields(conn), 8);

    let dup = sql_query(format!(
        "INSERT INTO midout_fields (base_id, coordinate, chunk_id, v_start, v_size, n_count)
         VALUES (64, '{B64}', {chunk}, {}, {q}, {q})",
        at(1)
    ))
    .execute(conn);
    assert!(
        dup.is_err(),
        "UNIQUE (base_id, v_start) refuses a duplicate"
    );

    // A chunk of another base, and a base that is not a middle-out base.
    let c65 = midout_base(conn, 65);
    assert!(insert_midout_fields(conn, 64, c65, &quanta(64, [50])).is_err());
    sql_query("DELETE FROM midout_chunks WHERE base_id = 65")
        .execute(conn)
        .unwrap();
    sql_query("DELETE FROM midout_bases WHERE base_id = 65")
        .execute(conn)
        .unwrap();
    assert!(insert_midout_fields(conn, 65, chunk, &quanta(65, [0])).is_err());
}

/// The coordinate of a base with fields cannot change (the composite foreign
/// key); a base without fields can.
fn coordinate_change_refused(conn: &mut PgConnection) {
    reset(conn);
    let chunk = midout_base(conn, 64);
    midout_base(conn, 65);
    insert_midout_fields(conn, 64, chunk, &quanta(64, [0])).unwrap();
    let change = |conn: &mut PgConnection, b: u32| {
        sql_query(format!(
            "UPDATE midout_bases SET coordinate = 'midout:4,9,6' WHERE base_id = {b}"
        ))
        .execute(conn)
    };
    assert!(change(conn, 64).is_err(), "base 64 has a field");
    assert_eq!(
        count(
            conn,
            "SELECT COUNT(*) AS n FROM midout_bases WHERE coordinate = 'midout:4,8,5'"
        ),
        2
    );
    assert_eq!(change(conn, 65).expect("base 65 has no field"), 1);
}

#[test]
fn midout_queries_against_postgres() {
    let Ok(url) = std::env::var("NICE_TEST_DATABASE_URL") else {
        eprintln!("skipping: NICE_TEST_DATABASE_URL is not set");
        return;
    };
    let mut conn = PgConnection::establish(&url).expect("connect to the test database");

    claim_order(&mut conn);
    concurrent_claims_never_share(&url, &mut conn);
    aged_claims_freed(&mut conn);
    bounded_scan(&url, &mut conn);
    overlapping_inserts_refused(&mut conn);
    coordinate_change_refused(&mut conn);
}
