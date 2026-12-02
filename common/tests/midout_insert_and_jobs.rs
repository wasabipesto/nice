//! Integration tests for a middle-out base's insertion (the core of
//! `scripts/insert_midout_fields.rs`) and the jobs' middle-out functions
//! (`db_util::midout_jobs`) against a real `PostgreSQL`. The jobs binary
//! itself is run by `jobs/tests/midout_pass.rs`.
//!
//! Skipped unless `NICE_TEST_DATABASE_URL` is set. That is deliberately *not*
//! `DATABASE_URL`: every test here truncates the tables. Point it at a
//! scratch database with `schema/schema.sql` loaded (see `claim_queries.rs`).
//! The steps share one `#[test]` entry point so that they run serially.
//!
//! Requires `--features database`; without it this file compiles to nothing.

#![cfg(feature = "database")]

use diesel::connection::SimpleConnection;
use diesel::pg::PgConnection;
use diesel::prelude::*;
use diesel::sql_query;
use nice_common::db_util::cache::rebuild_search_totals;
use nice_common::db_util::midout::insert_midout_base_rows;
use nice_common::db_util::midout_jobs::{
    IncompleteChunk, MidoutTotals, NewMidoutFindings, all_midout_chunks,
    chunks_with_new_midout_submissions, chunks_without_fields, midout_findings_watermark,
    midout_tables_present, midout_totals, recompute_midout_chunks, report_new_midout_findings,
    update_midout_totals,
};
use nice_common::midout::coord::{Coord, pow};

#[derive(QueryableByName)]
struct Text {
    #[diesel(sql_type = diesel::sql_types::Text)]
    t: String,
}

#[derive(QueryableByName)]
struct Count {
    #[diesel(sql_type = diesel::sql_types::BigInt)]
    n: i64,
}

fn text(conn: &mut PgConnection, sql: &str) -> String {
    sql_query(sql).get_result::<Text>(conn).expect(sql).t
}

fn count(conn: &mut PgConnection, sql: &str) -> i64 {
    sql_query(sql).get_result::<Count>(conn).expect(sql).n
}

fn exec(conn: &mut PgConnection, sql: &str) {
    sql_query(sql).execute(conn).expect(sql);
}

fn reset(conn: &mut PgConnection) {
    exec(
        conn,
        "TRUNCATE fields, chunks, bases RESTART IDENTITY CASCADE",
    );
    exec(conn, "TRUNCATE cache_search_daily_totals");
    exec(
        conn,
        "UPDATE job_state SET last_processed_submission_id = 0, cache_last_submission_id = 0 WHERE id = 1",
    );
    exec(
        conn,
        "UPDATE midout_job_state SET last_submission_id = 0, last_reported_submission_id = 0 WHERE id = 1",
    );
}

/// A base's fields and chunks as stored, one line each, in `v` order.
fn stored(conn: &mut PgConnection, b: u32) -> (String, String) {
    let fields = text(
        conn,
        &format!(
            "SELECT string_agg(format('%s %s %s', v_start, v_size, n_count), E'\\n' ORDER BY v_start) AS t
             FROM midout_fields WHERE base_id = {b}"
        ),
    );
    let chunks = text(
        conn,
        &format!(
            "SELECT string_agg(format('%s %s %s', range_start, range_end, range_size), E'\\n' ORDER BY range_start) AS t
             FROM midout_chunks WHERE base_id = {b}"
        ),
    );
    (fields, chunks)
}

/// The coordinate's own enumeration of base `b`: field `t` is
/// `[start + t·q, + q)` and holds the n of the range whose digits
/// `[q0, k1)` are `t`, counted here by visiting every n.
fn enumeration(coord: &Coord) -> Vec<(u128, u128, u128)> {
    let (b, q0, k1) = (coord.b(), coord.q0(), coord.k1());
    let nq = pow(b, k1 - q0);
    let mut counts = vec![0u128; usize::try_from(nq).unwrap()];
    for n in coord.start()..coord.end() {
        counts[usize::try_from((n / pow(b, q0)) % nq).unwrap()] += 1;
    }
    let q = coord.quantum();
    (0..nq)
        .map(|t| {
            (
                coord.start() + t * q,
                q,
                counts[usize::try_from(t).unwrap()],
            )
        })
        .collect()
}

/// Bases 10, 13 and 25 under the coordinates the CPU reference is checked
/// with: the rows written are the coordinate's enumeration, every field in
/// a chunk that covers it, the base's `bases` row its n range. A second run
/// refuses (its fields overlap), as do a changed coordinate and a base that
/// is an n-range base; none of them writes anything.
fn insertion_is_the_enumeration(conn: &mut PgConnection) {
    reset(conn);
    for (b, id, (k0, k1, q0)) in [
        (10u32, "midout:0,1,0", (0, 1, 0)),
        (13, "midout:1,2,1", (1, 2, 1)),
        (25, "midout:2,4,3", (2, 4, 3)),
    ] {
        let coord = Coord::with_digits(b, k0, k1, q0).unwrap();
        let done = insert_midout_base_rows(conn, b, id).unwrap();
        let want = enumeration(&coord);
        assert_eq!(done.fields, want.len(), "base {b}");
        assert_eq!(done.chunks, want.len().min(100), "base {b}");
        let (fields, chunks) = stored(conn, b);
        let want_fields = want
            .iter()
            .map(|(s, z, n)| format!("{s} {z} {n}"))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(fields, want_fields, "base {b}: fields");
        // chunks tile [start, v_end) and hold their fields' n
        assert_eq!(
            count(
                conn,
                &format!(
                    "SELECT COUNT(*) AS n FROM midout_fields f JOIN midout_chunks c ON c.id = f.chunk_id
                     WHERE f.base_id = {b} AND c.base_id = {b}
                       AND f.v_start >= c.range_start AND f.v_start + f.v_size <= c.range_end"
                )
            ),
            i64::try_from(want.len()).unwrap()
        );
        assert_eq!(
            count(
                conn,
                &format!(
                    "SELECT COUNT(*) AS n FROM midout_chunks c
                     WHERE base_id = {b} AND range_size <> (SELECT SUM(n_count) FROM midout_fields WHERE chunk_id = c.id)"
                )
            ),
            0
        );
        let first = chunks
            .lines()
            .next()
            .unwrap()
            .split(' ')
            .next()
            .unwrap()
            .to_string();
        let last_end = chunks
            .lines()
            .last()
            .unwrap()
            .split(' ')
            .nth(1)
            .unwrap()
            .to_string();
        assert_eq!(first, coord.start().to_string());
        assert_eq!(last_end, coord.v_end().to_string());
        assert_eq!(
            text(
                conn,
                &format!(
                    "SELECT format('%s %s %s %s', b.range_start, b.range_end, b.range_size, m.coordinate) AS t
                     FROM bases b JOIN midout_bases m ON m.base_id = b.id WHERE b.id = {b}"
                )
            ),
            format!(
                "{} {} {} {id}",
                coord.start(),
                coord.end(),
                coord.end() - coord.start()
            )
        );
        // a second run
        let before = stored(conn, b);
        let e = insert_midout_base_rows(conn, b, id).unwrap_err();
        assert!(e.to_string().contains("overlaps"), "{e}");
        assert_eq!(stored(conn, b), before);
    }
    let rows = |conn: &mut PgConnection| {
        count(
            conn,
            "SELECT (SELECT COUNT(*) FROM bases) + (SELECT COUNT(*) FROM midout_bases)
                  + (SELECT COUNT(*) FROM midout_chunks) + (SELECT COUNT(*) FROM midout_fields) AS n",
        )
    };
    let before = rows(conn);
    // a changed coordinate (valid for base 10)
    let e = insert_midout_base_rows(conn, 10, "midout:0,2,1").unwrap_err();
    assert!(e.to_string().contains("changing it"), "{e}");
    // an n-range base
    exec(
        conn,
        "INSERT INTO bases (id, range_start, range_end, range_size) VALUES (12, 144, 1728, 1584)",
    );
    let e = insert_midout_base_rows(conn, 12, "midout:1,2,1").unwrap_err();
    assert!(e.to_string().contains("not a middle-out base"), "{e}");
    // a coordinate that is not valid for the base
    assert!(insert_midout_base_rows(conn, 14, "midout:1,9,1").is_err());
    assert_eq!(rows(conn), before + 1);
    assert_eq!(
        count(conn, "SELECT COUNT(*) AS n FROM bases WHERE id = 14"),
        0
    );
    // base 13's fields deleted by hand, its chunks left: refused, nothing
    // written (it would add a second set of chunks)
    exec(conn, "DELETE FROM midout_fields WHERE base_id = 13");
    let before = rows(conn);
    let e = insert_midout_base_rows(conn, 13, "midout:1,2,1").unwrap_err();
    assert!(
        e.to_string()
            .contains("base 13 has 13 middle-out chunks and no fields"),
        "{e}"
    );
    assert_eq!(rows(conn), before);
}

/// Base 10's fields claimed and submitted: 40 submissions over the ten
/// fields (each a canon, then checks), two days, three users, every 7th
/// disqualified. Levels as the endpoint leaves them.
fn base_10_with_submissions(conn: &mut PgConnection) {
    reset(conn);
    insert_midout_base_rows(conn, 10, "midout:0,1,0").unwrap();
    exec(
        conn,
        "INSERT INTO midout_claims (field_id, user_ip)
         SELECT 1 + (g % 10), 'x' FROM generate_series(0, 39) g ORDER BY g",
    );
    exec(
        conn,
        "INSERT INTO midout_submissions (claim_id, field_id, submit_time, elapsed_secs, username,
             user_ip, client_version, disqualified, shape, survivors, checked, slices, matches_canon)
         SELECT id, field_id, NOW() - (id % 2) * INTERVAL '1 day', 1, 'user' || (id % 3), 'x', 'v',
                id % 7 = 0, '0,2', 0, 0, 1,
                CASE WHEN id - 1000000000000000 < 10 THEN NULL ELSE true END
         FROM midout_claims ORDER BY id",
    );
    exec(
        conn,
        "UPDATE midout_fields f SET check_level = 2, canon_submission_id = s.id
         FROM midout_submissions s WHERE s.field_id = f.id AND s.matches_canon IS NULL",
    );
    exec(
        conn,
        "UPDATE midout_fields SET check_level = 1 WHERE id = 10",
    );
}

fn stored_midout_totals(conn: &mut PgConnection) -> String {
    text(
        conn,
        "SELECT COALESCE(string_agg(format('%s %s %s', date, username, total_range), E'\\n'
                ORDER BY date, username), '') AS t
         FROM cache_search_daily_totals WHERE search_mode = 'midout'",
    )
}

fn reference_totals(conn: &mut PgConnection, up_to: i64) -> String {
    text(
        conn,
        &format!(
            "SELECT COALESCE(string_agg(format('%s %s %s', d, username, total), E'\\n'
                    ORDER BY d, username), '') AS t
             FROM (SELECT DATE(s.submit_time) AS d, s.username, SUM(f.n_count) AS total
                   FROM midout_submissions s JOIN midout_fields f ON f.id = s.field_id
                   WHERE s.id <= {up_to} AND NOT s.disqualified GROUP BY 1, 2) x"
        ),
    )
}

fn cursor(conn: &mut PgConnection) -> i64 {
    count(
        conn,
        "SELECT last_submission_id AS n FROM midout_job_state WHERE id = 1",
    )
}

/// Credit in windows: each submission is counted once whatever the windows,
/// a repeated call adds nothing, and the rebuild of `--full` keeps the
/// middle-out credit up to its cursor.
fn totals_counted_once(conn: &mut PgConnection) {
    base_10_with_submissions(conn);
    assert_eq!(
        update_midout_totals(conn, 7, 3).unwrap(),
        vec![(0, 3), (3, 6), (6, 7)]
    );
    assert_eq!(stored_midout_totals(conn), reference_totals(conn, 7));
    assert_eq!(cursor(conn), 7);
    assert!(update_midout_totals(conn, 7, 3).unwrap().is_empty());
    assert!(update_midout_totals(conn, 5, 3).unwrap().is_empty());
    assert_eq!(stored_midout_totals(conn), reference_totals(conn, 7));
    assert_eq!(update_midout_totals(conn, 40, 11).unwrap().len(), 3);
    assert_eq!(stored_midout_totals(conn), reference_totals(conn, 40));
    assert_ne!(reference_totals(conn, 40), reference_totals(conn, 7));
    assert_eq!(cursor(conn), 40);

    // An n-range total beside it; the rebuild deletes everything and
    // re-adds both.
    exec(
        conn,
        "INSERT INTO cache_search_daily_totals VALUES (CURRENT_DATE, 'niceonly', 'old', 5)",
    );
    rebuild_search_totals(conn, 0).unwrap();
    assert_eq!(stored_midout_totals(conn), reference_totals(conn, 40));
    assert_eq!(
        count(
            conn,
            "SELECT COUNT(*) AS n FROM cache_search_daily_totals WHERE search_mode <> 'midout'"
        ),
        0
    );
    assert_eq!(cursor(conn), 40);
    assert!(update_midout_totals(conn, 40, 11).unwrap().is_empty());
    assert_eq!(stored_midout_totals(conn), reference_totals(conn, 40));
}

/// The backend process id of a connection.
fn backend_pid(conn: &mut PgConnection) -> i32 {
    #[derive(QueryableByName)]
    struct Pid {
        #[diesel(sql_type = diesel::sql_types::Integer)]
        pid: i32,
    }
    sql_query("SELECT pg_backend_pid() AS pid")
        .get_result::<Pid>(conn)
        .unwrap()
        .pid
}

/// Wait (at most 20 s) until the backend `pid` waits on a lock, or `done`.
fn wait_for_lock_or(conn: &mut PgConnection, pid: i32, done: &dyn Fn() -> bool) {
    for _ in 0..200 {
        if done()
            || count(
                conn,
                &format!(
                    "SELECT COUNT(*) AS n FROM pg_stat_activity WHERE pid = {pid} AND wait_event_type = 'Lock'"
                ),
            ) == 1
        {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    panic!("backend {pid} neither finished nor waited on a lock");
}

/// A rebuild (`--full`) and an incremental credit window at the same time:
/// the rebuild is held between its DELETE and its re-add (a third session
/// holds `submissions`), and meanwhile an incremental run counts the
/// middle-out window (20, 30] for a user with no row yet. The rebuild takes
/// the middle-out cursor's lock before its DELETE, so the incremental run
/// waits for it and the window is counted once.
fn full_rebuild_and_incremental_window(url: &str, conn: &mut PgConnection) {
    base_10_with_submissions(conn);
    exec(
        conn,
        "UPDATE midout_submissions SET username = 'late' WHERE id BETWEEN 21 AND 30",
    );
    assert_eq!(update_midout_totals(conn, 20, 100).unwrap(), vec![(0, 20)]);
    assert_eq!(stored_midout_totals(conn), reference_totals(conn, 20));

    let mut holder = PgConnection::establish(url).unwrap();
    holder
        .batch_execute("BEGIN; LOCK TABLE submissions IN ACCESS EXCLUSIVE MODE")
        .unwrap();
    let mut rebuild_conn = PgConnection::establish(url).unwrap();
    let mut window_conn = PgConnection::establish(url).unwrap();
    let rebuild_pid = backend_pid(&mut rebuild_conn);
    let window_pid = backend_pid(&mut window_conn);
    let window_done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        let rebuild = s.spawn(move || rebuild_search_totals(&mut rebuild_conn, 0));
        // the rebuild has deleted the totals and waits on `submissions`
        wait_for_lock_or(conn, rebuild_pid, &|| false);
        let window = s.spawn(|| {
            let r = update_midout_totals(&mut window_conn, 30, 100);
            window_done.store(true, std::sync::atomic::Ordering::SeqCst);
            r
        });
        wait_for_lock_or(conn, window_pid, &|| {
            window_done.load(std::sync::atomic::Ordering::SeqCst)
        });
        holder.batch_execute("COMMIT").unwrap();
        rebuild.join().unwrap().unwrap();
        assert_eq!(window.join().unwrap().unwrap(), vec![(20, 30)]);
    });
    assert_eq!(cursor(conn), 30);
    assert_eq!(stored_midout_totals(conn), reference_totals(conn, 30));
}

/// Chunk statistics and the base's row: only the chunks given are
/// recomputed; with all of them, they equal the fields' levels.
fn progress_from_fields(conn: &mut PgConnection) {
    base_10_with_submissions(conn);
    let chunks = |conn: &mut PgConnection| {
        text(
            conn,
            "SELECT string_agg(format('%s %s %s %s', id, checked_niceonly, checked_twice, minimum_cl),
                    E'\\n' ORDER BY id) AS t FROM midout_chunks",
        )
    };
    let reference = |conn: &mut PgConnection| {
        text(
            conn,
            "SELECT string_agg(format('%s %s %s %s', chunk_id, a, b, m), E'\\n' ORDER BY chunk_id) AS t
             FROM (SELECT chunk_id,
                          COALESCE(SUM(n_count) FILTER (WHERE check_level >= 1), 0) AS a,
                          COALESCE(SUM(n_count) FILTER (WHERE check_level >= 2), 0) AS b,
                          MIN(check_level) AS m
                   FROM midout_fields GROUP BY chunk_id) x",
        )
    };
    // submissions 1-3 are on fields 1-3, in chunks 1-3
    assert_eq!(
        chunks_with_new_midout_submissions(conn, 0, 3).unwrap(),
        vec![1, 2, 3]
    );
    let p = recompute_midout_chunks(conn, &[1, 2, 3]).unwrap();
    assert_eq!(
        (p.chunks_recomputed, p.chunks_updated, p.bases_updated),
        (3, 3, 1)
    );
    let partial = chunks(conn);
    assert!(
        partial.starts_with("1 5 5 2\n2 5 5 2\n3 5 5 2\n4 0 0 0"),
        "{partial}"
    );
    // the base's row from its chunks: three of ten fields so far
    assert_eq!(
        text(
            conn,
            "SELECT format('%s %s', checked_niceonly, minimum_cl) AS t FROM bases WHERE id = 10"
        ),
        "15 0"
    );
    let all = all_midout_chunks(conn).unwrap();
    assert_eq!(all.len(), 10);
    let p = recompute_midout_chunks(conn, &all).unwrap();
    assert_eq!((p.chunks_updated, p.bases_updated), (7, 1));
    assert_eq!(chunks(conn), reference(conn));
    // every field searched, field 10 (holding 69) once, the others twice
    assert_eq!(
        text(
            conn,
            "SELECT format('%s %s', checked_niceonly, minimum_cl) AS t FROM bases WHERE id = 10"
        ),
        "53 1"
    );
    let p = recompute_midout_chunks(conn, &all).unwrap();
    assert_eq!((p.chunks_updated, p.bases_updated), (0, 0));
    assert_eq!(
        recompute_midout_chunks(conn, &[]).unwrap(),
        nice_common::db_util::midout_jobs::MidoutProgress::default()
    );
}

fn chunks_and_base(conn: &mut PgConnection) -> String {
    text(
        conn,
        "SELECT string_agg(format('%s %s %s %s', id, checked_niceonly, checked_twice, minimum_cl),
                E'\\n' ORDER BY id) || E'\\nbase ' ||
                (SELECT format('%s %s', checked_niceonly, minimum_cl) FROM bases WHERE id = 10) AS t
         FROM midout_chunks",
    )
}

/// A chunk whose fields do not hold its range is reported as not searched:
/// `minimum_cl` 0, `checked_niceonly` what its searched fields hold (at
/// most its range), listed as incomplete; the base's row follows. A chunk
/// without fields likewise, and it is found without a submission.
fn incomplete_chunks_are_not_searched(conn: &mut PgConnection) {
    base_10_with_submissions(conn);
    let all = all_midout_chunks(conn).unwrap();
    let p = recompute_midout_chunks(conn, &all).unwrap();
    assert!(p.incomplete.is_empty());
    assert!(chunks_without_fields(conn).unwrap().is_empty());
    assert_eq!(
        chunks_and_base(conn),
        "1 5 5 2\n2 5 5 2\n3 5 5 2\n4 5 5 2\n5 5 5 2\n6 5 5 2\n7 5 5 2\n8 6 6 2\n9 6 6 2\n10 6 0 1\nbase 53 1"
    );

    // chunk 3's range one larger than its field (a field missing)
    exec(
        conn,
        "UPDATE midout_chunks SET range_size = range_size + 1 WHERE id = 3",
    );
    // chunk 5's only field deleted, with its claims and submissions
    conn.batch_execute(
        "DELETE FROM midout_submissions WHERE field_id = 5;
         DELETE FROM midout_claims WHERE field_id = 5;
         DELETE FROM midout_fields WHERE id = 5",
    )
    .unwrap();
    assert_eq!(chunks_without_fields(conn).unwrap(), vec![5]);
    let p = recompute_midout_chunks(conn, &all).unwrap();
    assert_eq!(
        p.incomplete,
        vec![
            IncompleteChunk {
                chunk_id: 3,
                base: 10,
                fields: 1,
                n_count: "5".into(),
                range_size: "6".into(),
            },
            IncompleteChunk {
                chunk_id: 5,
                base: 10,
                fields: 0,
                n_count: "0".into(),
                range_size: "5".into(),
            },
        ]
    );
    assert_eq!(
        p.incomplete[0].to_string(),
        "middle-out chunk 3 of base 10: its 1 fields hold 5 n, its range 6; it is reported as not searched"
    );
    assert_eq!(
        p.incomplete[1].to_string(),
        "middle-out chunk 5 of base 10 has no fields (its range holds 5 n); it is reported as not searched"
    );
    assert_eq!(
        chunks_and_base(conn),
        "1 5 5 2\n2 5 5 2\n3 5 5 0\n4 5 5 2\n5 0 0 0\n6 5 5 2\n7 5 5 2\n8 6 6 2\n9 6 6 2\n10 6 0 1\nbase 48 0"
    );
    // more searched n than the range: at most the range
    exec(conn, "UPDATE midout_chunks SET range_size = 4 WHERE id = 3");
    recompute_midout_chunks(conn, &[3]).unwrap();
    assert!(chunks_and_base(conn).contains("\n3 4 4 0\n"));
}

/// Report the findings above the cursor up to the watermark, collecting
/// the lines `report` is given; `fail` makes `report` fail (a run that
/// crashes before its commit).
fn report(conn: &mut PgConnection, fail: bool) -> (anyhow::Result<NewMidoutFindings>, Vec<String>) {
    let up_to = midout_findings_watermark(conn).unwrap().unwrap();
    let mut lines = Vec::new();
    let r = report_new_midout_findings(conn, up_to, |new| {
        lines = new.lines();
        if fail {
            anyhow::bail!("a crash before the commit");
        }
        Ok(())
    });
    (r, lines)
}

fn reported_cursor(conn: &mut PgConnection) -> i64 {
    count(
        conn,
        "SELECT last_reported_submission_id AS n FROM midout_job_state WHERE id = 1",
    )
}

/// The standing totals over the whole tables, and the findings reported
/// once: a disagreement and a nice number are reported by the first run
/// that sees them and by no later one; a run that fails before its commit
/// leaves them to the next. A missing canon is a state, in the totals and
/// its ERROR line until the field is reset.
fn findings_of_the_tables(conn: &mut PgConnection) {
    base_10_with_submissions(conn);
    let t = midout_totals(conn).unwrap();
    assert_eq!(t, MidoutTotals::default());
    assert_eq!(t.missing_canon_line(), None);
    assert_eq!(
        t.summary(),
        "Middle-out totals: 0 fields whose check disagrees with the canon; 0 submissions with nice numbers; 0 searched fields whose canon row is missing."
    );
    // the first report covers submissions 1..=40 and finds nothing
    let (r, lines) = report(conn, false);
    let r = r.unwrap();
    assert_eq!(
        (r.after, r.up_to, r.disagreements, r.numbers),
        (0, 40, 0, 0)
    );
    assert!(lines.is_empty());
    assert_eq!(reported_cursor(conn), 40);

    // numbers on two old submissions (below the cursor): in the totals,
    // not reported as new
    exec(
        conn,
        "UPDATE midout_submissions SET numbers = '[\"69\"]' WHERE id IN (10, 20)",
    );
    assert_eq!(midout_totals(conn).unwrap().numbers_submissions, 2);
    let (r, lines) = report(conn, false);
    assert_eq!((r.unwrap().up_to, lines.len()), (40, 0));

    // new submissions 41..=44: 41 and 43 disagree, 42 and 43 report numbers
    exec(
        conn,
        "INSERT INTO midout_claims (field_id, user_ip) SELECT g, 'x' FROM generate_series(2, 5) g",
    );
    exec(
        conn,
        "INSERT INTO midout_submissions (claim_id, field_id, elapsed_secs, username, user_ip,
             client_version, shape, survivors, checked, slices, matches_canon, numbers)
         SELECT c.id, c.field_id, 1, 'late', 'x', 'v', '0,2', 0, 0, 1,
                c.field_id NOT IN (2, 4),
                CASE WHEN c.field_id IN (3, 4) THEN '[\"69\"]'::jsonb ELSE '[]' END
         FROM midout_claims c WHERE c.id > 1000000000000039 ORDER BY c.id",
    );
    let expected_error = "ERROR: Middle-out, new since the last report (submissions 41 through 44): \
         2 checks disagree with their canon [submission 41 (base 10, field 2, canon 2); \
         submission 43 (base 10, field 4, canon 4)].";
    let expected_warn = "WARN: Middle-out, new since the last report (submissions 41 through 44): \
         2 submissions report nice numbers [submission 42 (base 10, field 3): [\"69\"]; \
         submission 43 (base 10, field 4): [\"69\"]].";
    // a run that fails before its commit printed them, and the cursor
    // stays: the next run reports them again, the one after does not
    let (r, lines) = report(conn, true);
    assert!(r.is_err());
    assert_eq!(lines, [expected_error, expected_warn]);
    assert_eq!(reported_cursor(conn), 40);
    let (r, lines) = report(conn, false);
    let r = r.unwrap();
    assert_eq!(
        (r.after, r.up_to, r.disagreements, r.numbers),
        (40, 44, 2, 2)
    );
    assert_eq!(lines, [expected_error, expected_warn]);
    assert_eq!(reported_cursor(conn), 44);
    let (r, lines) = report(conn, false);
    assert_eq!((r.unwrap().up_to, lines.len()), (44, 0));
    let t = midout_totals(conn).unwrap();
    assert_eq!(
        (t.disagreeing_fields, t.numbers_submissions),
        (2, 4),
        "{t:?}"
    );

    // past 20 items a list ends with "..."
    exec(
        conn,
        "INSERT INTO midout_claims (field_id, user_ip) SELECT 1 + g % 10, 'x' FROM generate_series(1, 25) g",
    );
    exec(
        conn,
        "INSERT INTO midout_submissions (claim_id, field_id, elapsed_secs, username, user_ip,
             client_version, shape, survivors, checked, slices, matches_canon)
         SELECT c.id, c.field_id, 1, 'late', 'x', 'v', '0,2', 0, 0, 1, false
         FROM midout_claims c WHERE c.id > 1000000000000043 ORDER BY c.id",
    );
    let (r, lines) = report(conn, false);
    assert_eq!(r.unwrap().disagreements, 25);
    assert_eq!(lines.len(), 1);
    assert!(lines[0].ends_with(", ...]."), "{}", lines[0]);
    assert_eq!(lines[0].matches("submission ").count(), 20, "{}", lines[0]);

    // a missing canon: field 4's canon deleted, field 6 without a canon id
    conn.batch_execute(
        "UPDATE midout_fields SET canon_submission_id = NULL WHERE id = 6;
         DELETE FROM midout_submissions WHERE id = 4",
    )
    .unwrap();
    let t = midout_totals(conn).unwrap();
    assert_eq!(
        (t.missing_canon_fields, t.missing_canon_field_ids.clone()),
        (2, vec![4, 6])
    );
    assert_eq!(
        t.missing_canon_line().unwrap(),
        "ERROR: 2 middle-out fields are recorded as searched but their canon row is missing [4, 6]; reset them (see the operator notes)."
    );
    // reset (the notes' recipe): gone from the line
    exec(
        conn,
        "UPDATE midout_fields SET check_level = 0, canon_submission_id = NULL, last_claim_time = NULL WHERE id IN (4, 6)",
    );
    assert_eq!(midout_totals(conn).unwrap().missing_canon_line(), None);
    assert!(midout_tables_present(conn).unwrap());
}

/// The findings' watermark waits for a submission in flight, and gives up
/// (`None`) after 2 s while another session holds the table.
fn findings_watermark_waits_for_inserts(url: &str, conn: &mut PgConnection) {
    base_10_with_submissions(conn);
    assert_eq!(midout_findings_watermark(conn).unwrap(), Some(40));
    let mut other = PgConnection::establish(url).unwrap();
    other
        .batch_execute(
            "BEGIN;
             INSERT INTO midout_claims (field_id, user_ip) VALUES (1, 'x');
             INSERT INTO midout_submissions (claim_id, field_id, elapsed_secs, username, user_ip,
                 client_version, shape, survivors, checked, slices)
             SELECT MAX(id), 1, 1, 'u', 'x', 'v', '0,2', 0, 0, 1 FROM midout_claims;",
        )
        .unwrap();
    let started = std::time::Instant::now();
    assert_eq!(midout_findings_watermark(conn).unwrap(), None);
    assert!(started.elapsed() >= std::time::Duration::from_secs(2));
    let waiter = {
        let url = url.to_string();
        std::thread::spawn(move || {
            let mut c = PgConnection::establish(&url).unwrap();
            midout_findings_watermark(&mut c).unwrap()
        })
    };
    std::thread::sleep(std::time::Duration::from_millis(500));
    other.batch_execute("COMMIT").unwrap();
    assert_eq!(waiter.join().unwrap(), Some(41));
}

/// What `just jobs-full` does to the middle-out tables: every chunk
/// recomputed, the daily totals rebuilt.
fn jobs_full(conn: &mut PgConnection) {
    let chunks = all_midout_chunks(conn).unwrap();
    recompute_midout_chunks(conn, &chunks).unwrap();
    rebuild_search_totals(conn, 0).unwrap();
}

/// The SQL block of the operator notes that contains `key` (a block is a
/// run of lines indented by five spaces), with B, F and V replaced.
fn recipe(key: &str, b: u32, f: i64) -> String {
    let mut blocks: Vec<String> = Vec::new();
    let mut current = String::new();
    for line in nice_common::midout::OPERATOR_NOTES.lines() {
        if line.starts_with("     ") {
            current.push_str(line);
            current.push('\n');
        } else if !current.is_empty() {
            blocks.push(std::mem::take(&mut current));
        }
    }
    let found: Vec<&String> = blocks.iter().filter(|x| x.contains(key)).collect();
    assert_eq!(found.len(), 1, "one block of the notes with {key:?}");
    let sql = found[0]
        .replace("= B", &format!("= {b}"))
        .replace("= F", &format!("= {f}"))
        .replace("'V'", "'v-bad'");
    assert!(!sql.contains("= B") && !sql.contains("= F"), "{sql}");
    sql
}

/// A body for a claim, as a client that found nothing would send it.
fn loop_body(
    claim: &nice_common::db_util::midout::MidoutClaimRecord,
    field: &nice_common::db_util::midout::MidoutFieldRecord,
    version: &str,
) -> nice_common::midout::validate::SubmissionBody {
    use nice_common::midout::validate::{parse_submission, slice_count};
    let coord = field.row().coord().unwrap();
    let shape = nice_common::midout::Shape::for_coord(&coord);
    let slices = slice_count(&coord, shape, field.v_start, field.v_size).unwrap();
    let v = serde_json::json!({
        "claim_id": u64::try_from(claim.claim_id).unwrap(),
        "username": "loop",
        "client_version": version,
        "field": {"base": field.base, "coordinate": field.coordinate,
                  "v_start": field.v_start.to_string(), "v_size": field.v_size.to_string(),
                  "range_size": field.n_count.to_string()},
        "nice_numbers": [], "shape": format!("{},{}", shape.f0, shape.k),
        "survivors": 0, "checked": 0, "slices": u64::try_from(slices).unwrap()
    });
    parse_submission(v.to_string().as_bytes()).unwrap()
}

/// A client loop on the server's own claim and submit (the functions the
/// endpoints call): claim one field ahead, submit the one before, every
/// ninth claim abandoned (left outstanding), 15 ms a turn. Returns how many
/// it recorded and every error that is not one an undo causes (a claim
/// deleted under it: 404; a write refused by the foreign keys: 503).
fn client_loop(
    url: String,
    version: &'static str,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> (usize, Vec<String>) {
    use nice_common::db_util::midout::{MidoutSubmitError, submit_midout, try_claim_midout_field};
    let mut conn = PgConnection::establish(&url).unwrap();
    let (mut recorded, mut unexpected, mut held, mut turn) = (0, Vec::new(), Vec::new(), 0u64);
    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
        turn += 1;
        let limit = chrono::Utc::now() - chrono::TimeDelta::hours(1);
        let claimed = match try_claim_midout_field(&mut conn, limit, "loop") {
            Ok(c) => c,
            Err(e) => {
                unexpected.push(format!("claim: {e}"));
                None
            }
        };
        let idle = claimed.is_none();
        if let Some(c) = claimed
            && turn % 9 != 0
        {
            held.push(c);
        }
        if held.len() > 1 || (idle && !held.is_empty()) {
            let (claim, field) = held.remove(0);
            match submit_midout(&mut conn, &loop_body(&claim, &field, version), "loop") {
                Ok(_) => recorded += 1,
                Err(MidoutSubmitError::UnknownClaim(_) | MidoutSubmitError::Database(_)) => {}
                Err(e) => unexpected.push(format!("submit: {e}")),
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    (recorded, unexpected)
}

fn base_counts(conn: &mut PgConnection, b: u32) -> String {
    text(
        conn,
        &format!(
            "SELECT format('fields %s searched %s open %s claims %s submissions %s',
                 COUNT(*), COUNT(*) FILTER (WHERE check_level > 0),
                 COUNT(*) FILTER (WHERE check_level = 0 AND last_claim_time IS DISTINCT FROM '9999-12-31'),
                 (SELECT COUNT(*) FROM midout_claims c JOIN midout_fields f ON f.id = c.field_id WHERE f.base_id = {b}),
                 (SELECT COUNT(*) FROM midout_submissions s JOIN midout_fields f ON f.id = s.field_id WHERE f.base_id = {b})) AS t
             FROM midout_fields WHERE base_id = {b}"
        ),
    )
}

/// Wait (at most 20 s) until `sql` counts at least `n`.
fn wait_for(conn: &mut PgConnection, sql: &str, n: i64) {
    let started = std::time::Instant::now();
    while count(conn, sql) < n {
        assert!(
            started.elapsed() < std::time::Duration::from_secs(20),
            "waited for {sql}"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// An undo recipe run while clients run: one submission is in flight when
/// it starts (it waits for that one), and one arrives while it holds the
/// base's fields (that one waits for it, then fails: `Database`, then
/// `UnknownClaim` once retried, as a client sees 503 then 404).
fn undo_with_submissions_in_flight(
    url: &str,
    sql: &str,
    before: (
        nice_common::db_util::midout::MidoutClaimRecord,
        nice_common::db_util::midout::MidoutFieldRecord,
    ),
    during: (
        nice_common::db_util::midout::MidoutClaimRecord,
        nice_common::db_util::midout::MidoutFieldRecord,
    ),
) {
    use diesel::connection::{AnsiTransactionManager, TransactionManager};
    use nice_common::db_util::midout::{MidoutSubmitError, submit_midout};
    let millis = std::time::Duration::from_millis;
    let mut first = PgConnection::establish(url).unwrap();
    AnsiTransactionManager::begin_transaction(&mut first).unwrap();
    submit_midout(&mut first, &loop_body(&before.0, &before.1, "v-good"), "x").unwrap();
    let body = sql.replace("COMMIT;", "");
    assert_ne!(body, sql);
    let undo = {
        let url = url.to_string();
        std::thread::spawn(move || {
            let mut c = PgConnection::establish(&url).unwrap();
            c.batch_execute(&body).unwrap();
            c
        })
    };
    std::thread::sleep(millis(500));
    assert!(
        !undo.is_finished(),
        "the undo waits for the submission in flight"
    );
    AnsiTransactionManager::commit_transaction(&mut first).unwrap();
    let mut undo = undo.join().unwrap();
    let late = {
        let url = url.to_string();
        std::thread::spawn(move || {
            let mut c = PgConnection::establish(&url).unwrap();
            let body = loop_body(&during.0, &during.1, "v-good");
            let first = submit_midout(&mut c, &body, "x");
            let retried = submit_midout(&mut c, &body, "x");
            (first, retried)
        })
    };
    std::thread::sleep(millis(500));
    assert!(!late.is_finished(), "the submission waits for the undo");
    undo.batch_execute("COMMIT").unwrap();
    let (first, retried) = late.join().unwrap();
    assert!(
        matches!(first, Err(MidoutSubmitError::Database(_))),
        "{first:?}"
    );
    assert!(
        matches!(retried, Err(MidoutSubmitError::UnknownClaim(_))),
        "{retried:?}"
    );
}

/// Every SQL recipe of the operator notes, run as written on bases 25 and
/// 30 while three client loops claim and submit (claims outstanding all
/// along): reset a field, put a client version's fields back, close a
/// base, undo 5, open it again, undo 4, undo 1 (rolled back). None fails
/// on a foreign key; a closed base gets no claim; a submission in flight
/// or arriving during an undo waits and is then refused.
fn operator_notes_with_clients_running(url: &str, conn: &mut PgConnection) {
    use nice_common::db_util::midout::try_claim_midout_field;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    let millis = std::time::Duration::from_millis;
    reset(conn);
    insert_midout_base_rows(conn, 25, "midout:1,3,1").unwrap();
    insert_midout_base_rows(conn, 30, "midout:1,3,1").unwrap();
    eprintln!("base 25: {}", base_counts(conn, 25));
    eprintln!("base 30: {}", base_counts(conn, 30));
    let stop = Arc::new(AtomicBool::new(false));
    let clients: Vec<_> = ["v-good", "v-bad", "v-good"]
        .into_iter()
        .map(|v| {
            let (url, stop) = (url.to_string(), stop.clone());
            std::thread::spawn(move || client_loop(url, v, stop))
        })
        .collect();
    let searched = |b: u32| {
        format!("SELECT COUNT(*) AS n FROM midout_fields WHERE base_id = {b} AND check_level > 0")
    };
    wait_for(conn, &searched(25), 30);

    // reset a field, then the jobs' --full
    let f = count(
        conn,
        "SELECT MIN(id) AS n FROM midout_fields WHERE base_id = 25 AND check_level > 0",
    );
    conn.batch_execute(&recipe("WHERE id = F", 25, f)).unwrap();
    jobs_full(conn);
    // put back the fields of client version v-bad
    let bad_before = count(
        conn,
        "SELECT COALESCE(MAX(id), 0) AS n FROM midout_submissions",
    );
    conn.batch_execute(&recipe("'V'", 25, f)).unwrap();
    assert_eq!(
        count(
            conn,
            &format!(
                "SELECT COUNT(*) AS n FROM midout_fields f JOIN midout_submissions s
                 ON s.id = f.canon_submission_id
                 WHERE s.client_version = 'v-bad' AND s.id <= {bad_before}"
            )
        ),
        0
    );

    // two claims on base 25 held by hand, then close it
    let limit = || chrono::Utc::now() - chrono::TimeDelta::hours(1);
    let take =
        |conn: &mut PgConnection| try_claim_midout_field(conn, limit(), "x").unwrap().unwrap();
    let (m1, m2) = (take(conn), take(conn));
    assert_eq!((m1.1.base, m2.1.base), (25, 25));
    conn.batch_execute(&recipe("SET last_claim_time = '9999-12-31'\n", 25, f))
        .unwrap();
    let closed_at = text(conn, "SELECT now()::text AS t");
    wait_for(conn, &searched(30), 5);
    std::thread::sleep(millis(300));
    assert_eq!(
        count(
            conn,
            &format!(
                "SELECT COUNT(*) AS n FROM midout_claims c JOIN midout_fields f ON f.id = c.field_id
                 WHERE f.base_id = 25 AND c.claim_time > '{closed_at}'"
            )
        ),
        0
    );
    eprintln!("base 25 closed: {}", base_counts(conn, 25));

    // undo 5 on base 25
    let undo5 = recipe("last_claim_time = '9999-12-31' WHERE base_id = B", 25, f);
    undo_with_submissions_in_flight(url, &undo5, m1, m2);
    std::thread::sleep(millis(300));
    let n = count(
        conn,
        "SELECT COUNT(*) AS n FROM midout_fields WHERE base_id = 25",
    );
    assert_eq!(
        base_counts(conn, 25),
        format!("fields {n} searched 0 open 0 claims 0 submissions 0")
    );
    jobs_full(conn);
    assert_eq!(
        text(
            conn,
            "SELECT format('%s %s', checked_niceonly, minimum_cl) AS t FROM bases WHERE id = 25"
        ),
        "0 0"
    );

    // undo 4 on base 30, after closing it: two claims held by hand first
    let (m3, m4) = (take(conn), take(conn));
    assert_eq!((m3.1.base, m4.1.base), (30, 30));
    conn.batch_execute(&recipe("SET last_claim_time = '9999-12-31'\n", 30, f))
        .unwrap();
    let undo4 = recipe("DELETE FROM bases WHERE id = B", 30, f);
    undo_with_submissions_in_flight(url, &undo4, m3, m4);
    assert_eq!(
        count(
            conn,
            "SELECT (SELECT COUNT(*) FROM midout_fields WHERE base_id = 30)
                  + (SELECT COUNT(*) FROM midout_chunks WHERE base_id = 30)
                  + (SELECT COUNT(*) FROM midout_bases WHERE base_id = 30)
                  + (SELECT COUNT(*) FROM bases WHERE id = 30) AS n"
        ),
        0
    );
    jobs_full(conn);

    // open base 25 again: the clients search it
    conn.batch_execute(&recipe("SET last_claim_time = NULL\n", 25, f))
        .unwrap();
    wait_for(conn, &searched(25), 10);
    stop.store(true, Ordering::Relaxed);
    for c in clients {
        let (recorded, unexpected) = c.join().unwrap();
        assert!(recorded > 0);
        assert!(unexpected.is_empty(), "{unexpected:?}");
    }
    eprintln!("base 25 reopened: {}", base_counts(conn, 25));

    // undo 4 on base 25 (clients stopped: the API is undone at 2), then
    // undo 1, rolled back
    conn.batch_execute(&recipe("SET last_claim_time = '9999-12-31'\n", 25, f))
        .unwrap();
    conn.batch_execute(&recipe("DELETE FROM bases WHERE id = B", 25, f))
        .unwrap();
    let drop = recipe("DROP TABLE", 0, 0);
    let rolled_back = drop.replace("COMMIT;", "ROLLBACK;");
    assert_ne!(rolled_back, drop);
    conn.batch_execute(&rolled_back).unwrap();
    assert!(midout_tables_present(conn).unwrap());
}

#[test]
fn midout_insertion_and_jobs_against_postgres() {
    let Ok(url) = std::env::var("NICE_TEST_DATABASE_URL") else {
        eprintln!("skipping: NICE_TEST_DATABASE_URL is not set");
        return;
    };
    let mut conn = PgConnection::establish(&url).expect("connect to the test database");
    insertion_is_the_enumeration(&mut conn);
    totals_counted_once(&mut conn);
    full_rebuild_and_incremental_window(&url, &mut conn);
    progress_from_fields(&mut conn);
    incomplete_chunks_are_not_searched(&mut conn);
    findings_of_the_tables(&mut conn);
    findings_watermark_waits_for_inserts(&url, &mut conn);
    operator_notes_with_clients_running(&url, &mut conn);
}
