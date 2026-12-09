//! The scheduled jobs' middle-out pass: progress and credit from the
//! middle-out tables, which the n-range jobs never read.
//!
//! - Progress: a chunk's `checked_niceonly` and `checked_twice` are the
//!   `n_count` of its fields at levels >= 1 and >= 2, its `minimum_cl` their
//!   lowest level; a middle-out base's `bases.checked_niceonly` and
//!   `minimum_cl` come from its chunks. Levels change only at submit time,
//!   so only chunks with a field that has a new submission need recomputing
//!   ([`chunks_with_new_midout_submissions`], [`recompute_midout_chunks`]).
//! - Credit: each qualified submission earns its field's `n_count` in
//!   `cache_search_daily_totals` under the mode `midout`
//!   ([`update_midout_totals`]), counted once through the exact cursor
//!   `midout_job_state.last_submission_id`, in windows that commit with it,
//!   as `cache::update_search_totals` counts the n-range submissions.
//!   `cache::rebuild_search_totals` (`--full`) deletes every daily total and
//!   re-adds the middle-out ones up to that cursor in the same transaction
//!   ([`readd_midout_totals`]).
//!
//! With no middle-out rows every function here reads nothing and writes
//! nothing.

use super::*;
use anyhow::ensure;
use diesel::connection::SimpleConnection;
use diesel::sql_types::{Array, BigInt, Integer, Text};
use std::collections::HashSet;

/// Add the middle-out submissions with ids in `($1, $2]` to the daily
/// totals: each qualified one earns its field's `n_count`, mode `midout`.
const ADD_MIDOUT_TO_TOTALS: &str = "
    INSERT INTO cache_search_daily_totals (date, search_mode, username, total_range)
    SELECT DATE(s.submit_time), 'midout', s.username, SUM(f.n_count)
    FROM midout_submissions s
    JOIN midout_fields f ON f.id = s.field_id
    WHERE s.id > $1 AND s.id <= $2 AND NOT s.disqualified
    GROUP BY DATE(s.submit_time), s.username
    ON CONFLICT (date, search_mode, username)
    DO UPDATE SET total_range = cache_search_daily_totals.total_range + EXCLUDED.total_range";

#[derive(QueryableByName)]
struct IdRow {
    #[diesel(sql_type = BigInt)]
    id: i64,
}

#[derive(QueryableByName)]
struct ChunkRow {
    #[diesel(sql_type = Integer)]
    id: i32,
}

#[derive(QueryableByName)]
struct BaseRow {
    #[diesel(sql_type = Integer)]
    base_id: i32,
}

/// Whether the middle-out tables exist (the migration
/// `2026-12-02_midout.sql` has been applied): all five that the jobs read.
pub fn midout_tables_present(conn: &mut PgConnection) -> Result<bool> {
    #[derive(QueryableByName)]
    struct Present {
        #[diesel(sql_type = diesel::sql_types::Bool)]
        present: bool,
    }
    let row: Present = diesel::sql_query(
        "SELECT to_regclass('midout_bases') IS NOT NULL
            AND to_regclass('midout_chunks') IS NOT NULL
            AND to_regclass('midout_fields') IS NOT NULL
            AND to_regclass('midout_submissions') IS NOT NULL
            AND to_regclass('midout_job_state') IS NOT NULL AS present",
    )
    .get_result(conn)
    .map_err(|e| anyhow!("{e}"))?;
    Ok(row.present)
}

/// The bases searched by middle-out fields (those with a `midout_bases`
/// row). The n-range jobs skip them: they have no `chunks`, so the n-range
/// pass would zero their `bases` row.
pub fn midout_base_ids(conn: &mut PgConnection) -> Result<HashSet<u32>> {
    diesel::sql_query("SELECT base_id FROM midout_bases")
        .load::<BaseRow>(conn)
        .map_err(|e| anyhow!("{e}"))?
        .into_iter()
        .map(|r| conversions::i32_to_u32(r.base_id))
        .collect()
}

/// The highest middle-out submission id, 0 if there is none.
pub fn max_midout_submission_id(conn: &mut PgConnection) -> Result<i64> {
    let row: IdRow = diesel::sql_query("SELECT COALESCE(MAX(id), 0) AS id FROM midout_submissions")
        .get_result(conn)
        .map_err(|e| anyhow!("{e}"))?;
    Ok(row.id)
}

/// The middle-out credit cursor: the highest middle-out submission id
/// counted into the daily totals. Locks its row until the end of the
/// transaction (`FOR UPDATE`), so a run that reads it in order to advance
/// it holds off any other run until it commits.
pub fn get_midout_cursor(conn: &mut PgConnection) -> Result<i64> {
    let row: Option<IdRow> = diesel::sql_query(
        "SELECT last_submission_id AS id FROM midout_job_state WHERE id = 1 FOR UPDATE",
    )
    .get_result(conn)
    .optional()
    .map_err(|e| anyhow!("{e}"))?;
    row.map(|r| r.id).ok_or_else(|| {
        anyhow!(
            "midout_job_state has no row with id = 1; apply schema/migrations/2026-12-02_midout.sql"
        )
    })
}

fn set_midout_cursor(conn: &mut PgConnection, id: i64) -> Result<()> {
    let updated =
        diesel::sql_query("UPDATE midout_job_state SET last_submission_id = $1 WHERE id = 1")
            .bind::<BigInt, _>(id)
            .execute(conn)
            .map_err(|e| anyhow!("{e}"))?;
    ensure_one(updated)
}

fn ensure_one(updated: usize) -> Result<()> {
    if updated == 1 {
        Ok(())
    } else {
        Err(anyhow!(
            "midout_job_state has no row with id = 1; apply schema/migrations/2026-12-02_midout.sql"
        ))
    }
}

/// The chunks holding a field with a middle-out submission whose id is in
/// `(after_id, up_to_id]`, read by the submissions' primary key.
pub fn chunks_with_new_midout_submissions(
    conn: &mut PgConnection,
    after_id: i64,
    up_to_id: i64,
) -> Result<Vec<u32>> {
    diesel::sql_query(
        "SELECT DISTINCT f.chunk_id AS id
         FROM midout_submissions s JOIN midout_fields f ON f.id = s.field_id
         WHERE s.id > $1 AND s.id <= $2
         ORDER BY 1",
    )
    .bind::<BigInt, _>(after_id)
    .bind::<BigInt, _>(up_to_id)
    .load::<ChunkRow>(conn)
    .map_err(|e| anyhow!("{e}"))?
    .into_iter()
    .map(|r| conversions::i32_to_u32(r.id))
    .collect()
}

/// Every middle-out chunk's id.
pub fn all_midout_chunks(conn: &mut PgConnection) -> Result<Vec<u32>> {
    diesel::sql_query("SELECT id FROM midout_chunks ORDER BY id")
        .load::<ChunkRow>(conn)
        .map_err(|e| anyhow!("{e}"))?
        .into_iter()
        .map(|r| conversions::i32_to_u32(r.id))
        .collect()
}

/// What [`recompute_midout_chunks`] changed.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MidoutProgress {
    pub chunks_recomputed: usize,
    pub chunks_updated: usize,
    pub bases_updated: usize,
    /// The chunks among those recomputed whose fields do not hold their
    /// range (or that have no fields), reported as not searched.
    pub incomplete: Vec<IncompleteChunk>,
}

/// A middle-out chunk whose fields do not add up to its `range_size`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncompleteChunk {
    pub chunk_id: u32,
    pub base: u32,
    /// How many fields the chunk has.
    pub fields: i64,
    /// The `n_count` of those fields, summed (decimal).
    pub n_count: String,
    /// The chunk's `range_size` (decimal).
    pub range_size: String,
}

impl std::fmt::Display for IncompleteChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.fields == 0 {
            write!(
                f,
                "middle-out chunk {} of base {} has no fields (its range holds {} n); it is reported as not searched",
                self.chunk_id, self.base, self.range_size
            )
        } else {
            write!(
                f,
                "middle-out chunk {} of base {}: its {} fields hold {} n, its range {}; it is reported as not searched",
                self.chunk_id, self.base, self.fields, self.n_count, self.range_size
            )
        }
    }
}

/// Each of the chunks `$1` with its fields' statistics. A chunk counts as
/// searched only when its fields hold exactly its `range_size` n: one whose
/// fields do not (a field deleted or added by hand), or that has none, gets
/// `minimum_cl` 0, and its `checked_niceonly` / `checked_twice` are those of
/// the fields it has, at most its `range_size`.
const CHUNK_STATS: &str = "
    WITH s0 AS (
        SELECT c.id AS chunk_id, c.base_id, c.range_size,
               COUNT(f.id) AS fields,
               COALESCE(SUM(f.n_count), 0) AS n_count,
               COALESCE(SUM(f.n_count) FILTER (WHERE f.check_level >= 1), 0) AS checked_niceonly,
               COALESCE(SUM(f.n_count) FILTER (WHERE f.check_level >= 2), 0) AS checked_twice,
               COALESCE(MIN(f.check_level), 0) AS minimum_cl
        FROM midout_chunks c LEFT JOIN midout_fields f ON f.chunk_id = c.id
        WHERE c.id = ANY($1)
        GROUP BY c.id
    ),
    s AS (
        SELECT chunk_id, base_id, range_size, fields, n_count,
               fields > 0 AND n_count = range_size AS whole,
               LEAST(checked_niceonly, range_size) AS checked_niceonly,
               LEAST(checked_twice, range_size) AS checked_twice,
               CASE WHEN fields > 0 AND n_count = range_size THEN minimum_cl ELSE 0 END AS minimum_cl
        FROM s0
    )";

#[derive(QueryableByName)]
struct IncompleteRow {
    #[diesel(sql_type = Integer)]
    chunk_id: i32,
    #[diesel(sql_type = Integer)]
    base_id: i32,
    #[diesel(sql_type = BigInt)]
    fields: i64,
    #[diesel(sql_type = Text)]
    n_count: String,
    #[diesel(sql_type = Text)]
    range_size: String,
}

/// The chunks that have no field at all. The incremental jobs recompute
/// them every run, as no submission ever points at them.
pub fn chunks_without_fields(conn: &mut PgConnection) -> Result<Vec<u32>> {
    diesel::sql_query(
        "SELECT c.id FROM midout_chunks c
         WHERE NOT EXISTS (SELECT 1 FROM midout_fields f WHERE f.chunk_id = c.id)
         ORDER BY c.id",
    )
    .load::<ChunkRow>(conn)
    .map_err(|e| anyhow!("{e}"))?
    .into_iter()
    .map(|r| conversions::i32_to_u32(r.id))
    .collect()
}

/// Recompute the statistics of `chunk_ids` from their fields (one
/// `GROUP BY` over each chunk's fields, through `idx_midout_fields_chunk`),
/// then the `bases.checked_niceonly` and `minimum_cl` of their bases from
/// all of those bases' chunks, in one transaction. Only rows whose values
/// change are written. A chunk whose fields do not hold its range is
/// reported as not searched and listed in [`MidoutProgress::incomplete`]
/// (see [`CHUNK_STATS`]); its base's `minimum_cl` follows.
pub fn recompute_midout_chunks(
    conn: &mut PgConnection,
    chunk_ids: &[u32],
) -> Result<MidoutProgress> {
    if chunk_ids.is_empty() {
        return Ok(MidoutProgress::default());
    }
    let ids = chunk_ids
        .iter()
        .map(|&id| conversions::u32_to_i32(id))
        .collect::<Result<Vec<i32>>>()?;
    conn.transaction::<_, anyhow::Error, _>(|conn| {
        let incomplete = diesel::sql_query(format!(
            "{CHUNK_STATS}
             SELECT chunk_id, base_id, fields, n_count::text AS n_count, range_size::text AS range_size
             FROM s WHERE NOT whole ORDER BY chunk_id"
        ))
        .bind::<Array<Integer>, _>(&ids)
        .load::<IncompleteRow>(conn)?
        .into_iter()
        .map(|r| {
            Ok(IncompleteChunk {
                chunk_id: conversions::i32_to_u32(r.chunk_id)?,
                base: conversions::i32_to_u32(r.base_id)?,
                fields: r.fields,
                n_count: r.n_count,
                range_size: r.range_size,
            })
        })
        .collect::<Result<Vec<_>>>()?;
        let chunks_updated = diesel::sql_query(format!(
            "{CHUNK_STATS}
             UPDATE midout_chunks c
             SET checked_niceonly = s.checked_niceonly,
                 checked_twice = s.checked_twice,
                 minimum_cl = s.minimum_cl
             FROM s
             WHERE c.id = s.chunk_id
               AND (c.checked_niceonly, c.checked_twice, c.minimum_cl)
                   IS DISTINCT FROM (s.checked_niceonly, s.checked_twice, s.minimum_cl)"
        ))
        .bind::<Array<Integer>, _>(&ids)
        .execute(conn)?;
        let bases_updated = diesel::sql_query(
            "UPDATE bases b
             SET checked_niceonly = t.checked_niceonly, minimum_cl = t.minimum_cl
             FROM (
                 SELECT base_id, SUM(checked_niceonly) AS checked_niceonly,
                        MIN(minimum_cl) AS minimum_cl
                 FROM midout_chunks
                 WHERE base_id IN (SELECT base_id FROM midout_chunks WHERE id = ANY($1))
                 GROUP BY base_id
             ) t
             WHERE b.id = t.base_id
               AND (b.checked_niceonly, b.minimum_cl)
                   IS DISTINCT FROM (t.checked_niceonly, t.minimum_cl)",
        )
        .bind::<Array<Integer>, _>(&ids)
        .execute(conn)?;
        Ok(MidoutProgress {
            chunks_recomputed: ids.len(),
            chunks_updated,
            bases_updated,
            incomplete,
        })
    })
}

/// Count the middle-out submissions that arrived since the last run into
/// the daily totals: every qualified one with an id above the cursor and at
/// most `up_to_id`, in windows of at most `max_window` ids, each committed
/// together with the cursor, so every submission is counted exactly once
/// however a run ends. Returns the windows added as `(after_id, up_to_id)`.
///
/// Changes to submissions already counted (a disqualification) are seen
/// only by `--full`, as for the n-range totals.
pub fn update_midout_totals(
    conn: &mut PgConnection,
    up_to_id: i64,
    max_window: i64,
) -> Result<Vec<(i64, i64)>> {
    ensure!(max_window > 0, "a window of {max_window} ids");
    let mut windows = Vec::new();
    loop {
        let window = conn.transaction::<_, anyhow::Error, _>(|conn| {
            let after = get_midout_cursor(conn)?;
            if after >= up_to_id {
                return Ok(None);
            }
            let up_to = up_to_id.min(after.saturating_add(max_window));
            // A nested loop over the two primary keys, as for the n-range
            // totals. `SET LOCAL` ends with the transaction.
            conn.batch_execute(
                "SET LOCAL enable_hashjoin = off; SET LOCAL enable_mergejoin = off",
            )?;
            diesel::sql_query(ADD_MIDOUT_TO_TOTALS)
                .bind::<BigInt, _>(after)
                .bind::<BigInt, _>(up_to)
                .execute(conn)?;
            set_midout_cursor(conn, up_to)?;
            Ok(Some((after, up_to)))
        })?;
        match window {
            Some(w) => windows.push(w),
            None => return Ok(windows),
        }
    }
}

/// Re-add every middle-out submission up to the cursor `up_to` to the daily
/// totals; the cursor is unchanged. Only for `cache::rebuild_search_totals`,
/// inside its transaction, which has read `up_to` with
/// [`get_midout_cursor`] (taking its lock) before deleting every daily
/// total. Returns `up_to`.
pub fn readd_midout_totals(conn: &mut PgConnection, up_to: i64) -> Result<i64> {
    diesel::sql_query(ADD_MIDOUT_TO_TOTALS)
        .bind::<BigInt, _>(0)
        .bind::<BigInt, _>(up_to)
        .execute(conn)
        .map_err(|e| anyhow!("{e}"))?;
    Ok(up_to)
}

/// How many items a findings line lists.
pub const FINDINGS_LISTED: i64 = 20;

/// The list of up to [`FINDINGS_LISTED`] items of `n`, ending in `...` when
/// there are more.
fn listed(n: i64, items: &[String], sep: &str) -> String {
    let more = if n > i64::try_from(items.len()).unwrap_or(i64::MAX) {
        ", ..."
    } else {
        ""
    };
    format!("[{}{more}]", items.join(sep))
}

/// The standing totals over the whole middle-out tables, printed once per
/// run as a plain (INFO) line: see [`midout_totals`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MidoutTotals {
    /// Fields with a check that disagrees with their canon.
    pub disagreeing_fields: i64,
    /// Submissions that report nice numbers.
    pub numbers_submissions: i64,
    /// Fields at level 1 or more without their canon row (no canon id, or
    /// one that no submission has), and the first [`FINDINGS_LISTED`] ids.
    pub missing_canon_fields: i64,
    pub missing_canon_field_ids: Vec<i64>,
}

impl MidoutTotals {
    /// The INFO line.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "Middle-out totals: {} fields whose check disagrees with the canon; {} submissions with nice numbers; {} searched fields whose canon row is missing.",
            self.disagreeing_fields, self.numbers_submissions, self.missing_canon_fields
        )
    }

    /// The ERROR line while a searched field has no canon row, `None`
    /// otherwise. Unlike a disagreement or a nice number, which stay in the
    /// tables for good and are reported once, this is a state that an
    /// operator's edit made and that resetting the field clears; it is
    /// printed every run until then, as is an incomplete chunk.
    #[must_use]
    pub fn missing_canon_line(&self) -> Option<String> {
        (self.missing_canon_fields > 0).then(|| {
            let ids: Vec<String> = self
                .missing_canon_field_ids
                .iter()
                .map(ToString::to_string)
                .collect();
            format!(
                "ERROR: {} middle-out fields are recorded as searched but their canon row is missing {}; reset them (see the operator notes).",
                self.missing_canon_fields,
                listed(self.missing_canon_fields, &ids, ", ")
            )
        })
    }
}

#[derive(QueryableByName)]
struct FindingIds {
    #[diesel(sql_type = BigInt)]
    n: i64,
    #[diesel(sql_type = Array<BigInt>)]
    ids: Vec<i64>,
}

#[derive(QueryableByName)]
struct CountRow {
    #[diesel(sql_type = BigInt)]
    n: i64,
}

/// Read the standing totals: fields with a disagreeing check (the partial
/// index `idx_midout_submissions_disagree`), submissions with nice numbers
/// (`idx_midout_submissions_numbers`), and searched fields without their
/// canon row (one pass over the searched fields).
pub fn midout_totals(conn: &mut PgConnection) -> Result<MidoutTotals> {
    let disagree: CountRow = diesel::sql_query(
        "SELECT COUNT(DISTINCT field_id) AS n FROM midout_submissions WHERE matches_canon = false",
    )
    .get_result(conn)
    .map_err(|e| anyhow!("{e}"))?;
    let numbers: CountRow =
        diesel::sql_query("SELECT COUNT(*) AS n FROM midout_submissions WHERE numbers <> '[]'")
            .get_result(conn)
            .map_err(|e| anyhow!("{e}"))?;
    let missing: FindingIds = diesel::sql_query(format!(
        "SELECT COUNT(*) AS n, COALESCE((array_agg(id ORDER BY id))[1:{FINDINGS_LISTED}], '{{}}') AS ids
         FROM midout_fields f
         WHERE f.check_level >= 1
           AND NOT EXISTS (SELECT 1 FROM midout_submissions s WHERE s.id = f.canon_submission_id)"
    ))
    .get_result(conn)
    .map_err(|e| anyhow!("{e}"))?;
    Ok(MidoutTotals {
        disagreeing_fields: disagree.n,
        numbers_submissions: numbers.n,
        missing_canon_fields: missing.n,
        missing_canon_field_ids: missing.ids,
    })
}

/// The findings of the submissions a run has not reported before: those
/// with ids in `(after, up_to]`. See [`report_new_midout_findings`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NewMidoutFindings {
    pub after: i64,
    pub up_to: i64,
    /// Checks that disagree with their canon: how many, and the first
    /// [`FINDINGS_LISTED`] as `(submission id, base, field id, the field's
    /// canon submission id)`.
    pub disagreements: i64,
    pub disagreement_list: Vec<(i64, i32, i64, Option<i64>)>,
    /// Submissions that report nice numbers: how many, and the first
    /// [`FINDINGS_LISTED`] as `(submission id, base, field id, numbers as
    /// stored)`. The API refuses more than 64 numbers in a submission.
    pub numbers: i64,
    pub numbers_list: Vec<(i64, i32, i64, String)>,
}

impl NewMidoutFindings {
    /// The ERROR line for new disagreements and the WARN line for new nice
    /// numbers, each only when there is one; nothing else.
    #[must_use]
    pub fn lines(&self) -> Vec<String> {
        let scope = format!("submissions {} through {}", self.after + 1, self.up_to);
        let mut lines = Vec::new();
        if self.disagreements > 0 {
            let items: Vec<String> = self
                .disagreement_list
                .iter()
                .map(|(s, b, f, c)| {
                    let canon = c.map_or_else(|| "none".to_string(), |c| c.to_string());
                    format!("submission {s} (base {b}, field {f}, canon {canon})")
                })
                .collect();
            lines.push(format!(
                "ERROR: Middle-out, new since the last report ({scope}): {} checks disagree with their canon {}.",
                self.disagreements,
                listed(self.disagreements, &items, "; ")
            ));
        }
        if self.numbers > 0 {
            let items: Vec<String> = self
                .numbers_list
                .iter()
                .map(|(s, b, f, n)| format!("submission {s} (base {b}, field {f}): {n}"))
                .collect();
            lines.push(format!(
                "WARN: Middle-out, new since the last report ({scope}): {} submissions report nice numbers {}.",
                self.numbers,
                listed(self.numbers, &items, "; ")
            ));
        }
        lines
    }
}

/// The highest middle-out submission id below which every id is settled
/// (its transaction committed or rolled back), or `None` when that could
/// not be read within 2 s.
///
/// An id is taken from the sequence by the `INSERT`, which holds `ROW
/// EXCLUSIVE` on `midout_submissions` until its transaction ends. `SHARE`
/// waits for every such transaction, so the maximum read under it has no
/// lower id still to commit, and a report up to it never passes over a
/// submission that appears later. The lock is held only for that read (a
/// submission waits for it at most as long as the longest submission in
/// flight). An idle transaction holding the table (an operator's session)
/// would make this wait, and every submission queue behind it, so it gives
/// up after 2 s: the findings are then reported by the next run.
pub fn midout_findings_watermark(conn: &mut PgConnection) -> Result<Option<i64>> {
    let read = conn.transaction::<_, diesel::result::Error, _>(|conn| {
        conn.batch_execute(
            "SET LOCAL lock_timeout = '2s'; LOCK TABLE midout_submissions IN SHARE MODE",
        )?;
        diesel::sql_query("SELECT COALESCE(MAX(id), 0) AS id FROM midout_submissions")
            .get_result::<IdRow>(conn)
    });
    match read {
        Ok(row) => Ok(Some(row.id)),
        Err(e) if e.to_string().contains("lock timeout") => Ok(None),
        Err(e) => Err(anyhow!("{e}")),
    }
}

#[derive(QueryableByName)]
struct DisagreementRow {
    #[diesel(sql_type = BigInt)]
    id: i64,
    #[diesel(sql_type = Integer)]
    base_id: i32,
    #[diesel(sql_type = BigInt)]
    field_id: i64,
    #[diesel(sql_type = diesel::sql_types::Nullable<BigInt>)]
    canon: Option<i64>,
}

#[derive(QueryableByName)]
struct NumbersRow {
    #[diesel(sql_type = BigInt)]
    id: i64,
    #[diesel(sql_type = Integer)]
    base_id: i32,
    #[diesel(sql_type = BigInt)]
    field_id: i64,
    #[diesel(sql_type = Text)]
    numbers: String,
}

/// Report the findings of the submissions not reported before, once.
///
/// The cursor is `midout_job_state.last_reported_submission_id`: the
/// highest submission id whose findings a run has reported. It is not the
/// credit cursor `last_submission_id`, which stays
/// [`WATERMARK_SAFETY_MARGIN`](super::job_state::WATERMARK_SAFETY_MARGIN)
/// ids behind the newest submission, so a run's window above it holds the
/// same submissions again run after run.
///
/// In one transaction: lock the cursor, read the disagreeing checks and
/// the submissions with nice numbers with ids in `(cursor, up_to]`, hand
/// them to `report` (which prints them), then move the cursor to `up_to`.
/// `up_to` comes from [`midout_findings_watermark`]. A run that fails
/// before the commit (in `report` or after it) leaves the cursor where it
/// was, so the next run reports the same findings again: each is reported
/// at least once. Returns what was reported.
pub fn report_new_midout_findings(
    conn: &mut PgConnection,
    up_to: i64,
    report: impl FnOnce(&NewMidoutFindings) -> Result<()>,
) -> Result<NewMidoutFindings> {
    conn.transaction::<_, anyhow::Error, _>(|conn| {
        let after = diesel::sql_query(
            "SELECT last_reported_submission_id AS id FROM midout_job_state WHERE id = 1 FOR UPDATE",
        )
        .get_result::<IdRow>(conn)
        .optional()?
        .ok_or_else(|| {
            anyhow!(
                "midout_job_state has no row with id = 1; apply schema/migrations/2026-12-02_midout.sql"
            )
        })?
        .id;
        let mut new = NewMidoutFindings {
            after,
            up_to: up_to.max(after),
            ..NewMidoutFindings::default()
        };
        if up_to > after {
            let n: CountRow = diesel::sql_query(
                "SELECT COUNT(*) AS n FROM midout_submissions
                 WHERE id > $1 AND id <= $2 AND matches_canon = false",
            )
            .bind::<BigInt, _>(after)
            .bind::<BigInt, _>(up_to)
            .get_result(conn)?;
            new.disagreements = n.n;
            new.disagreement_list = diesel::sql_query(format!(
                "SELECT s.id, f.base_id, s.field_id, f.canon_submission_id AS canon
                 FROM midout_submissions s JOIN midout_fields f ON f.id = s.field_id
                 WHERE s.id > $1 AND s.id <= $2 AND s.matches_canon = false
                 ORDER BY s.id LIMIT {FINDINGS_LISTED}"
            ))
            .bind::<BigInt, _>(after)
            .bind::<BigInt, _>(up_to)
            .load::<DisagreementRow>(conn)?
            .into_iter()
            .map(|r| (r.id, r.base_id, r.field_id, r.canon))
            .collect();
            let n: CountRow = diesel::sql_query(
                "SELECT COUNT(*) AS n FROM midout_submissions
                 WHERE id > $1 AND id <= $2 AND numbers <> '[]'",
            )
            .bind::<BigInt, _>(after)
            .bind::<BigInt, _>(up_to)
            .get_result(conn)?;
            new.numbers = n.n;
            new.numbers_list = diesel::sql_query(format!(
                "SELECT s.id, f.base_id, s.field_id, s.numbers::text AS numbers
                 FROM midout_submissions s JOIN midout_fields f ON f.id = s.field_id
                 WHERE s.id > $1 AND s.id <= $2 AND s.numbers <> '[]'
                 ORDER BY s.id LIMIT {FINDINGS_LISTED}"
            ))
            .bind::<BigInt, _>(after)
            .bind::<BigInt, _>(up_to)
            .load::<NumbersRow>(conn)?
            .into_iter()
            .map(|r| (r.id, r.base_id, r.field_id, r.numbers))
            .collect();
        }
        report(&new)?;
        if up_to > after {
            diesel::sql_query(
                "UPDATE midout_job_state SET last_reported_submission_id = $1 WHERE id = 1",
            )
            .bind::<BigInt, _>(up_to)
            .execute(conn)?;
        }
        Ok(new)
    })
}
