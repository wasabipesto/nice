//! The middle-out tables (`schema/migrations/2026-12-02_midout.sql`): bases
//! searched by fields of a per-base coordinate `v`, their fields, claims and
//! submissions. Nothing here reads or writes the n-range tables.
//!
//! - [`insert_midout_base`], [`insert_midout_chunk`], [`insert_midout_fields`]:
//!   the rows a base needs before its first claim. Fields are checked against
//!   the base's coordinate (whole quanta, `n_count`) and against every field
//!   the base already has: overlaps are refused.
//! - [`try_claim_midout_field`]: the lowest `(base_id, id)` field at
//!   `check_level = 0` whose claim has aged out, read from the partial index
//!   `idx_midout_fields_cl0`; the walk passes only the live claims at the
//!   front of that index.
//! - [`submit_midout`]: one transaction per submission, every refusal of the
//!   endpoint, and the canon or check it records.

#![allow(clippy::cast_precision_loss)]

use super::*;
use crate::midout::validate::{FieldRow, SubmissionBody, SubmittedResult, check_against_field};
use crate::midout::wire::{CoordClaim, ReplyStatus};
use anyhow::ensure;
use diesel::sql_types::{Array, Integer, Numeric, Timestamptz};

table! {
    midout_bases (base_id) {
        base_id -> Integer,
        coordinate -> Varchar,
    }
}

table! {
    midout_chunks (id) {
        id -> Integer,
        base_id -> Integer,
        range_start -> Numeric,
        range_end -> Numeric,
        range_size -> Numeric,
        checked_niceonly -> Numeric,
        checked_twice -> Numeric,
        minimum_cl -> Integer,
    }
}

table! {
    midout_fields (id) {
        id -> BigInt,
        base_id -> Integer,
        coordinate -> Varchar,
        chunk_id -> Integer,
        v_start -> Numeric,
        v_size -> Numeric,
        n_count -> Numeric,
        check_level -> Integer,
        last_claim_time -> Nullable<Timestamptz>,
        canon_submission_id -> Nullable<BigInt>,
    }
}

table! {
    midout_claims (id) {
        id -> BigInt,
        field_id -> BigInt,
        claim_time -> Timestamptz,
        user_ip -> Varchar,
    }
}

table! {
    midout_submissions (id) {
        id -> BigInt,
        claim_id -> BigInt,
        field_id -> BigInt,
        submit_time -> Timestamptz,
        elapsed_secs -> Float,
        username -> Varchar,
        user_ip -> Varchar,
        client_version -> Varchar,
        disqualified -> Bool,
        numbers -> Jsonb,
        shape -> Varchar,
        survivors -> BigInt,
        checked -> BigInt,
        slices -> BigInt,
        matches_canon -> Nullable<Bool>,
        telemetry -> Nullable<Jsonb>,
    }
}

table! {
    midout_job_state (id) {
        id -> Integer,
        last_submission_id -> BigInt,
        last_reported_submission_id -> BigInt,
    }
}

/// How many rows one insert statement writes (six bound values per field
/// row, under PostgreSQL's 65,535 parameters).
const INSERT_BATCH: usize = 10_000;

/// A middle-out field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MidoutFieldRecord {
    pub field_id: u128,
    pub base: u32,
    pub coordinate: String,
    pub chunk_id: u32,
    pub v_start: u128,
    pub v_size: u128,
    pub n_count: u128,
    /// 0 unsearched, 1 searched once, 2 a second, agreeing search.
    pub check_level: u8,
    pub last_claim_time: Option<DateTime<Utc>>,
    pub canon_submission_id: Option<u128>,
}

impl MidoutFieldRecord {
    /// The field's identity, as a submission must repeat it.
    #[must_use]
    pub fn row(&self) -> FieldRow {
        FieldRow {
            base: self.base,
            coordinate: self.coordinate.clone(),
            v_start: self.v_start,
            v_size: self.v_size,
            n_count: self.n_count,
        }
    }

    /// The claim that hands this field out under `claim_id`: `range_*` in
    /// `v`, `range_size` the field's count of `n`.
    #[must_use]
    pub fn claim(&self, claim_id: u128) -> CoordClaim {
        CoordClaim {
            claim_id,
            base: self.base,
            range_start: self.v_start,
            range_end: self.v_start + self.v_size,
            range_size: self.n_count,
            coordinate: self.coordinate.clone(),
        }
    }
}

/// A middle-out claim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MidoutClaimRecord {
    pub claim_id: u128,
    pub field_id: u128,
    pub claim_time: DateTime<Utc>,
    pub user_ip: String,
}

/// An accepted middle-out submission.
#[derive(Debug, Clone, PartialEq)]
pub struct MidoutSubmissionRecord {
    pub submission_id: u128,
    pub claim_id: u128,
    pub field_id: u128,
    pub submit_time: DateTime<Utc>,
    pub elapsed_secs: f32,
    pub user_ip: String,
    pub disqualified: bool,
    pub result: SubmittedResult,
    /// `None` on the canon; `Some(false)` is a recorded disagreement.
    pub matches_canon: Option<bool>,
    pub telemetry: Option<Value>,
}

#[derive(Queryable, QueryableByName)]
#[diesel(table_name = midout_fields)]
struct FieldPrivate {
    id: i64,
    base_id: i32,
    coordinate: String,
    chunk_id: i32,
    v_start: BigDecimal,
    v_size: BigDecimal,
    n_count: BigDecimal,
    check_level: i32,
    last_claim_time: Option<DateTime<Utc>>,
    canon_submission_id: Option<i64>,
}

#[derive(Insertable)]
#[diesel(table_name = midout_fields)]
struct FieldPrivateNew {
    base_id: i32,
    coordinate: String,
    chunk_id: i32,
    v_start: BigDecimal,
    v_size: BigDecimal,
    n_count: BigDecimal,
}

#[derive(Queryable)]
#[diesel(table_name = midout_claims)]
struct ClaimPrivate {
    id: i64,
    field_id: i64,
    claim_time: DateTime<Utc>,
    user_ip: String,
}

#[derive(Queryable)]
#[diesel(table_name = midout_submissions)]
struct SubmissionPrivate {
    id: i64,
    claim_id: i64,
    field_id: i64,
    submit_time: DateTime<Utc>,
    elapsed_secs: f32,
    username: String,
    user_ip: String,
    client_version: String,
    disqualified: bool,
    numbers: Value,
    shape: String,
    survivors: i64,
    checked: i64,
    slices: i64,
    matches_canon: Option<bool>,
    telemetry: Option<Value>,
}

#[derive(Insertable)]
#[diesel(table_name = midout_submissions)]
struct SubmissionPrivateNew {
    claim_id: i64,
    field_id: i64,
    elapsed_secs: f32,
    username: String,
    user_ip: String,
    client_version: String,
    numbers: Value,
    shape: String,
    survivors: i64,
    checked: i64,
    slices: i64,
    matches_canon: Option<bool>,
    telemetry: Option<Value>,
}

fn field_to_public(p: FieldPrivate) -> Result<MidoutFieldRecord> {
    use conversions::*;
    Ok(MidoutFieldRecord {
        field_id: i64_to_u128(p.id)?,
        base: i32_to_u32(p.base_id)?,
        coordinate: p.coordinate,
        chunk_id: i32_to_u32(p.chunk_id)?,
        v_start: bigdec_to_u128(p.v_start)?,
        v_size: bigdec_to_u128(p.v_size)?,
        n_count: bigdec_to_u128(p.n_count)?,
        check_level: i32_to_u8(p.check_level)?,
        last_claim_time: p.last_claim_time,
        canon_submission_id: p.canon_submission_id.map(i64_to_u128).transpose()?,
    })
}

fn claim_to_public(p: ClaimPrivate) -> Result<MidoutClaimRecord> {
    use conversions::*;
    Ok(MidoutClaimRecord {
        claim_id: i64_to_u128(p.id)?,
        field_id: i64_to_u128(p.field_id)?,
        claim_time: p.claim_time,
        user_ip: p.user_ip,
    })
}

/// Nice numbers are stored as decimal strings, as the wire carries them
/// (base-64 numbers are past 2^64, where JSON numbers lose precision).
fn numbers_to_json(numbers: &[u128]) -> Value {
    Value::Array(
        numbers
            .iter()
            .map(|n| Value::String(n.to_string()))
            .collect(),
    )
}

fn numbers_of_json(v: &Value) -> Result<Vec<u128>> {
    let Value::Array(items) = v else {
        bail!("stored numbers are not a list: {v}");
    };
    items
        .iter()
        .map(|x| {
            x.as_str()
                .and_then(|s| s.parse::<u128>().ok())
                .ok_or_else(|| anyhow!("stored number {x} is not a decimal string"))
        })
        .collect()
}

fn submission_to_public(p: SubmissionPrivate) -> Result<MidoutSubmissionRecord> {
    use conversions::*;
    let counter = |x: i64| u64::try_from(x).map_err(|_| anyhow!("negative counter {x}"));
    Ok(MidoutSubmissionRecord {
        submission_id: i64_to_u128(p.id)?,
        claim_id: i64_to_u128(p.claim_id)?,
        field_id: i64_to_u128(p.field_id)?,
        submit_time: p.submit_time,
        elapsed_secs: p.elapsed_secs,
        user_ip: p.user_ip,
        disqualified: p.disqualified,
        result: SubmittedResult {
            username: p.username,
            client_version: p.client_version,
            nice_numbers: numbers_of_json(&p.numbers)?,
            shape: p.shape,
            survivors: counter(p.survivors)?,
            checked: counter(p.checked)?,
            slices: counter(p.slices)?,
        },
        matches_canon: p.matches_canon,
        telemetry: p.telemetry,
    })
}

/// Mark `base` as searched by middle-out fields of `coordinate` (an id
/// `midout:K0,K1,Q0`). The base's `bases` row must exist.
pub fn insert_midout_base(conn: &mut PgConnection, base: u32, coordinate: &str) -> Result<()> {
    let row = (
        midout_bases::base_id.eq(conversions::u32_to_i32(base)?),
        midout_bases::coordinate.eq(coordinate),
    );
    diesel::insert_into(midout_bases::table)
        .values(row)
        .execute(conn)
        .map_err(|e| anyhow!("{e}"))?;
    Ok(())
}

/// Add a progress chunk to a middle-out base (ranges in `v`, `range_size`
/// the count of `n`); its id.
pub fn insert_midout_chunk(
    conn: &mut PgConnection,
    base: u32,
    range_start: u128,
    range_end: u128,
    range_size: u128,
) -> Result<u32> {
    use conversions::*;
    let row = (
        midout_chunks::base_id.eq(u32_to_i32(base)?),
        midout_chunks::range_start.eq(u128_to_bigdec(range_start)?),
        midout_chunks::range_end.eq(u128_to_bigdec(range_end)?),
        midout_chunks::range_size.eq(u128_to_bigdec(range_size)?),
    );
    let id: i32 = diesel::insert_into(midout_chunks::table)
        .values(row)
        .returning(midout_chunks::id)
        .get_result(conn)
        .map_err(|e| anyhow!("{e}"))?;
    i32_to_u32(id)
}

#[derive(QueryableByName)]
struct Overlap {
    #[diesel(sql_type = Numeric)]
    new_start: BigDecimal,
    #[diesel(sql_type = Numeric)]
    old_start: BigDecimal,
    #[diesel(sql_type = Numeric)]
    old_size: BigDecimal,
}

/// Add fields `(v_start, v_size)` to a middle-out base, in `chunk_id` (a
/// chunk of the same base); how many were written. As
/// `insert_midout_field_rows` with one chunk for every field.
pub fn insert_midout_fields(
    conn: &mut PgConnection,
    base: u32,
    chunk_id: u32,
    fields: &[(u128, u128)],
) -> Result<usize> {
    let rows: Vec<(u32, u128, u128)> = fields.iter().map(|&(s, z)| (chunk_id, s, z)).collect();
    insert_midout_field_rows(conn, base, &rows)
}

/// Add fields `(chunk_id, v_start, v_size)` to a middle-out base; how many
/// were written. One transaction: either every field is written or none.
///
/// Each field is checked against the base's coordinate (whole quanta inside
/// it; `n_count` is computed from it), must lie inside its chunk (a chunk
/// of the same base), and is refused if it overlaps another of the list or
/// any field the base already has. The base's `midout_bases` row is locked
/// meanwhile, so two inserts for one base cannot both pass the overlap
/// check. Rows are written in batches of [`INSERT_BATCH`].
fn insert_midout_field_rows(
    conn: &mut PgConnection,
    base: u32,
    fields: &[(u32, u128, u128)],
) -> Result<usize> {
    use conversions::*;
    let base_i = u32_to_i32(base)?;
    conn.transaction::<_, anyhow::Error, _>(|conn| {
        let coordinate: String = midout_bases::table
            .find(base_i)
            .select(midout_bases::coordinate)
            .for_update()
            .first(conn)
            .optional()?
            .ok_or_else(|| anyhow!("base {base} is not a middle-out base"))?;
        let (k0, k1, q0) = crate::midout::wire::parse_coordinate_id(&coordinate)?;
        let coord = crate::midout::coord::Coord::with_digits(base, k0, k1, q0)?;
        let chunk_ranges: std::collections::HashMap<u32, (u128, u128)> = midout_chunks::table
            .filter(midout_chunks::base_id.eq(base_i))
            .select((
                midout_chunks::id,
                midout_chunks::range_start,
                midout_chunks::range_end,
            ))
            .load::<(i32, BigDecimal, BigDecimal)>(conn)?
            .into_iter()
            .map(|(id, s, e)| Ok((i32_to_u32(id)?, (bigdec_to_u128(s)?, bigdec_to_u128(e)?))))
            .collect::<Result<_>>()?;

        let mut sorted: Vec<(u128, u128, u32)> =
            fields.iter().map(|&(c, s, z)| (s, z, c)).collect();
        sorted.sort_unstable();
        // Every field whole quanta inside the coordinate and inside its
        // chunk; its count of n.
        let rows = sorted
            .iter()
            .map(|&(v_start, v_size, chunk_id)| {
                let n_count = coord.n_count(v_start, v_size)?;
                let Some(&(c_start, c_end)) = chunk_ranges.get(&chunk_id) else {
                    bail!("no middle-out chunk {chunk_id} in base {base}");
                };
                ensure!(
                    c_start <= v_start && v_start + v_size <= c_end,
                    "middle-out field [{v_start}, +{v_size}) is not inside its chunk {chunk_id} [{c_start}, {c_end})"
                );
                Ok(FieldPrivateNew {
                    base_id: base_i,
                    coordinate: coordinate.clone(),
                    chunk_id: u32_to_i32(chunk_id)?,
                    v_start: u128_to_bigdec(v_start)?,
                    v_size: u128_to_bigdec(v_size)?,
                    n_count: u128_to_bigdec(n_count)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        for w in sorted.windows(2) {
            ensure!(
                w[0].0 + w[0].1 <= w[1].0,
                "middle-out fields [{}, +{}) and [{}, +{}) overlap",
                w[0].0,
                w[0].1,
                w[1].0,
                w[1].1
            );
        }

        // Fields never overlap, so the existing field that starts last
        // before a new one ends is the only one that can reach into it.
        for batch in sorted.chunks(INSERT_BATCH) {
            let starts = batch
                .iter()
                .map(|f| u128_to_bigdec(f.0))
                .collect::<Result<Vec<_>>>()?;
            let ends = batch
                .iter()
                .map(|f| u128_to_bigdec(f.0 + f.1))
                .collect::<Result<Vec<_>>>()?;
            let hit: Option<Overlap> = diesel::sql_query(
                "SELECT n.s AS new_start, p.v_start AS old_start, p.v_size AS old_size
                 FROM unnest($2::numeric[], $3::numeric[]) AS n(s, e)
                 CROSS JOIN LATERAL (
                     SELECT v_start, v_size FROM midout_fields f
                     WHERE f.base_id = $1 AND f.v_start < n.e
                     ORDER BY f.v_start DESC LIMIT 1
                 ) p
                 WHERE p.v_start + p.v_size > n.s
                 LIMIT 1",
            )
            .bind::<Integer, _>(base_i)
            .bind::<Array<Numeric>, _>(starts)
            .bind::<Array<Numeric>, _>(ends)
            .get_result(conn)
            .optional()?;
            if let Some(o) = hit {
                bail!(
                    "middle-out field at v_start {} overlaps the field [{}, +{}) of base {base}",
                    o.new_start,
                    o.old_start,
                    o.old_size
                );
            }
        }

        let mut written = 0;
        for batch in rows.chunks(INSERT_BATCH) {
            written += diesel::insert_into(midout_fields::table)
                .values(batch)
                .execute(conn)?;
        }
        Ok(written)
    })
}

/// How many progress chunks a middle-out base is divided into (fewer when
/// it has fewer fields), as `generate_chunks` does for n-range bases.
pub const MIDOUT_TARGET_CHUNKS: u128 = 100;

/// A progress chunk of a middle-out base: `[v_start, v_end)` and its count
/// of n.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MidoutChunkPlan {
    pub v_start: u128,
    pub v_end: u128,
    pub n_count: u128,
}

/// Every row of a middle-out base: its chunks, and one field of one quantum
/// for every value of the coordinate's fixed digits, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MidoutBasePlan {
    pub chunks: Vec<MidoutChunkPlan>,
    /// `(index into chunks, v_start, v_size)`.
    pub fields: Vec<(usize, u128, u128)>,
}

/// The coordinate's own enumeration of its fields: quantum `t` is the field
/// `[start + t·q, + q)` for every `t` below `b^(k1 − q0)`, grouped into at
/// most [`MIDOUT_TARGET_CHUNKS`] chunks of consecutive fields.
///
/// Every field is checked: its fixed digits ([`Coord::field_digits`]) are
/// exactly `t`, it holds at least one n ([`Coord::n_count`]), and the
/// counts add up to the base's whole range.
///
/// # Errors
/// A check that fails.
pub fn plan_midout_base(coord: &crate::midout::coord::Coord) -> Result<MidoutBasePlan> {
    let q = coord.quantum();
    let nq = (coord.v_end() - coord.start()) / q;
    let n_chunks = nq.min(MIDOUT_TARGET_CHUNKS);
    let mut chunks = Vec::new();
    let mut fields = Vec::new();
    let mut total = 0u128;
    for i in 0..n_chunks {
        let (t0, t1) = (i * nq / n_chunks, (i + 1) * nq / n_chunks);
        let mut chunk_n = 0u128;
        for t in t0..t1 {
            let v_start = coord.start() + t * q;
            ensure!(
                coord.field_digits(v_start, q)? == (t..t + 1),
                "middle-out field {t} of base {} does not fix digits {t}",
                coord.b()
            );
            let n = coord.n_count(v_start, q)?;
            ensure!(
                n > 0,
                "middle-out field {t} of base {} holds no n",
                coord.b()
            );
            chunk_n += n;
            fields.push((chunks.len(), v_start, q));
        }
        let (v_start, v_end) = (coord.start() + t0 * q, coord.start() + t1 * q);
        ensure!(
            coord.n_count(v_start, v_end - v_start)? == chunk_n,
            "middle-out chunk {i} of base {}: its count is not its fields'",
            coord.b()
        );
        total += chunk_n;
        chunks.push(MidoutChunkPlan {
            v_start,
            v_end,
            n_count: chunk_n,
        });
    }
    ensure!(
        total == coord.end() - coord.start(),
        "middle-out base {}: the fields hold {total} n, the range {}",
        coord.b(),
        coord.end() - coord.start()
    );
    Ok(MidoutBasePlan { chunks, fields })
}

/// What [`insert_midout_base_rows`] wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MidoutBaseInserted {
    pub chunks: usize,
    pub fields: usize,
}

/// Write every row of a middle-out base under `coordinate` (an id
/// `midout:K0,K1,Q0`), in one transaction: its `bases` row (the n range)
/// and `midout_bases` row, its chunks, and its fields
/// ([`plan_midout_base`], written by `insert_midout_field_rows`).
///
/// Refused, with nothing written: a base that has a `bases` row but is not
/// a middle-out base; a middle-out base under another coordinate; a
/// middle-out base with chunks and no fields; and, as overlaps, any field
/// the base already has (so a second run).
///
/// # Errors
/// As above, a coordinate that is not valid for the base, or the database.
pub fn insert_midout_base_rows(
    conn: &mut PgConnection,
    base: u32,
    coordinate: &str,
) -> Result<MidoutBaseInserted> {
    use conversions::*;
    let (k0, k1, q0) = crate::midout::wire::parse_coordinate_id(coordinate)?;
    let coord = crate::midout::coord::Coord::with_digits(base, k0, k1, q0)?;
    ensure!(
        crate::midout::wire::coordinate_id(k0, k1, q0) == coordinate,
        "coordinate '{coordinate}' is not in its canonical form"
    );
    let base_i = u32_to_i32(base)?;
    conn.transaction::<_, anyhow::Error, _>(|conn| {
        let existing: Option<String> = midout_bases::table
            .find(base_i)
            .select(midout_bases::coordinate)
            .for_update()
            .first(conn)
            .optional()?;
        match existing {
            Some(c) if c != coordinate => bail!(
                "base {base} is a middle-out base under coordinate '{c}'; changing it to '{coordinate}' is refused"
            ),
            Some(_) => {
                // Chunks left without their fields (a partial removal by
                // hand) would be joined by a second set, and the base's
                // progress would sum both.
                #[derive(QueryableByName)]
                struct Rows {
                    #[diesel(sql_type = diesel::sql_types::BigInt)]
                    chunks: i64,
                    #[diesel(sql_type = diesel::sql_types::BigInt)]
                    fields: i64,
                }
                let rows = diesel::sql_query(
                    "SELECT (SELECT COUNT(*) FROM midout_chunks WHERE base_id = $1) AS chunks,
                            (SELECT COUNT(*) FROM midout_fields WHERE base_id = $1) AS fields",
                )
                .bind::<Integer, _>(base_i)
                .get_result::<Rows>(conn)?;
                ensure!(
                    rows.chunks == 0 || rows.fields > 0,
                    "base {base} has {} middle-out chunks and no fields; delete its chunks (and its midout_bases and bases rows) before inserting it again",
                    rows.chunks
                );
            }
            None => {
                #[derive(QueryableByName)]
                struct Count {
                    #[diesel(sql_type = diesel::sql_types::BigInt)]
                    n: i64,
                }
                let has_base = diesel::sql_query("SELECT COUNT(*) AS n FROM bases WHERE id = $1")
                    .bind::<Integer, _>(base_i)
                    .get_result::<Count>(conn)?
                    .n;
                ensure!(
                    has_base == 0,
                    "base {base} already exists and is not a middle-out base"
                );
                crate::db_util::bases::insert_base(
                    conn,
                    base,
                    crate::FieldSize::new(coord.start(), coord.end()),
                )?;
                insert_midout_base(conn, base, coordinate)?;
            }
        }
        let plan = plan_midout_base(&coord)?;
        let mut chunk_ids = Vec::with_capacity(plan.chunks.len());
        for c in &plan.chunks {
            chunk_ids.push(insert_midout_chunk(
                conn, base, c.v_start, c.v_end, c.n_count,
            )?);
        }
        let rows: Vec<(u32, u128, u128)> = plan
            .fields
            .iter()
            .map(|&(i, s, z)| (chunk_ids[i], s, z))
            .collect();
        let fields = insert_midout_field_rows(conn, base, &rows)?;
        Ok(MidoutBaseInserted {
            chunks: chunk_ids.len(),
            fields,
        })
    })
}

/// A middle-out field by id.
pub fn get_midout_field_by_id(
    conn: &mut PgConnection,
    field_id: u128,
) -> Result<MidoutFieldRecord> {
    let id = conversions::u128_to_i64(field_id)?;
    let row: FieldPrivate = midout_fields::table
        .find(id)
        .first(conn)
        .map_err(|e| anyhow!("{e}"))?;
    field_to_public(row)
}

/// Claim the next middle-out field: the lowest `(base_id, id)` at
/// `check_level = 0` that is unclaimed or whose claim is older than
/// `maximum_timestamp`. Records the claim in the same transaction. `None`
/// when no field is claimable (none inserted, all searched, or all held).
///
/// The select reads the partial index `idx_midout_fields_cl0` in its order,
/// so the rows it passes over are only the live claims at the index's
/// front. `SKIP LOCKED` lets concurrent claims pass each other's rows; the
/// lock is `FOR NO KEY UPDATE`, which the `UPDATE` takes anyway and which
/// does not conflict with the key-share locks of the foreign keys that
/// claims and submissions hold on the field.
pub fn try_claim_midout_field(
    conn: &mut PgConnection,
    maximum_timestamp: DateTime<Utc>,
    user_ip: &str,
) -> Result<Option<(MidoutClaimRecord, MidoutFieldRecord)>> {
    conn.transaction::<_, anyhow::Error, _>(|conn| {
        let field: Option<FieldPrivate> = diesel::sql_query(
            "WITH c AS (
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
        .bind::<Timestamptz, _>(maximum_timestamp)
        .get_result(conn)
        .optional()?;
        let Some(field) = field else {
            return Ok(None);
        };
        let claim: ClaimPrivate = diesel::insert_into(midout_claims::table)
            .values((
                midout_claims::field_id.eq(field.id),
                midout_claims::user_ip.eq(user_ip),
            ))
            .get_result(conn)?;
        Ok(Some((claim_to_public(claim)?, field_to_public(field)?)))
    })
}

/// What an accepted submission was recorded as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MidoutSubmitted {
    pub submission_id: u128,
    pub status: ReplyStatus,
    /// `None` for a canon or a resubmission; for a check, whether it agrees
    /// with the canon.
    pub matches_canon: Option<bool>,
    /// The field's base and id.
    pub base: u32,
    pub field_id: u128,
    /// For a check, the canon it was compared with: its submission id and
    /// result.
    pub canon: Option<(u128, SubmittedResult)>,
}

/// Why a submission was not recorded.
#[derive(Debug)]
pub enum MidoutSubmitError {
    /// The claim id is not a middle-out claim (404).
    UnknownClaim(u128),
    /// The body is not a search of the claim's field (422).
    NotTheField(String),
    /// The claim was submitted before with another result (409).
    Conflict(String),
    /// Stored data the server cannot read (500).
    Internal(String),
    /// The field is recorded as searched but its canon submission is gone
    /// (an operator's edit), so a further search cannot be compared with it
    /// (409: retrying cannot help).
    CanonMissing(String),
    /// The database failed; nothing was written (503).
    Database(anyhow::Error),
}

impl std::fmt::Display for MidoutSubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownClaim(id) => write!(f, "unknown claim {id}"),
            Self::NotTheField(m)
            | Self::Conflict(m)
            | Self::Internal(m)
            | Self::CanonMissing(m) => f.write_str(m),
            Self::Database(e) => write!(f, "database error: {e}"),
        }
    }
}

impl From<diesel::result::Error> for MidoutSubmitError {
    fn from(e: diesel::result::Error) -> Self {
        Self::Database(e.into())
    }
}

fn internal(e: impl std::fmt::Display) -> MidoutSubmitError {
    MidoutSubmitError::Internal(e.to_string())
}

/// Record a middle-out submission, in one transaction, after every check
/// of the endpoint that needs the database:
///
/// 1. the claim id is a middle-out claim, else [`MidoutSubmitError::UnknownClaim`];
/// 2. the body is a search of the claim's field ([`check_against_field`]),
///    else [`MidoutSubmitError::NotTheField`];
/// 3. a submission under the same claim before: the same result
///    ([`SubmittedResult::same`]) is `already_recorded` with the stored id,
///    another is [`MidoutSubmitError::Conflict`];
/// 4. a field at level 0 (also when its claim has expired): the canon, and
///    the field goes to level 1;
/// 5. a field searched before: a check, with `matches_canon` from
///    [`SubmittedResult::agrees`]; an agreeing check takes a level-1 field
///    to level 2. A field searched before whose canon row is missing is
///    [`MidoutSubmitError::CanonMissing`].
///
/// The field row is locked (`FOR NO KEY UPDATE`) before anything is read
/// about its submissions, so two submissions for one field are decided one
/// after the other: one canon per field, one accepted submission per claim.
#[allow(clippy::too_many_lines)]
pub fn submit_midout(
    conn: &mut PgConnection,
    body: &SubmissionBody,
    user_ip: &str,
) -> Result<MidoutSubmitted, MidoutSubmitError> {
    let Ok(claim_id) = i64::try_from(body.claim_id) else {
        return Err(MidoutSubmitError::UnknownClaim(body.claim_id));
    };
    conn.transaction::<_, MidoutSubmitError, _>(|conn| {
        let claim: Option<ClaimPrivate> =
            midout_claims::table.find(claim_id).first(conn).optional()?;
        let Some(claim) = claim else {
            return Err(MidoutSubmitError::UnknownClaim(body.claim_id));
        };
        let field: FieldPrivate = midout_fields::table
            .find(claim.field_id)
            .for_no_key_update()
            .first(conn)?;
        let field = field_to_public(field).map_err(internal)?;
        let row = field.row();
        let coord = row.coord().map_err(internal)?;
        check_against_field(body, &row, &coord).map_err(MidoutSubmitError::NotTheField)?;
        let result = SubmittedResult::of_body(body).map_err(internal)?;
        let counter = |name: &str, x: u64| {
            i64::try_from(x).map_err(|_| {
                MidoutSubmitError::NotTheField(format!(
                    "{name} {x} is past the largest stored counter"
                ))
            })
        };
        let (survivors, checked, slices) = (
            counter("survivors", result.survivors)?,
            counter("checked", result.checked)?,
            counter("slices", result.slices)?,
        );

        let prior: Option<SubmissionPrivate> = midout_submissions::table
            .filter(midout_submissions::claim_id.eq(claim_id))
            .first(conn)
            .optional()?;
        if let Some(prior) = prior {
            let prior = submission_to_public(prior).map_err(internal)?;
            return if prior.result.same(&result) {
                Ok(MidoutSubmitted {
                    submission_id: prior.submission_id,
                    status: ReplyStatus::AlreadyRecorded,
                    matches_canon: None,
                    base: field.base,
                    field_id: field.field_id,
                    canon: None,
                })
            } else {
                Err(MidoutSubmitError::Conflict(format!(
                    "claim {} was submitted before with another result (submission {})",
                    body.claim_id, prior.submission_id
                )))
            };
        }

        let canon = if field.check_level == 0 {
            None
        } else {
            let missing = |what: String| {
                MidoutSubmitError::CanonMissing(format!(
                    "field {} is recorded as searched (level {}) but {what}, so this search cannot be \
                     compared with it; nothing was recorded, and the field needs an operator to reset it",
                    field.field_id, field.check_level
                ))
            };
            let canon_id = field
                .canon_submission_id
                .ok_or_else(|| missing("it has no canon submission".to_string()))?;
            let canon_i = conversions::u128_to_i64(canon_id).map_err(internal)?;
            let canon: Option<SubmissionPrivate> = midout_submissions::table
                .find(canon_i)
                .first(conn)
                .optional()?;
            let canon = canon.ok_or_else(|| {
                missing(format!("its canon submission {canon_id} does not exist"))
            })?;
            Some(submission_to_public(canon).map_err(internal)?)
        };
        let matches_canon = canon.as_ref().map(|c| result.agrees(&c.result));

        let elapsed = (Utc::now() - claim.claim_time).num_milliseconds() as f32 / 1000f32;
        let new = SubmissionPrivateNew {
            claim_id,
            field_id: claim.field_id,
            elapsed_secs: elapsed,
            username: result.username.clone(),
            user_ip: user_ip.to_string(),
            client_version: result.client_version.clone(),
            numbers: numbers_to_json(&result.nice_numbers),
            shape: result.shape.clone(),
            survivors,
            checked,
            slices,
            matches_canon,
            telemetry: body.telemetry.clone(),
        };
        let submission_id: i64 = diesel::insert_into(midout_submissions::table)
            .values(&new)
            .returning(midout_submissions::id)
            .get_result(conn)?;

        let status = match matches_canon {
            None => {
                diesel::update(midout_fields::table.find(claim.field_id))
                    .set((
                        midout_fields::check_level.eq(1),
                        midout_fields::canon_submission_id.eq(Some(submission_id)),
                    ))
                    .execute(conn)?;
                ReplyStatus::Canon
            }
            Some(agrees) => {
                if agrees && field.check_level == 1 {
                    diesel::update(midout_fields::table.find(claim.field_id))
                        .set(midout_fields::check_level.eq(2))
                        .execute(conn)?;
                }
                ReplyStatus::Check
            }
        };
        Ok(MidoutSubmitted {
            submission_id: conversions::i64_to_u128(submission_id).map_err(internal)?,
            status,
            matches_canon,
            base: field.base,
            field_id: field.field_id,
            canon: canon.map(|c| (c.submission_id, c.result)),
        })
    })
}
