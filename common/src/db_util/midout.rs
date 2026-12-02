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

#![allow(clippy::cast_precision_loss)]

use super::*;
use crate::midout::wire::CoordClaim;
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
