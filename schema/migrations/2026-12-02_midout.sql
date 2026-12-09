-- Middle-out fields: ranges of a per-base coordinate v, not of n.
-- Apply manually; schema.sql has been updated to match.
--
-- Additive only: six new tables, one sequence, their indexes and read grants.
-- No existing table gains a column, constraint or index. The foreign keys to
-- `bases` lock that small table briefly, so apply this between scheduled
-- runs. Undo: drop the six tables (the sequence goes with midout_claims);
-- see below.
--
-- BEGIN OPERATOR NOTES (the same text as `insert_midout_fields.rs --help`)
-- OPERATING THE MIDDLE-OUT TABLES
--
-- Rollout, in this order:
-- 1. schema/migrations/2026-12-02_midout.sql, between scheduled jobs runs.
--    It gives up after 5 s rather than queue behind a jobs transaction
--    that writes `bases`; if it does, nothing has changed: apply it again.
-- 2. The API with /claim/midout and /submit/midout (204 until a base exists).
-- 3. The jobs binary with the middle-out pass, before any insertion.
-- 4. scripts/insert_midout_fields.rs for each base (64, then 65). It refuses
--    a base no client build searches unless given --any-coordinate.
-- 5. First claims from one machine; then the client release.
--
-- Undo, in the reverse order (B is the base). Clients may still be running,
-- so 0 comes first: it stops the claims on B, and 5 and 4 then lock B's
-- fields before deleting, so that no claim or submission can be added under
-- them and the claims' and submissions' foreign keys cannot fail.
-- 0. Close B to new claims:
--      UPDATE midout_fields SET last_claim_time = '9999-12-31'
--        WHERE base_id = B AND check_level = 0;
--    (A date far ahead, not 'infinity', which the API cannot read.) A claim
--    handed out before can still be submitted, and is recorded until
--    5 or 4 runs; one submitted while they run waits for them, then fails
--    (503, and 404 once retried: the client stops). To open B again:
--      UPDATE midout_fields SET last_claim_time = NULL
--        WHERE base_id = B AND check_level = 0;
-- 5. Claims and submissions of a base, and its fields back to unsearched,
--    after 0 (the fields stay closed):
--      BEGIN;
--      SELECT COUNT(*) FROM (SELECT 1 FROM midout_fields
--        WHERE base_id = B FOR UPDATE) AS locked;
--      DELETE FROM midout_submissions WHERE field_id IN
--        (SELECT id FROM midout_fields WHERE base_id = B);
--      DELETE FROM midout_claims WHERE field_id IN
--        (SELECT id FROM midout_fields WHERE base_id = B);
--      UPDATE midout_fields SET check_level = 0, canon_submission_id = NULL,
--        last_claim_time = '9999-12-31' WHERE base_id = B;
--      COMMIT;
--    then `just jobs-full`.
-- 4. A base's rows, with its claims and submissions, after 0:
--      BEGIN;
--      SELECT COUNT(*) FROM (SELECT 1 FROM midout_fields
--        WHERE base_id = B FOR UPDATE) AS locked;
--      DELETE FROM midout_submissions WHERE field_id IN
--        (SELECT id FROM midout_fields WHERE base_id = B);
--      DELETE FROM midout_claims WHERE field_id IN
--        (SELECT id FROM midout_fields WHERE base_id = B);
--      DELETE FROM midout_fields WHERE base_id = B;
--      DELETE FROM midout_chunks WHERE base_id = B;
--      DELETE FROM midout_bases WHERE base_id = B;
--      DELETE FROM bases WHERE id = B;
--      COMMIT;
--    then `just jobs-full`. Delete the chunks with the fields: the script
--    refuses a base that has chunks and no fields.
-- 3. The previous jobs binary, only once no middle-out rows remain (4 and 5
--    undone), then `just jobs-full`. A jobs binary from before the middle-out
--    pass must not run `--full` while middle-out rows exist: it rewrites
--    those bases' `bases` rows as unsearched (minimum_cl 255) and deletes
--    the middle-out credit.
-- 2. The previous API binary; middle-out clients then stop on 404.
-- 1. The tables, and the middle-out credit, once 4 is done for every base
--    (else the jobs take the bases left in `bases` for n-range bases):
--      BEGIN;
--      DROP TABLE midout_submissions, midout_claims, midout_fields,
--        midout_chunks, midout_bases, midout_job_state;
--      DELETE FROM cache_search_daily_totals WHERE search_mode = 'midout';
--      COMMIT;
--    then `just jobs-full`. The current jobs binary runs without the tables
--    (it warns and skips the middle-out pass).
--
-- Resetting a field (or a whole base: `WHERE base_id = B`) to unsearched:
--      UPDATE midout_fields SET check_level = 0, canon_submission_id = NULL,
--        last_claim_time = NULL WHERE id = F;
--    The chunk statistics and the base's row are recomputed only by
--    `just jobs-full`: run it afterwards. Reset a field before deleting its
--    canon submission, never after: a searched field without its canon row
--    is reported by the jobs at ERROR and refuses later submissions (409).
--
-- Disqualifying submissions (`UPDATE midout_submissions SET disqualified =
-- true WHERE ...`, then `just jobs-full`) removes their credit only: the
-- fields they searched stay searched. To also put the fields of a faulty
-- client version V back to unsearched, then run `just jobs-full`:
--      BEGIN;
--      UPDATE midout_fields f SET check_level = 0,
--        canon_submission_id = NULL, last_claim_time = NULL
--      FROM midout_submissions s
--      WHERE s.id = f.canon_submission_id AND s.client_version = 'V';
--      UPDATE midout_fields f SET check_level = 1
--      WHERE f.check_level = 2
--        AND NOT EXISTS (SELECT 1 FROM midout_submissions s
--          WHERE s.field_id = f.id AND s.matches_canon
--            AND s.client_version <> 'V' AND NOT s.disqualified);
--      COMMIT;
-- (The second statement takes back to level 1 every double-checked field
-- whose only agreeing checks came from V or were disqualified.)
--
-- What to watch: the API logs at ERROR a check that disagrees with its
-- canon, a submission for a field whose canon is missing, and a refused
-- body that reports nice numbers; at WARN every recorded nice number, every
-- canon with a zero counter at base 64 or above, and telemetry dropped for
-- a NUL in it. Of a request these lines copy at most 8 nice numbers (and
-- their count) and 64 characters of a string, as named fields after the
-- message. Each jobs run prints one "Middle-out totals" line; once, at
-- ERROR and WARN, the disagreements and nice numbers of the submissions
-- since the last run that reported (a run that fails before its end leaves
-- them to the next); and on every run, at ERROR until fixed, the searched
-- fields without their canon row and each chunk whose fields do not hold
-- its range.
--
-- Running the tests that need a database (on a scratch PostgreSQL built from
-- schema/schema.sql, never a shared one: the tests truncate and reset what
-- they use). Set NICE_TEST_DATABASE_URL to it, then
--   cargo test --release --workspace
--   cargo test --release -p nice_common --features database --test '*'
-- Without the variable those tests say they skip and pass. CI's test job
-- runs the default members (nice_client, nice_common) without a database,
-- so the API's and the jobs' tests run only this way. The client's tests
-- on a local stack (client/src/midout_route/tests/local_api.rs) also need
-- NICE_TEST_MIDOUT_DB, NICE_TEST_MIDOUT_API, NICE_TEST_MIDOUT_JOBS,
-- NICE_TEST_MIDOUT_API_BIN and NICE_TEST_MIDOUT_API_PORT, as that file
-- says.
-- END OPERATOR NOTES
--
-- midout_bases holds each middle-out base's coordinate (an id such as
-- 'midout:4,8,5'; its meaning lives in common/src/midout/coord.rs). The
-- composite foreign key from midout_fields refuses a coordinate change while
-- the base has any field.
--
-- midout_claims ids start at 10^15, far above any claims.id, so a midout claim
-- id posted to /submit is an unknown claim there, never another field's.

BEGIN;

-- The foreign keys to `bases` take a lock on it until COMMIT. Waiting for
-- it behind a jobs transaction that writes `bases` would also hold up every
-- later writer of `bases` queued behind this one, so give up after 5 s
-- instead: nothing is changed, and it can be applied again between runs.
SET LOCAL lock_timeout = '5s';

CREATE TABLE midout_bases (
    base_id INTEGER PRIMARY KEY REFERENCES bases(id),
    coordinate VARCHAR NOT NULL,
    UNIQUE (base_id, coordinate)
);

-- Progress rows, with the column names of `chunks`; ranges in v, and
-- range_size the count of n.
CREATE TABLE midout_chunks (
    id SERIAL PRIMARY KEY,
    base_id INTEGER NOT NULL REFERENCES midout_bases(base_id),
    range_start DECIMAL NOT NULL,
    range_end DECIMAL NOT NULL,
    range_size DECIMAL NOT NULL,
    checked_niceonly DECIMAL NOT NULL DEFAULT 0,
    checked_twice DECIMAL NOT NULL DEFAULT 0,
    minimum_cl INTEGER NOT NULL DEFAULT 0
);

-- check_level: 0 unsearched, 1 searched once, 2 a second, agreeing search.
CREATE TABLE midout_fields (
    id BIGSERIAL PRIMARY KEY,
    base_id INTEGER NOT NULL,
    coordinate VARCHAR NOT NULL,
    chunk_id INTEGER NOT NULL REFERENCES midout_chunks(id),
    v_start DECIMAL NOT NULL,
    v_size DECIMAL NOT NULL,
    n_count DECIMAL NOT NULL,
    check_level INTEGER NOT NULL DEFAULT 0,
    last_claim_time TIMESTAMPTZ,
    canon_submission_id BIGINT,
    FOREIGN KEY (base_id, coordinate) REFERENCES midout_bases(base_id, coordinate),
    UNIQUE (base_id, v_start),
    CHECK (v_size > 0 AND n_count > 0 AND n_count <= v_size)
);

CREATE SEQUENCE midout_claims_id_seq START 1000000000000000;
CREATE TABLE midout_claims (
    id BIGINT PRIMARY KEY DEFAULT nextval('midout_claims_id_seq'),
    field_id BIGINT NOT NULL REFERENCES midout_fields(id),
    claim_time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    user_ip VARCHAR NOT NULL
);
ALTER SEQUENCE midout_claims_id_seq OWNED BY midout_claims.id;

-- Accepted submissions only, one per claim. matches_canon is NULL on the
-- canon and false on a check that disagrees with it.
CREATE TABLE midout_submissions (
    id BIGSERIAL PRIMARY KEY,
    claim_id BIGINT NOT NULL UNIQUE REFERENCES midout_claims(id),
    field_id BIGINT NOT NULL REFERENCES midout_fields(id),
    submit_time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    elapsed_secs REAL NOT NULL,
    username VARCHAR NOT NULL,
    user_ip VARCHAR NOT NULL,
    client_version VARCHAR NOT NULL,
    disqualified BOOLEAN NOT NULL DEFAULT 'false',
    numbers JSONB NOT NULL DEFAULT '[]',
    shape VARCHAR NOT NULL,
    survivors BIGINT NOT NULL,
    checked BIGINT NOT NULL,
    slices BIGINT NOT NULL,
    matches_canon BOOLEAN,
    telemetry JSONB
);

-- The scheduled jobs' cursors over midout_submissions: last_submission_id
-- for the credit (held 10,000 ids behind the newest submission), and
-- last_reported_submission_id for the findings the jobs report (the highest
-- id whose disagreements and nice numbers a run has printed).
CREATE TABLE midout_job_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    last_submission_id BIGINT NOT NULL,
    last_reported_submission_id BIGINT NOT NULL DEFAULT 0
);
INSERT INTO midout_job_state VALUES (1, 0, 0);

CREATE INDEX idx_midout_fields_cl0 ON midout_fields(base_id, id) WHERE check_level = 0;
CREATE INDEX idx_midout_fields_chunk ON midout_fields(chunk_id);
CREATE INDEX idx_midout_submissions_field ON midout_submissions(field_id);
CREATE INDEX idx_midout_submissions_numbers ON midout_submissions(id) WHERE numbers <> '[]';
CREATE INDEX idx_midout_submissions_disagree ON midout_submissions(field_id) WHERE matches_canon = false;

GRANT SELECT ON midout_bases, midout_chunks, midout_fields, midout_claims, midout_submissions TO web_anon;

COMMIT;
