-- Middle-out fields: ranges of a per-base coordinate v, not of n.
-- Apply manually; schema.sql has been updated to match.
--
-- Additive only: six new tables, one sequence, their indexes and read grants.
-- No existing table gains a column, constraint or index. The foreign keys to
-- `bases` lock that small table briefly, so apply this between scheduled
-- runs. Undo: drop the six tables (the sequence goes with midout_claims).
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
