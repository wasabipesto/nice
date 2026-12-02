//! The middle-out endpoints: `GET /claim/midout` and `POST /submit/midout`
//! (the wire is `nice_common::midout::wire`). They share no table, queue or
//! claim id with the n-range modes.

use chrono::{TimeDelta, Utc};
use nice_common::CLAIM_DURATION_HOURS;
use nice_common::db_util::PgPool;
use nice_common::db_util::midout::{
    MidoutSubmitError, MidoutSubmitted, submit_midout, try_claim_midout_field,
};
use nice_common::midout::validate::{
    BodyRefusal, MAX_BODY_BYTES, SubmissionBody, SubmittedResult, parse_submission,
};
use nice_common::midout::wire::{CoordClaim, Reply, ReplyStatus};
use rocket::State;
use rocket::data::{Data, ToByteUnit};
use rocket::http::Status;
use rocket::response::status::Custom;
use rocket::serde::json::Json;
use rocket::serde::json::Value;
use tracing::Level;

use crate::db_conn;
use crate::helpers::{
    ApiErrorBody, ApiResult, bad_request_error, conflict_error, internal_error, not_found_error,
    payload_too_large_error, service_unavailable_error, unprocessable_entity_error,
};

/// The answer to a middle-out claim: a field, or `204` when none is
/// claimable (no middle-out base yet, every field searched, or every
/// unsearched field held by a live claim).
#[derive(Responder)]
pub enum ClaimAnswer {
    Field(Json<CoordClaim>),
    Empty(Status),
}

/// Hand out the next middle-out field. `503` when the database cannot be
/// reached or the claim cannot be recorded (the client retries).
#[get("/claim/midout")]
pub fn claim_midout(pool: &State<PgPool>) -> Result<ClaimAnswer, Custom<Json<ApiErrorBody>>> {
    let mut conn = db_conn(pool)?;
    let maximum_timestamp = Utc::now() - TimeDelta::hours(CLAIM_DURATION_HOURS);
    let claimed = try_claim_midout_field(&mut conn, maximum_timestamp, "unknown").map_err(|e| {
        service_unavailable_error(format!(
            "Database error while claiming a middle-out field: {e}"
        ))
    })?;
    let Some((claim, field)) = claimed else {
        return Ok(ClaimAnswer::Empty(Status::NoContent));
    };
    tracing::info!(
        search_mode = "midout",
        field_id = %claim.field_id,
        claim_id = %claim.claim_id,
        base = field.base,
        "New Claim"
    );
    Ok(ClaimAnswer::Field(Json(field.claim(claim.claim_id))))
}

/// Record a middle-out submission; every refusal is a 4xx with a message,
/// and nothing is written for it. The checks and their order are
/// `submit_midout`'s and `parse_submission`'s.
///
/// Besides the INFO line of every recorded submission, the operator's log
/// gets ([`accepted_alerts`], [`refusal_alert`], [`canon_missing_alert`],
/// [`telemetry_dropped_alert`]): an ERROR for a check that disagrees with
/// its canon, for a field whose canon is missing, and for a refused or
/// unrecorded body that reports nice numbers; a WARN for every recorded
/// submission that reports nice numbers, for a canon with a zero counter at
/// base [`ZERO_COUNTER_BASE`] or above, and for telemetry dropped (a NUL in
/// it). What these lines copy from a request is capped (see [`Alert`]).
#[post("/submit/midout", data = "<data>")]
pub async fn submit_midout_route(data: Data<'_>, pool: &State<PgPool>) -> ApiResult<Reply> {
    let read = data
        .open(MAX_BODY_BYTES.bytes())
        .into_bytes()
        .await
        .map_err(|e| bad_request_error(format!("Could not read the body: {e}")))?;
    if !read.is_complete() {
        return Err(payload_too_large_error(format!(
            "A body of more than {MAX_BODY_BYTES} bytes."
        )));
    }
    let raw = read.into_inner();
    let refused = |e: Custom<Json<ApiErrorBody>>| {
        if let Some(alert) = refusal_alert(&raw, e.0, e.1.message()) {
            emit(&alert);
        }
        e
    };
    let body = parse_submission(&raw)
        .map_err(|r| match r {
            BodyRefusal::Malformed(m) => bad_request_error(m),
            BodyRefusal::TooLarge(m) => payload_too_large_error(m),
            BodyRefusal::TooManyNumbers(m) => unprocessable_entity_error(m),
        })
        .map_err(refused)?;

    let mut conn = db_conn(pool).map_err(refused)?;
    let recorded = submit_midout(&mut conn, &body, "unknown")
        .map_err(|e| match e {
            MidoutSubmitError::UnknownClaim(_) => not_found_error(e.to_string()),
            MidoutSubmitError::NotTheField(m) => unprocessable_entity_error(m),
            MidoutSubmitError::Conflict(m) => conflict_error(m),
            MidoutSubmitError::CanonMissing(m) => {
                emit(&canon_missing_alert(&body, &m));
                conflict_error(m)
            }
            MidoutSubmitError::Internal(m) => internal_error(m),
            MidoutSubmitError::Database(_) => {
                service_unavailable_error(format!("The submission was not recorded ({e}); retry."))
            }
        })
        .map_err(refused)?;
    let submission_id = u64::try_from(recorded.submission_id)
        .map_err(|_| internal_error("submission id past u64"))?;
    tracing::info!(
        search_mode = "midout",
        claim_id = %body.claim_id,
        submission_id,
        status = ?recorded.status,
        matches_canon = ?recorded.matches_canon,
        username = body.username,
        "New Submission"
    );
    // A dropped telemetry is logged once the search is recorded (a refused
    // body gets its refusal's line instead), and not for a resubmission.
    if let Some(reason) = &body.telemetry_dropped
        && recorded.status != ReplyStatus::AlreadyRecorded
    {
        emit(&telemetry_dropped_alert(&body, reason));
    }
    for alert in accepted_alerts(&body, &recorded) {
        emit(&alert);
    }
    Ok(Json(Reply {
        submission_id,
        status: recorded.status,
    }))
}

/// A canon with `survivors` or `checked` zero is logged at WARN from this
/// base up: there a field has thousands of slices, and a search that found
/// nothing at all is worth a look.
pub const ZERO_COUNTER_BASE: u32 = 64;

/// The most characters of a string from a request that a log line copies.
pub const LOGGED_CHARS: usize = 64;

/// The most nice numbers from a request that a log line lists (beside
/// their count).
pub const LOGGED_NUMBERS: usize = 8;

/// A line for the operator's log, and its level.
///
/// The message is the server's own text: ids, counts and counters the
/// server has parsed, and the reason. Everything copied from a request (or
/// from a stored submission, which a request wrote) goes in `fields`
/// instead, each value cut by [`capped`] or [`capped_numbers`], and is
/// logged as a structured field of that name (quoted and escaped by the
/// logger), never spliced into the message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alert {
    pub level: Level,
    pub message: String,
    pub fields: Vec<(&'static str, String)>,
}

impl Alert {
    /// The value of a field, if the alert has it.
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v.as_str())
    }
}

/// A string from a request, cut to its first [`LOGGED_CHARS`] characters
/// (then `...`).
#[must_use]
pub fn capped(s: &str) -> String {
    if s.chars().count() <= LOGGED_CHARS {
        s.to_string()
    } else {
        let head: String = s.chars().take(LOGGED_CHARS).collect();
        format!("{head}...")
    }
}

/// The first [`LOGGED_NUMBERS`] of a list of numbers from a request, each
/// [`capped`], then `...` when there are more: `[69, 70]`.
#[must_use]
pub fn capped_numbers<T: ToString>(numbers: &[T]) -> String {
    let list: Vec<String> = numbers
        .iter()
        .take(LOGGED_NUMBERS)
        .map(|n| capped(&n.to_string()))
        .collect();
    let more = if numbers.len() > LOGGED_NUMBERS {
        ", ..."
    } else {
        ""
    };
    format!("[{}{more}]", list.join(", "))
}

/// The fields `{prefix}nice_numbers` and `{prefix}nice_numbers_count`.
fn numbers_fields<T: ToString>(
    names: (&'static str, &'static str),
    numbers: &[T],
) -> [(&'static str, String); 2] {
    [
        (names.0, capped_numbers(numbers)),
        (names.1, numbers.len().to_string()),
    ]
}

/// Log an alert. The field names are fixed here, as the logger needs
/// them at compile time; a field the alert does not have is left out.
fn emit(alert: &Alert) {
    macro_rules! event_at {
        ($level:expr) => {{
            let f = |name: &str| alert.field(name);
            tracing::event!(
                $level,
                search_mode = "midout",
                user = f("user"),
                client = f("client"),
                shape = f("shape"),
                nice_numbers = f("nice_numbers"),
                nice_numbers_count = f("nice_numbers_count"),
                canon_user = f("canon_user"),
                canon_client = f("canon_client"),
                canon_shape = f("canon_shape"),
                canon_nice_numbers = f("canon_nice_numbers"),
                canon_nice_numbers_count = f("canon_nice_numbers_count"),
                lacking_numbers = f("lacking_numbers"),
                lacking_numbers_count = f("lacking_numbers_count"),
                claim = f("claim"),
                base = f("base"),
                v_start = f("v_start"),
                answer = f("answer"),
                "{}",
                alert.message
            )
        }};
    }
    match alert.level {
        Level::ERROR => event_at!(Level::ERROR),
        Level::WARN => event_at!(Level::WARN),
        _ => event_at!(Level::INFO),
    }
}

/// The names every field of [`emit`] may have.
#[cfg(test)]
const FIELD_NAMES: [&str; 16] = [
    "user",
    "client",
    "shape",
    "nice_numbers",
    "nice_numbers_count",
    "canon_user",
    "canon_client",
    "canon_shape",
    "canon_nice_numbers",
    "canon_nice_numbers_count",
    "lacking_numbers",
    "lacking_numbers_count",
    "claim",
    "base",
    "v_start",
    "answer",
];

/// The fields of a submission's strings: `user`, `client`, `shape` (or
/// with the prefix `canon_`) and its numbers.
fn result_fields(r: &SubmittedResult, canon: bool) -> Vec<(&'static str, String)> {
    let (user, client, shape, numbers) = if canon {
        (
            "canon_user",
            "canon_client",
            "canon_shape",
            ("canon_nice_numbers", "canon_nice_numbers_count"),
        )
    } else {
        (
            "user",
            "client",
            "shape",
            ("nice_numbers", "nice_numbers_count"),
        )
    };
    let mut fields = vec![
        (user, capped(&r.username)),
        (client, capped(&r.client_version)),
        (shape, capped(&r.shape)),
    ];
    fields.extend(numbers_fields(numbers, &r.nice_numbers));
    fields
}

/// What the operator's log gets for a recorded submission, beside its INFO
/// line: an ERROR when a check disagrees with its canon (both results, and
/// any nice number the check has and the canon lacks); a WARN when it
/// reports nice numbers; a WARN for a canon with a zero counter at base
/// [`ZERO_COUNTER_BASE`] or above. Nothing for a resubmission.
#[must_use]
pub fn accepted_alerts(body: &SubmissionBody, recorded: &MidoutSubmitted) -> Vec<Alert> {
    let mut alerts = Vec::new();
    if recorded.status == ReplyStatus::AlreadyRecorded {
        return alerts;
    }
    let (base, field, claim, id) = (
        recorded.base,
        recorded.field_id,
        body.claim_id,
        recorded.submission_id,
    );
    let status = match recorded.status {
        ReplyStatus::Canon => "canon",
        _ => "check",
    };
    let this = SubmittedResult {
        username: body.username.clone(),
        client_version: body.client_version.clone(),
        nice_numbers: body.nice_numbers.clone(),
        shape: body.shape.clone(),
        survivors: body.survivors.unwrap_or_default(),
        checked: body.checked.unwrap_or_default(),
        slices: body.slices.unwrap_or_default(),
    };
    let counters = |r: &SubmittedResult| {
        format!(
            "survivors {}, checked {}, slices {}, {} nice numbers",
            r.survivors,
            r.checked,
            r.slices,
            r.nice_numbers.len()
        )
    };
    if let (Some(false), Some((canon_id, canon))) = (recorded.matches_canon, &recorded.canon) {
        let lacking: Vec<u128> = this
            .nice_numbers
            .iter()
            .filter(|n| !canon.nice_numbers.contains(n))
            .copied()
            .collect();
        let mut message = format!(
            "middle-out check disagrees with its canon: base {base}, field {field}, claim {claim}; \
             check submission {id} ({}); canon submission {canon_id} ({}).",
            counters(&this),
            counters(canon)
        );
        let mut fields = result_fields(&this, false);
        fields.extend(result_fields(canon, true));
        if !lacking.is_empty() {
            message.push_str(" The check reports ");
            message.push_str(&lacking.len().to_string());
            message.push_str(" nice numbers the canon lacks.");
            fields.extend(numbers_fields(
                ("lacking_numbers", "lacking_numbers_count"),
                &lacking,
            ));
        }
        message.push_str(" The canon is kept and the field keeps its level.");
        alerts.push(Alert {
            level: Level::ERROR,
            message,
            fields,
        });
    }
    if !body.nice_numbers.is_empty() {
        let mut fields = vec![("user", capped(&body.username))];
        fields.extend(numbers_fields(
            ("nice_numbers", "nice_numbers_count"),
            &body.nice_numbers,
        ));
        alerts.push(Alert {
            level: Level::WARN,
            message: format!(
                "middle-out {status} submission {id} reports {} nice numbers: base {base}, field {field}, claim {claim}",
                body.nice_numbers.len()
            ),
            fields,
        });
    }
    if recorded.status == ReplyStatus::Canon
        && base >= ZERO_COUNTER_BASE
        && (body.survivors == Some(0) || body.checked == Some(0))
    {
        alerts.push(Alert {
            level: Level::WARN,
            message: format!(
                "middle-out canon submission {id} has a zero counter: base {base}, field {field}, claim {claim}, survivors {}, checked {}, slices {}",
                this.survivors, this.checked, this.slices
            ),
            fields: vec![
                ("user", capped(&body.username)),
                ("client", capped(&body.client_version)),
                ("shape", capped(&body.shape)),
            ],
        });
    }
    alerts
}

/// The ERROR line for a submission not recorded because its field's canon
/// is missing (`message` is the server's own answer).
#[must_use]
pub fn canon_missing_alert(body: &SubmissionBody, message: &str) -> Alert {
    let mut fields = vec![("user", capped(&body.username))];
    fields.extend(numbers_fields(
        ("nice_numbers", "nice_numbers_count"),
        &body.nice_numbers,
    ));
    Alert {
        level: Level::ERROR,
        message: format!(
            "middle-out submission not recorded, its field's canon is missing: {message} (claim {}, base {})",
            body.claim_id, body.field.base
        ),
        fields,
    }
}

/// The WARN line for a body whose telemetry was dropped (`reason` is the
/// server's own words), logged once the search is recorded without it.
#[must_use]
pub fn telemetry_dropped_alert(body: &SubmissionBody, reason: &str) -> Alert {
    Alert {
        level: Level::WARN,
        message: format!(
            "middle-out submission's telemetry dropped, {reason}: the search is recorded without it (claim {})",
            body.claim_id
        ),
        fields: vec![
            ("user", capped(&body.username)),
            ("client", capped(&body.client_version)),
        ],
    }
}

/// The ERROR line for a body that was refused or not recorded although it
/// reports nice numbers (read from the raw JSON, so also when the body did
/// not parse as a submission); `None` when it reports none or is not JSON.
/// Every value from the body, and the answer (which may quote the body),
/// is a capped field.
#[must_use]
pub fn refusal_alert(raw: &[u8], status: Status, message: &str) -> Option<Alert> {
    let v: Value = rocket::serde::json::serde_json::from_slice(raw).ok()?;
    let numbers = v.get("nice_numbers")?.as_array()?;
    if numbers.is_empty() {
        return None;
    }
    let show =
        |x: Option<&Value>| x.map_or_else(|| "(none)".to_string(), |x| capped(&x.to_string()));
    let mut fields = vec![("answer", capped(message))];
    fields.extend(numbers_fields(
        ("nice_numbers", "nice_numbers_count"),
        numbers,
    ));
    fields.extend([
        ("claim", show(v.get("claim_id"))),
        ("user", show(v.get("username"))),
        ("base", show(v.pointer("/field/base"))),
        ("v_start", show(v.pointer("/field/v_start"))),
    ]);
    Some(Alert {
        level: Level::ERROR,
        message: format!(
            "middle-out submission with nice numbers refused ({})",
            status.code
        ),
        fields,
    })
}

#[cfg(test)]
#[allow(clippy::needless_pass_by_value)]
mod tests {
    //! The endpoints' answers, one test per row of the submit table, against
    //! a real `PostgreSQL` through Rocket's local client.
    //!
    //! Skipped unless `NICE_TEST_DATABASE_URL` is set (deliberately not
    //! `DATABASE_URL`: the fixture truncates the tables). Point it at a
    //! scratch database with `schema/schema.sql` loaded (see
    //! `common/tests/claim_queries.rs` for the setup commands).
    //!
    //! The fixture is base 10 under the coordinate `midout:0,1,0`: ten
    //! fields, one per last digit of n, each of 6 in v. The field of last
    //! digit `t` has id `t + 1`; the one of 9 holds the nice number 69, and
    //! those of 0 to 6 are padded (40 to 46 are below the range: 5 n in 6
    //! of v).

    use super::*;
    use diesel::prelude::*;
    use diesel::r2d2::{ConnectionManager, Pool};
    use diesel::sql_query;
    use nice_common::db_util::midout::{
        insert_midout_base, insert_midout_chunk, insert_midout_fields,
    };
    use rocket::http::ContentType;
    use rocket::local::blocking::Client;
    use rocket::serde::json::{Value, json};

    const COORD: &str = "midout:0,1,0";
    const START: u128 = 47;
    const Q: u128 = 6;

    fn pool(url: &str) -> PgPool {
        Pool::builder()
            .max_size(4)
            .connection_timeout(std::time::Duration::from_secs(3))
            .build_unchecked(ConnectionManager::new(url))
    }

    fn client(pool: PgPool) -> Client {
        let rocket = rocket::build().manage(pool).mount(
            "/",
            routes![claim_midout, submit_midout_route, crate::submit],
        );
        Client::tracked(rocket).expect("rocket")
    }

    fn reset(conn: &mut PgConnection, with_base: bool) {
        sql_query("DROP TRIGGER IF EXISTS midout_test_failing_write ON midout_fields")
            .execute(conn)
            .expect("drop the test trigger");
        sql_query("TRUNCATE fields, chunks, bases RESTART IDENTITY CASCADE")
            .execute(conn)
            .expect("truncate");
        if !with_base {
            return;
        }
        sql_query(
            "INSERT INTO bases (id, range_start, range_end, range_size) VALUES (10, 47, 100, 53)",
        )
        .execute(conn)
        .expect("insert base");
        insert_midout_base(conn, 10, COORD).unwrap();
        let chunk = insert_midout_chunk(conn, 10, START, START + 10 * Q, 53).unwrap();
        let fields: Vec<(u128, u128)> = (0..10).map(|t| (START + t * Q, Q)).collect();
        assert_eq!(insert_midout_fields(conn, 10, chunk, &fields).unwrap(), 10);
    }

    /// Claim until the field of last digit `t` comes out; its claim id.
    fn claim_of(c: &Client, t: u128) -> u128 {
        for _ in 0..10 {
            let r = c.get("/claim/midout").dispatch();
            assert_eq!(r.status(), Status::Ok);
            let claim: CoordClaim = r.into_json().unwrap();
            if claim.range_start == START + t * Q {
                return claim.claim_id;
            }
        }
        panic!("field {t} was not handed out");
    }

    fn body(claim_id: u128, t: u128, numbers: &[&str], survivors: u64) -> Value {
        let n_count = if t < 7 { 5 } else { 6 };
        json!({
            "claim_id": claim_id, "username": "test", "client_version": "3.4.9-dev",
            "field": {"base": 10, "coordinate": COORD, "v_start": (START + t * Q).to_string(),
                      "v_size": Q.to_string(), "range_size": n_count.to_string()},
            "nice_numbers": numbers, "shape": "0,2", "survivors": survivors,
            "checked": survivors.min(1), "slices": 1,
            "telemetry": {"route": "midout"}
        })
    }

    fn post(c: &Client, b: &Value) -> (Status, Value) {
        post_raw(c, &b.to_string())
    }

    fn post_raw(c: &Client, b: &str) -> (Status, Value) {
        let r = c
            .post("/submit/midout")
            .header(ContentType::JSON)
            .body(b)
            .dispatch();
        let s = r.status();
        (s, r.into_json().unwrap_or(Value::Null))
    }

    fn level(conn: &mut PgConnection, t: i64) -> (i32, Option<i64>) {
        #[derive(QueryableByName)]
        struct L {
            #[diesel(sql_type = diesel::sql_types::Integer)]
            check_level: i32,
            #[diesel(sql_type = diesel::sql_types::Nullable<diesel::sql_types::BigInt>)]
            canon_submission_id: Option<i64>,
        }
        let l: L = sql_query(format!(
            "SELECT check_level, canon_submission_id FROM midout_fields WHERE id = {}",
            t + 1
        ))
        .get_result(conn)
        .unwrap();
        (l.check_level, l.canon_submission_id)
    }

    fn count(conn: &mut PgConnection, sql: &str) -> i64 {
        #[derive(QueryableByName)]
        struct N {
            #[diesel(sql_type = diesel::sql_types::BigInt)]
            n: i64,
        }
        sql_query(sql).get_result::<N>(conn).unwrap().n
    }

    /// Age a claim and its field past the claim duration.
    fn expire(conn: &mut PgConnection, claim_id: u128) {
        sql_query(format!(
            "UPDATE midout_claims SET claim_time = NOW() - INTERVAL '2 hours' WHERE id = {claim_id}"
        ))
        .execute(conn)
        .unwrap();
        sql_query(format!(
            "UPDATE midout_fields SET last_claim_time = NOW() - INTERVAL '2 hours'
             WHERE id = (SELECT field_id FROM midout_claims WHERE id = {claim_id})"
        ))
        .execute(conn)
        .unwrap();
    }

    /// No middle-out base: 204. Then the fields in order, ids from 10^15,
    /// and 204 again once every field is held.
    fn claims_answer_204_then_fields(url: &str, conn: &mut PgConnection) {
        reset(conn, false);
        let c = client(pool(url));
        assert_eq!(
            c.get("/claim/midout").dispatch().status(),
            Status::NoContent
        );
        reset(conn, true);
        let mut got = Vec::new();
        for _ in 0..10 {
            let r = c.get("/claim/midout").dispatch();
            assert_eq!(r.status(), Status::Ok);
            let claim: CoordClaim = r.into_json().unwrap();
            assert!(claim.claim_id >= 1_000_000_000_000_000);
            assert_eq!((claim.base, claim.coordinate.as_str()), (10, COORD));
            got.push((claim.range_start, claim.range_end, claim.range_size));
        }
        let want: Vec<_> = (0..10)
            .map(|t| {
                (
                    START + t * Q,
                    START + (t + 1) * Q,
                    if t < 7 { 5 } else { 6 },
                )
            })
            .collect();
        assert_eq!(got, want);
        assert_eq!(
            c.get("/claim/midout").dispatch().status(),
            Status::NoContent
        );
    }

    /// Row 1: what does not parse is 400; a body over the limit and
    /// telemetry over 16 KiB are 413; nothing is written.
    fn row1_unparsable_and_oversized(url: &str, conn: &mut PgConnection) {
        reset(conn, true);
        let c = client(pool(url));
        let id = claim_of(&c, 9);
        assert_eq!(post_raw(&c, "not json").0, Status::BadRequest);
        let mut b = body(id, 9, &["69"], 1);
        b["claim_id"] = json!(id.to_string());
        assert_eq!(post(&c, &b).0, Status::BadRequest);
        let mut b = body(id, 9, &["69"], 1);
        b["nice_numbers"] = json!([69]);
        assert_eq!(post(&c, &b).0, Status::BadRequest);
        let mut b = body(id, 9, &["69"], 1);
        b["telemetry"] = json!({"pad": "x".repeat(17 * 1024)});
        let (s, e) = post(&c, &b);
        assert_eq!(s, Status::PayloadTooLarge, "{e}");
        let mut b = body(id, 9, &["69"], 1);
        b["username"] = json!("x".repeat(MAX_BODY_BYTES + 1));
        assert_eq!(post(&c, &b).0, Status::PayloadTooLarge);
        // A NUL, which PostgreSQL cannot store in a string or in JSONB, in
        // a string of the body outside the telemetry: 400 with the JSON
        // error body. (In the telemetry: `telemetry_with_a_nul_is_dropped`.)
        for (path, value) in [
            ("username", json!("a\u{0}b")),
            ("client_version", json!("3.4.9\u{0}")),
            ("shape", json!("0,2\u{0}")),
        ] {
            let mut b = body(id, 9, &["69"], 1);
            b[path] = value;
            let (s, e) = post(&c, &b);
            assert_eq!(s, Status::BadRequest, "{path}: {e}");
            assert_eq!(e["error"], "bad_request", "{e}");
            assert!(e["message"].as_str().unwrap().contains("NUL"), "{e}");
        }
        // More than 64 nice numbers: 422 with the JSON error body, before
        // the claim is looked up (an unknown claim id here).
        let numbers: Vec<String> = (0..65).map(|n| n.to_string()).collect();
        let mut b = body(id + 1000, 9, &[], 1);
        b["nice_numbers"] = json!(numbers);
        let (s, e) = post(&c, &b);
        assert_eq!(s, Status::UnprocessableEntity, "{e}");
        assert_eq!(e["error"], "unprocessable_entity", "{e}");
        assert_eq!(
            e["message"], "the submission reports 65 nice numbers: at most 64",
            "{e}"
        );
        assert_eq!(
            count(conn, "SELECT COUNT(*) AS n FROM midout_submissions"),
            0
        );
    }

    /// A NUL in the telemetry (a key or any string in it): the telemetry is
    /// dropped with a WARN line and the search is recorded without it.
    fn telemetry_with_a_nul_is_dropped(url: &str, conn: &mut PgConnection) {
        for telemetry in [
            json!({"gpu": "x\u{0}"}),
            json!({"nested": [{"k": "\u{0}"}]}),
            json!({"k\u{0}": 1}),
        ] {
            reset(conn, true);
            let c = client(pool(url));
            let id = claim_of(&c, 9);
            let mut b = body(id, 9, &["69"], 1);
            b["telemetry"] = telemetry;
            let mark = log_mark();
            let (s, reply) = post(&c, &b);
            assert_eq!((s, reply["status"].as_str()), (Status::Ok, Some("canon")));
            assert_eq!(
                count(
                    conn,
                    "SELECT COUNT(*) AS n FROM midout_submissions WHERE telemetry IS NULL"
                ),
                1
            );
            let lines = log_since(mark);
            let warn = one_line(&lines, "WARN", "telemetry dropped");
            assert!(
                warn.contains(&format!(
                    "middle-out submission's telemetry dropped, it contains a NUL character: \
                     the search is recorded without it (claim {id})"
                )) && warn.contains("user=\"test\""),
                "{warn}"
            );
        }
    }

    /// Row 2: an id that is not a middle-out claim is 404.
    fn row2_unknown_claim(url: &str, conn: &mut PgConnection) {
        reset(conn, true);
        let c = client(pool(url));
        let id = claim_of(&c, 9);
        let (s, e) = post(&c, &body(id + 1000, 9, &["69"], 1));
        assert_eq!(s, Status::NotFound, "{e}");
        assert_eq!(e["error"], "not_found");
        assert_eq!(post(&c, &body(1, 9, &["69"], 1)).0, Status::NotFound);
        let huge = body(1, 9, &["69"], 1)
            .to_string()
            .replace("\"claim_id\":1,", &format!("\"claim_id\":{},", u128::MAX));
        assert_eq!(post_raw(&c, &huge).0, Status::NotFound);
    }

    /// Row 3: another field's body under this claim is 422.
    fn row3_another_field(url: &str, conn: &mut PgConnection) {
        reset(conn, true);
        let c = client(pool(url));
        let id = claim_of(&c, 9);
        let (s, e) = post(&c, &body(id, 8, &[], 0));
        assert_eq!(s, Status::UnprocessableEntity, "{e}");
        assert!(
            e["message"].as_str().unwrap().contains("another field"),
            "{e}"
        );
        assert_eq!(level(conn, 9), (0, None));
        assert_eq!(level(conn, 8), (0, None));
    }

    /// Row 4: a number outside the field, or not nice, is 422.
    fn row4_numbers(url: &str, conn: &mut PgConnection) {
        reset(conn, true);
        let c = client(pool(url));
        let id = claim_of(&c, 9);
        let (s, e) = post(&c, &body(id, 9, &["68"], 1));
        assert_eq!(s, Status::UnprocessableEntity, "{e}");
        assert!(e["message"].as_str().unwrap().contains("not in the field"));
        let (s, e) = post(&c, &body(id, 9, &["59"], 1));
        assert_eq!(s, Status::UnprocessableEntity, "{e}");
        assert!(e["message"].as_str().unwrap().contains("not nice"));
        assert_eq!(
            count(conn, "SELECT COUNT(*) AS n FROM midout_submissions"),
            0
        );
    }

    /// Row 5: counters missing, or a wrong slice count, is 422.
    fn row5_counters(url: &str, conn: &mut PgConnection) {
        reset(conn, true);
        let c = client(pool(url));
        let id = claim_of(&c, 9);
        let mut b = body(id, 9, &["69"], 1);
        b.as_object_mut().unwrap().remove("slices");
        let (s, e) = post(&c, &b);
        assert_eq!(s, Status::UnprocessableEntity, "{e}");
        let mut b = body(id, 9, &["69"], 1);
        b["slices"] = json!(2);
        let (s, e) = post(&c, &b);
        assert_eq!(s, Status::UnprocessableEntity, "{e}");
        assert!(e["message"].as_str().unwrap().contains("slices 2"));
        assert_eq!(level(conn, 9), (0, None));
    }

    /// Row 6: the same body again is 200 `already_recorded` with the stored
    /// id (telemetry aside); another result under the claim is 409.
    fn row6_resubmission(url: &str, conn: &mut PgConnection) {
        reset(conn, true);
        let c = client(pool(url));
        let id = claim_of(&c, 9);
        let (s, first) = post(&c, &body(id, 9, &["69"], 1));
        assert_eq!(s, Status::Ok);
        assert_eq!(first["status"], "canon");
        let (s, again) = post(&c, &body(id, 9, &["69"], 1));
        assert_eq!(s, Status::Ok);
        assert_eq!(again["status"], "already_recorded");
        assert_eq!(again["submission_id"], first["submission_id"]);
        let mut b = body(id, 9, &["69"], 1);
        b["telemetry"] = json!({"retry": 2});
        assert_eq!(post(&c, &b).1["status"], "already_recorded");
        let (s, e) = post(&c, &body(id, 9, &["69"], 2));
        assert_eq!(s, Status::Conflict, "{e}");
        assert_eq!(e["error"], "conflict");
        let (s, _) = post(&c, &body(id, 9, &[], 0));
        assert_eq!(s, Status::Conflict);
        assert_eq!(
            count(conn, "SELECT COUNT(*) AS n FROM midout_submissions"),
            1
        );
    }

    /// Row 7: a field at level 0 takes its first submission as canon, also
    /// after the claim expired and the field was handed out again; the
    /// numbers are stored as decimal strings.
    fn row7_late_canon(url: &str, conn: &mut PgConnection) {
        reset(conn, true);
        let c = client(pool(url));
        let first = claim_of(&c, 9);
        expire(conn, first);
        let second = claim_of(&c, 9);
        assert_ne!(first, second);
        let (s, r) = post(&c, &body(first, 9, &["69"], 1));
        assert_eq!(s, Status::Ok);
        assert_eq!(r["status"], "canon");
        let canon = r["submission_id"].as_i64().unwrap();
        assert_eq!(level(conn, 9), (1, Some(canon)));
        assert_eq!(
            count(
                conn,
                "SELECT COUNT(*) AS n FROM midout_submissions
                 WHERE numbers = '[\"69\"]' AND matches_canon IS NULL AND shape = '0,2'
                   AND survivors = 1 AND checked = 1 AND slices = 1"
            ),
            1
        );
        // A searched field is not handed out again, even with its claim
        // expired (every other field is held).
        expire(conn, second);
        assert_eq!(
            c.get("/claim/midout").dispatch().status(),
            Status::NoContent
        );
    }

    /// Row 8: a field searched before stores a check; an agreeing check
    /// takes the field to level 2, a disagreeing one is recorded with
    /// `matches_canon = false` and leaves it at 1.
    fn row8_checks(url: &str, conn: &mut PgConnection) {
        reset(conn, true);
        let client = client(pool(url));
        let first = claim_of(&client, 9);
        expire(conn, first);
        let second = claim_of(&client, 9);
        assert_eq!(
            post(&client, &body(first, 9, &["69"], 1)).1["status"],
            "canon"
        );
        let (status, reply) = post(&client, &body(second, 9, &["69"], 1));
        assert_eq!(status, Status::Ok);
        assert_eq!(reply["status"], "check");
        assert_eq!(level(conn, 9).0, 2);
        assert_eq!(
            count(
                conn,
                "SELECT COUNT(*) AS n FROM midout_submissions WHERE field_id = 10 AND matches_canon = true"
            ),
            1
        );

        reset(conn, true);
        let first = claim_of(&client, 7);
        expire(conn, first);
        let second = claim_of(&client, 7);
        assert_eq!(post(&client, &body(first, 7, &[], 0)).1["status"], "canon");
        let (status, reply) = post(&client, &body(second, 7, &[], 1));
        assert_eq!(status, Status::Ok);
        assert_eq!(reply["status"], "check");
        assert_eq!(level(conn, 7).0, 1);
        assert_eq!(
            count(
                conn,
                "SELECT COUNT(*) AS n FROM midout_submissions WHERE field_id = 8 AND matches_canon = false"
            ),
            1
        );
    }

    /// A middle-out claim id posted to the n-range `/submit` is an unknown
    /// claim there (400 "Invalid `claim_id`"), and records nothing.
    fn a_midout_claim_id_on_the_old_submit(url: &str, conn: &mut PgConnection) {
        reset(conn, true);
        let c = client(pool(url));
        let id = claim_of(&c, 9);
        let r = c
            .post("/submit")
            .header(ContentType::JSON)
            .body(
                json!({"claim_id": id, "username": "test", "client_version": "3.4.9-dev",
                       "unique_distribution": null, "nice_numbers": [{"number": 69, "num_uniques": 10}]})
                .to_string(),
            )
            .dispatch();
        assert_eq!(r.status(), Status::BadRequest);
        let e: Value = r.into_json().unwrap();
        assert!(
            e["message"].as_str().unwrap().contains("Invalid claim_id"),
            "{e}"
        );
        assert_eq!(count(conn, "SELECT COUNT(*) AS n FROM submissions"), 0);
        assert_eq!(
            count(conn, "SELECT COUNT(*) AS n FROM midout_submissions"),
            0
        );
        assert_eq!(level(conn, 9), (0, None));
    }

    /// A write that fails in the middle of the submit transaction, after
    /// the submission row is inserted and before the field is updated: 503,
    /// and nothing of the submission remains (no row, the field still
    /// unsearched). Once the fault is gone the same body is the canon.
    fn a_write_failing_mid_transaction(url: &str, conn: &mut PgConnection) {
        reset(conn, true);
        let c = client(pool(url));
        let claim = claim_of(&c, 9);
        sql_query(
            "CREATE OR REPLACE FUNCTION midout_test_fail() RETURNS trigger AS $$
             BEGIN RAISE EXCEPTION 'injected failure'; END $$ LANGUAGE plpgsql",
        )
        .execute(conn)
        .unwrap();
        // Claims update last_claim_time only; the submit sets the level.
        sql_query(
            "CREATE TRIGGER midout_test_failing_write BEFORE UPDATE OF check_level ON midout_fields
             FOR EACH ROW EXECUTE FUNCTION midout_test_fail()",
        )
        .execute(conn)
        .unwrap();
        let b = body(claim, 9, &["69"], 1);
        let (s, r) = post(&c, &b);
        assert_eq!(s, Status::ServiceUnavailable, "{r}");
        assert_eq!(
            count(conn, "SELECT COUNT(*) AS n FROM midout_submissions"),
            0
        );
        assert_eq!(level(conn, 9), (0, None));
        assert_eq!(
            count(
                conn,
                "SELECT COUNT(*) AS n FROM midout_claims WHERE field_id = 10"
            ),
            1
        );
        sql_query("DROP TRIGGER midout_test_failing_write ON midout_fields")
            .execute(conn)
            .unwrap();
        sql_query("DROP FUNCTION midout_test_fail()")
            .execute(conn)
            .unwrap();
        let (s, r) = post(&c, &b);
        assert_eq!(s, Status::Ok);
        assert_eq!(r["status"], "canon");
        let id = r["submission_id"].as_i64().unwrap();
        assert_eq!(level(conn, 9), (1, Some(id)));
        assert_eq!(
            count(conn, "SELECT COUNT(*) AS n FROM midout_submissions"),
            1
        );
    }

    /// Everything the API logs in this test binary, from the first call of
    /// [`log_mark`] on.
    static LOGS: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

    struct Capture;

    impl std::io::Write for Capture {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            LOGS.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Start capturing the log (once), and the position to read it from.
    fn log_mark() -> usize {
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(|| {
            let subscriber = tracing_subscriber::fmt()
                .with_ansi(false)
                .with_writer(|| Capture)
                .finish();
            tracing::subscriber::set_global_default(subscriber).expect("one subscriber");
        });
        LOGS.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// The log lines since `mark`.
    fn log_since(mark: usize) -> Vec<String> {
        let logs = LOGS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        String::from_utf8_lossy(&logs[mark..])
            .lines()
            .map(str::to_string)
            .collect()
    }

    fn one_line<'a>(lines: &'a [String], level: &str, has: &str) -> &'a str {
        let found: Vec<&String> = lines
            .iter()
            .filter(|l| l.contains(level) && l.contains(has))
            .collect();
        assert_eq!(
            found.len(),
            1,
            "one {level} line with {has:?} in:\n{}",
            lines.join("\n")
        );
        found[0]
    }

    /// A check that disagrees with its canon, holding a nice number the
    /// canon lacks: 200 `check` as before, and an ERROR line with both
    /// submissions and the number in words; the check's numbers also at
    /// WARN. A body with a number refused (422): an ERROR line with the
    /// number and the reason.
    fn disagreement_and_numbers_are_logged(url: &str, conn: &mut PgConnection) {
        reset(conn, true);
        let api = client(pool(url));
        let first = claim_of(&api, 9);
        expire(conn, first);
        let second = claim_of(&api, 9);
        let mark = log_mark();
        let (status, canon) = post(&api, &body(second, 9, &[], 0));
        assert_eq!(
            (status, canon["status"].as_str()),
            (Status::Ok, Some("canon"))
        );
        let (status, check) = post(&api, &body(first, 9, &["69"], 1));
        assert_eq!(
            (status, check["status"].as_str()),
            (Status::Ok, Some("check"))
        );
        assert_eq!(level(conn, 9).0, 1);
        let lines = log_since(mark);
        let error = one_line(&lines, "ERROR", "check disagrees with its canon");
        for want in [
            "base 10, field 10".to_string(),
            format!("claim {first}"),
            format!(
                "check submission {} (survivors 1, checked 1, slices 1, 1 nice numbers)",
                check["submission_id"]
            ),
            format!(
                "canon submission {} (survivors 0, checked 0, slices 1, 0 nice numbers)",
                canon["submission_id"]
            ),
            "The check reports 1 nice numbers the canon lacks.".to_string(),
            "user=\"test\"".to_string(),
            "nice_numbers=\"[69]\"".to_string(),
            "canon_nice_numbers=\"[]\"".to_string(),
            "lacking_numbers=\"[69]\"".to_string(),
        ] {
            assert!(error.contains(&want), "{want:?} in {error}");
        }
        let warn = one_line(&lines, "WARN", "reports 1 nice numbers");
        assert!(
            warn.contains(&format!("check submission {}", check["submission_id"]))
                && warn.contains("base 10, field 10")
                && warn.contains("user=\"test\"")
                && warn.contains("nice_numbers=\"[69]\""),
            "{warn}"
        );
        // no zero-counter line below base 64
        assert!(!lines.iter().any(|l| l.contains("zero counter")));

        // a number the server refuses: 59 is in the field, and not nice
        let mark = log_mark();
        let (status, _) = post(&api, &body(second, 9, &["59"], 1));
        assert_eq!(status, Status::UnprocessableEntity);
        let lines = log_since(mark);
        let error = one_line(&lines, "ERROR", "with nice numbers refused (422)");
        assert!(
            error.contains("nice_numbers=\"[\\\"59\\\"]\"")
                && error.contains(&format!("claim=\"{second}\"")),
            "{error}"
        );
        // a body that does not parse, with a number: logged too
        let mark = log_mark();
        let mut unparsable = body(second, 9, &["69"], 1);
        unparsable["survivors"] = json!("one");
        assert_eq!(post(&api, &unparsable).0, Status::BadRequest);
        let lines = log_since(mark);
        one_line(&lines, "ERROR", "with nice numbers refused (400)");

        // a megabyte of numbers and of username in one body: 422 (more
        // than 64 numbers), one ERROR line of bounded length
        let mark = log_mark();
        let mut huge = body(second, 9, &[], 1);
        let numbers: Vec<String> = (0..100_000).map(|n| n.to_string()).collect();
        huge["nice_numbers"] = json!(numbers);
        huge["username"] = json!("u\n".repeat(50_000));
        assert!(huge.to_string().len() < MAX_BODY_BYTES);
        assert_eq!(post(&api, &huge).0, Status::UnprocessableEntity);
        let lines = log_since(mark);
        let error = one_line(&lines, "ERROR", "with nice numbers refused (422)");
        assert!(error.len() < 1000, "{} bytes: {error}", error.len());
        assert!(
            error.contains("nice_numbers=\"[\\\"0\\\", ")
                && error.contains("\\\"7\\\", ...]\"")
                && error.contains("nice_numbers_count=\"100000\"")
                && error
                    .contains("answer=\"the submission reports 100000 nice numbers: at most 64\""),
            "{error}"
        );
    }

    /// A late submission for a field whose canon row was deleted: 409 with
    /// a message that says so (not 503, which the client would retry), an
    /// ERROR line, and nothing written.
    fn a_missing_canon_is_refused_and_logged(url: &str, conn: &mut PgConnection) {
        reset(conn, true);
        let api = client(pool(url));
        let first = claim_of(&api, 9);
        expire(conn, first);
        let second = claim_of(&api, 9);
        let (_, canon) = post(&api, &body(second, 9, &["69"], 1));
        assert_eq!(canon["status"], "canon");
        sql_query(format!(
            "DELETE FROM midout_submissions WHERE id = {}",
            canon["submission_id"]
        ))
        .execute(conn)
        .unwrap();
        let mark = log_mark();
        let (status, reply) = post(&api, &body(first, 9, &["69"], 1));
        assert_eq!(status, Status::Conflict, "{reply}");
        let message = reply["message"].as_str().unwrap();
        assert!(
            message.contains(&format!(
                "its canon submission {} does not exist",
                canon["submission_id"]
            )) && message.contains("needs an operator"),
            "{message}"
        );
        assert_eq!(
            count(conn, "SELECT COUNT(*) AS n FROM midout_submissions"),
            0
        );
        let lines = log_since(mark);
        let line = one_line(&lines, "ERROR", "its field's canon is missing");
        assert!(
            line.contains(&format!("(claim {first}, base 10)"))
                && line.contains("nice_numbers=\"[69]\""),
            "{line}"
        );
        one_line(&lines, "ERROR", "with nice numbers refused (409)");
        // the same with no canon id at all
        sql_query("UPDATE midout_fields SET canon_submission_id = NULL WHERE id = 10")
            .execute(conn)
            .unwrap();
        let (status, reply) = post(&api, &body(first, 9, &[], 1));
        assert_eq!(status, Status::Conflict, "{reply}");
        assert!(
            reply["message"]
                .as_str()
                .unwrap()
                .contains("it has no canon submission"),
            "{reply}"
        );
    }

    #[test]
    fn midout_endpoints_against_postgres() {
        let Ok(url) = std::env::var("NICE_TEST_DATABASE_URL") else {
            eprintln!("skipping: NICE_TEST_DATABASE_URL is not set");
            return;
        };
        let _serial = crate::DB_TESTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut conn = PgConnection::establish(&url).expect("connect to the test database");
        claims_answer_204_then_fields(&url, &mut conn);
        row1_unparsable_and_oversized(&url, &mut conn);
        telemetry_with_a_nul_is_dropped(&url, &mut conn);
        row2_unknown_claim(&url, &mut conn);
        row3_another_field(&url, &mut conn);
        row4_numbers(&url, &mut conn);
        row5_counters(&url, &mut conn);
        row6_resubmission(&url, &mut conn);
        row7_late_canon(&url, &mut conn);
        row8_checks(&url, &mut conn);
        a_midout_claim_id_on_the_old_submit(&url, &mut conn);
        a_write_failing_mid_transaction(&url, &mut conn);
        disagreement_and_numbers_are_logged(&url, &mut conn);
        a_missing_canon_is_refused_and_logged(&url, &mut conn);
    }

    fn recorded(status: ReplyStatus, base: u32) -> MidoutSubmitted {
        MidoutSubmitted {
            submission_id: 7,
            status,
            matches_canon: None,
            base,
            field_id: 3,
            canon: None,
        }
    }

    fn parsed(v: &Value) -> SubmissionBody {
        parse_submission(v.to_string().as_bytes()).unwrap()
    }

    /// The lines for recorded submissions, by case.
    #[test]
    fn alerts_of_recorded_submissions() {
        let levels = |a: &[Alert]| a.iter().map(|a| a.level).collect::<Vec<_>>();
        let b = parsed(&body(1_000_000_000_000_005, 9, &[], 0));
        // a canon with zero counters below base 64: nothing; at 64 and 65: WARN
        assert_eq!(accepted_alerts(&b, &recorded(ReplyStatus::Canon, 10)), []);
        for base in [64, 65] {
            let a = accepted_alerts(&b, &recorded(ReplyStatus::Canon, base));
            assert_eq!(levels(&a), [Level::WARN]);
            assert_eq!(
                a[0].message,
                format!(
                    "middle-out canon submission 7 has a zero counter: base {base}, field 3, claim 1000000000000005, \
                     survivors 0, checked 0, slices 1"
                )
            );
            assert_eq!(
                a[0].fields,
                [
                    ("user", "test".to_string()),
                    ("client", "3.4.9-dev".to_string()),
                    ("shape", "0,2".to_string())
                ]
            );
        }
        // survivors > 0 but checked 0
        let mut v = body(1_000_000_000_000_005, 9, &[], 2);
        v["checked"] = json!(0);
        assert_eq!(
            levels(&accepted_alerts(
                &parsed(&v),
                &recorded(ReplyStatus::Canon, 64)
            )),
            [Level::WARN]
        );
        // counters non-zero: nothing; a check with zero counters: nothing
        let b1 = parsed(&body(1_000_000_000_000_005, 9, &[], 1));
        assert_eq!(accepted_alerts(&b1, &recorded(ReplyStatus::Canon, 64)), []);
        let mut agreeing = recorded(ReplyStatus::Check, 64);
        agreeing.matches_canon = Some(true);
        assert_eq!(accepted_alerts(&b, &agreeing), []);
        // numbers: WARN on canon and check, nothing on a resubmission
        let n = parsed(&body(1_000_000_000_000_005, 9, &["69"], 1));
        let a = accepted_alerts(&n, &recorded(ReplyStatus::Canon, 10));
        assert_eq!(levels(&a), [Level::WARN]);
        assert_eq!(
            a[0].message,
            "middle-out canon submission 7 reports 1 nice numbers: base 10, field 3, claim 1000000000000005"
        );
        assert_eq!(
            a[0].fields,
            [
                ("user", "test".to_string()),
                ("nice_numbers", "[69]".to_string()),
                ("nice_numbers_count", "1".to_string())
            ]
        );
        assert_eq!(
            accepted_alerts(&n, &recorded(ReplyStatus::AlreadyRecorded, 64)),
            []
        );
        // a disagreeing check: ERROR, then the numbers' WARN
        let canon = SubmittedResult {
            username: "other".into(),
            client_version: "3.4.8".into(),
            nice_numbers: vec![],
            shape: "0,2".into(),
            survivors: 0,
            checked: 0,
            slices: 1,
        };
        let mut check = recorded(ReplyStatus::Check, 10);
        check.matches_canon = Some(false);
        check.canon = Some((5, canon.clone()));
        let a = accepted_alerts(&n, &check);
        assert_eq!(levels(&a), [Level::ERROR, Level::WARN]);
        assert_eq!(
            a[0].message,
            "middle-out check disagrees with its canon: base 10, field 3, claim 1000000000000005; \
             check submission 7 (survivors 1, checked 1, slices 1, 1 nice numbers); \
             canon submission 5 (survivors 0, checked 0, slices 1, 0 nice numbers). \
             The check reports 1 nice numbers the canon lacks. The canon is kept and the field keeps its level."
        );
        let field = |n: &str| a[0].field(n).map(str::to_string);
        assert_eq!(
            [
                "user",
                "client",
                "shape",
                "nice_numbers",
                "canon_user",
                "canon_client",
                "canon_nice_numbers",
                "lacking_numbers",
                "lacking_numbers_count"
            ]
            .map(field),
            [
                "test",
                "3.4.9-dev",
                "0,2",
                "[69]",
                "other",
                "3.4.8",
                "[]",
                "[69]",
                "1"
            ]
            .map(|v| Some(v.to_string()))
        );
        // disagreeing on counters only: ERROR without the sentence on numbers
        let a = accepted_alerts(&b1, &check);
        assert_eq!(levels(&a), [Level::ERROR]);
        assert!(!a[0].message.contains("lacks"), "{}", a[0].message);
        assert_eq!(a[0].field("lacking_numbers"), None);
    }

    /// What a line copies from a request is capped: strings at 64
    /// characters, lists at 8 numbers and their count; nothing from the
    /// request is in the message; every field has a name `emit` logs.
    #[test]
    fn what_a_line_copies_is_capped() {
        let long = "é".repeat(100);
        assert_eq!(capped(&long), format!("{}...", "é".repeat(64)));
        assert_eq!(capped(&"x".repeat(64)), "x".repeat(64));
        let numbers: Vec<u128> = (1..=64).collect();
        assert_eq!(capped_numbers(&numbers), "[1, 2, 3, 4, 5, 6, 7, 8, ...]");
        assert_eq!(capped_numbers(&numbers[..8]), "[1, 2, 3, 4, 5, 6, 7, 8]");
        assert_eq!(capped_numbers::<u128>(&[]), "[]");

        let mut v = body(1_000_000_000_000_005, 9, &[], 0);
        v["username"] = json!(long);
        v["client_version"] = json!("c".repeat(70));
        let b = parsed(&v);
        let mut check = recorded(ReplyStatus::Check, 64);
        check.matches_canon = Some(false);
        check.canon = Some((
            5,
            SubmittedResult {
                username: "u".repeat(1000),
                client_version: "v".into(),
                nice_numbers: (1..=64).collect(),
                shape: "0,2".into(),
                survivors: 0,
                checked: 0,
                slices: 1,
            },
        ));
        let mut alerts = accepted_alerts(&b, &check);
        alerts.extend(accepted_alerts(&b, &recorded(ReplyStatus::Canon, 64)));
        alerts.push(canon_missing_alert(&b, "field 3 ..."));
        alerts.push(telemetry_dropped_alert(&b, "it contains a NUL character"));
        let mut raw = body(1_000_000_000_000_005, 9, &[], 0);
        raw["nice_numbers"] = json!((0..1000).map(|n| "9".repeat(n)).collect::<Vec<_>>());
        raw["username"] = json!({"nested": "x".repeat(500)});
        alerts.push(
            refusal_alert(
                raw.to_string().as_bytes(),
                Status::UnprocessableEntity,
                &"m".repeat(300),
            )
            .unwrap(),
        );
        assert_eq!(alerts.len(), 5);
        for a in &alerts {
            assert!(!a.message.contains("éé"), "{}", a.message);
            assert!(!a.message.contains("ccc"), "{}", a.message);
            assert!(!a.message.contains("uuu"), "{}", a.message);
            for (name, value) in &a.fields {
                assert!(FIELD_NAMES.contains(name), "{name}");
                assert!(value.chars().count() <= 8 * 70 + 16, "{name}: {value}");
            }
        }
        assert_eq!(alerts[0].field("user"), Some(capped(&long).as_str()));
        assert_eq!(
            alerts[0].field("canon_user"),
            Some(format!("{}...", "u".repeat(64)).as_str())
        );
        assert_eq!(
            alerts[0].field("canon_nice_numbers"),
            Some("[1, 2, 3, 4, 5, 6, 7, 8, ...]")
        );
        assert_eq!(alerts[0].field("canon_nice_numbers_count"), Some("64"));
        let refused = &alerts[4];
        assert_eq!(refused.field("nice_numbers_count"), Some("1000"));
        assert_eq!(
            refused.field("answer"),
            Some(format!("{}...", "m".repeat(64)).as_str())
        );
        assert!(refused.field("user").unwrap().ends_with("..."));
        assert_eq!(refused.field("user").unwrap().chars().count(), 67);
    }

    /// The line for a refused body: only when it reports nice numbers.
    #[test]
    fn alert_of_a_refused_body() {
        let b = body(1_000_000_000_000_005, 9, &["69"], 1).to_string();
        let a = refusal_alert(b.as_bytes(), Status::UnprocessableEntity, "not nice").unwrap();
        assert_eq!(a.level, Level::ERROR);
        assert_eq!(
            a.message,
            "middle-out submission with nice numbers refused (422)"
        );
        assert_eq!(
            a.fields,
            [
                ("answer", "not nice".to_string()),
                ("nice_numbers", "[\"69\"]".to_string()),
                ("nice_numbers_count", "1".to_string()),
                ("claim", "1000000000000005".to_string()),
                ("user", "\"test\"".to_string()),
                ("base", "10".to_string()),
                ("v_start", "\"101\"".to_string())
            ]
        );
        let none = body(1_000_000_000_000_005, 9, &[], 1).to_string();
        assert!(refusal_alert(none.as_bytes(), Status::Conflict, "x").is_none());
        assert!(refusal_alert(b"not json", Status::BadRequest, "x").is_none());
        let odd = r#"{"nice_numbers": [69]}"#;
        let a = refusal_alert(odd.as_bytes(), Status::BadRequest, "x").unwrap();
        assert_eq!(
            (a.field("nice_numbers"), a.field("claim")),
            (Some("[69]"), Some("(none)"))
        );
    }

    /// Without a database both endpoints answer 503 (retried by the client),
    /// a body that does not parse still 400.
    #[test]
    fn without_a_database_both_answer_503() {
        let c = client(pool("postgres://nobody:none@127.0.0.1:9/none"));
        assert_eq!(
            c.get("/claim/midout").dispatch().status(),
            Status::ServiceUnavailable
        );
        assert_eq!(
            post(&c, &body(1_000_000_000_000_000, 9, &["69"], 1)).0,
            Status::ServiceUnavailable
        );
        assert_eq!(post_raw(&c, "{}").0, Status::BadRequest);
    }
}
