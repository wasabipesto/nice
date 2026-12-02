//! The server's reading of a middle-out submission (`POST /submit/midout`):
//! the body as it is parsed, and every check of it against the claim's field
//! that needs no database. The database side (which claim, which field, what
//! was recorded before) is `db_util::midout`.
//!
//! The checks run in the order of the endpoint's answers:
//!
//! 1. [`parse_submission`]: the body parses as a [`SubmissionBody`] (`400`)
//!    with at most [`MAX_NICE_NUMBERS`] nice numbers (`422`); no string of
//!    it holds a NUL, which PostgreSQL cannot store (`400`; in the
//!    telemetry the telemetry is dropped instead); its telemetry is an
//!    object (`400`) of at most [`TELEMETRY_MAX_BYTES`] (larger is refused,
//!    `413`).
//! 2. (database) the claim id is a middle-out claim. `404`.
//! 3. [`check_against_field`]: the submitted field equals the claim's row;
//!    each nice number is one of the field's `n` ([`Coord::field_contains`])
//!    and is nice; the counters are present, the shape can search the field,
//!    `slices` is the field's slice count under it, and `checked` is at most
//!    `survivors`. `422`.
//! 4. (database) the same claim submitted before: [`SubmittedResult::same`]
//!    decides between `already_recorded` and `409`; a further search of a
//!    field searched before is compared with its canon by
//!    [`SubmittedResult::agrees`].

use super::coord::Coord;
use super::cpu::Shape;
use super::wire::{FieldId, TELEMETRY_MAX_BYTES, parse_coordinate_id};
use crate::client_process::get_num_unique_digits;
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::Value;

/// The largest submission body the server reads, in bytes (a real one is
/// about 1.5 kB); larger is refused with `413`.
pub const MAX_BODY_BYTES: usize = 1 << 20;

/// The most nice numbers a submission may report; more is refused with
/// `422`. A field holds at most a handful (none is known at base 64), so
/// this only bounds what a faulty or hostile body makes the server check
/// and log.
pub const MAX_NICE_NUMBERS: usize = 64;

/// A submission as the server reads it: the wire's `Submission`, with the
/// counters optional (a body without them is a search with no evidence of
/// work, refused with `422` by [`check_against_field`]) and the telemetry
/// optional.
#[derive(Debug, Deserialize, Clone, PartialEq)]
pub struct SubmissionBody {
    pub claim_id: u128,
    pub username: String,
    pub client_version: String,
    pub field: FieldId,
    #[serde(with = "super::wire::dec_vec")]
    pub nice_numbers: Vec<u128>,
    pub shape: String,
    #[serde(default)]
    pub survivors: Option<u64>,
    #[serde(default)]
    pub checked: Option<u64>,
    #[serde(default)]
    pub slices: Option<u64>,
    #[serde(default)]
    pub telemetry: Option<Value>,
    /// Why the body's telemetry was dropped by [`parse_submission`], if it
    /// was (the submission is still recorded, without it).
    #[serde(skip)]
    pub telemetry_dropped: Option<String>,
}

/// Why a body was refused before its claim was looked up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BodyRefusal {
    /// Not a submission (`400`).
    Malformed(String),
    /// Too large, or its telemetry is (`413`).
    TooLarge(String),
    /// More than [`MAX_NICE_NUMBERS`] nice numbers (`422`).
    TooManyNumbers(String),
}

/// Read a submission body (check 1).
///
/// A NUL in a key or string of the telemetry drops the telemetry (noted in
/// [`SubmissionBody::telemetry_dropped`]); the search is still recorded.
///
/// # Errors
/// A body over [`MAX_BODY_BYTES`], one that does not parse as a
/// [`SubmissionBody`], more than [`MAX_NICE_NUMBERS`] nice numbers,
/// telemetry that is not an object, telemetry over [`TELEMETRY_MAX_BYTES`]
/// when serialized, or a NUL in `username`, `client_version`, `shape` or
/// `field.coordinate`.
pub fn parse_submission(body: &[u8]) -> Result<SubmissionBody, BodyRefusal> {
    if body.len() > MAX_BODY_BYTES {
        return Err(BodyRefusal::TooLarge(format!(
            "a body of {} bytes: at most {MAX_BODY_BYTES}",
            body.len()
        )));
    }
    let mut parsed: SubmissionBody = serde_json::from_slice(body)
        .map_err(|e| BodyRefusal::Malformed(format!("malformed submission: {e}")))?;
    if parsed.nice_numbers.len() > MAX_NICE_NUMBERS {
        return Err(BodyRefusal::TooManyNumbers(format!(
            "the submission reports {} nice numbers: at most {MAX_NICE_NUMBERS}",
            parsed.nice_numbers.len()
        )));
    }
    // PostgreSQL stores no NUL in a string or in JSONB: such a body could
    // never be recorded, so it is refused here rather than failing the write.
    for (name, text) in [
        ("username", &parsed.username),
        ("client_version", &parsed.client_version),
        ("shape", &parsed.shape),
        ("field.coordinate", &parsed.field.coordinate),
    ] {
        if text.contains('\0') {
            return Err(BodyRefusal::Malformed(format!(
                "{name} contains a NUL character"
            )));
        }
    }
    // The telemetry is optional and never read by the server: a NUL in it
    // (a device name from a driver, say) drops it, as the n-range submit
    // drops an oversized one, rather than refusing the search.
    if parsed.telemetry.as_ref().is_some_and(has_nul) {
        parsed.telemetry = None;
        parsed.telemetry_dropped = Some("it contains a NUL character".to_string());
    }
    if let Some(t) = &parsed.telemetry {
        if !t.is_object() {
            return Err(BodyRefusal::Malformed(
                "telemetry is not an object".to_string(),
            ));
        }
        let len = t.to_string().len();
        if len > TELEMETRY_MAX_BYTES {
            return Err(BodyRefusal::TooLarge(format!(
                "telemetry of {len} bytes: at most {TELEMETRY_MAX_BYTES}"
            )));
        }
    }
    Ok(parsed)
}

/// Whether any string or key in a JSON value contains a NUL.
fn has_nul(v: &Value) -> bool {
    match v {
        Value::String(s) => s.contains('\0'),
        Value::Array(a) => a.iter().any(has_nul),
        Value::Object(o) => o.iter().any(|(k, v)| k.contains('\0') || has_nul(v)),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

/// A field row as the server stores it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldRow {
    pub base: u32,
    pub coordinate: String,
    pub v_start: u128,
    pub v_size: u128,
    pub n_count: u128,
}

impl FieldRow {
    /// The coordinate the row names.
    ///
    /// # Errors
    /// A coordinate id that does not parse, or digit positions the base
    /// cannot have.
    pub fn coord(&self) -> Result<Coord> {
        let (k0, k1, q0) = parse_coordinate_id(&self.coordinate)?;
        Coord::with_digits(self.base, k0, k1, q0)
    }
}

/// A join shape `F0,K` (decimal, no sign, no leading zero).
///
/// # Errors
/// Anything else.
pub fn parse_shape(s: &str) -> Result<Shape> {
    let canonical = |x: &str| {
        !x.is_empty() && x.bytes().all(|c| c.is_ascii_digit()) && (x == "0" || !x.starts_with('0'))
    };
    let parsed = s.split_once(',').and_then(|(a, b)| {
        (canonical(a) && canonical(b)).then(|| Some((a.parse().ok()?, b.parse().ok()?)))?
    });
    match parsed {
        Some((f0, k)) => Ok(Shape { f0, k }),
        None => anyhow::bail!("shape {s:?} is not F0,K"),
    }
}

/// The number of slices of a field under a shape: each value of the
/// field's fixed digits `[q0, k1)` times every value of the slice's free
/// digits `[f0, q0)` and `[k1, k − 1)` (`Shape::slices_of`).
///
/// # Errors
/// A shape that cannot search the coordinate's fields, a field that is not
/// whole quanta, or a count past `u128`.
pub fn slice_count(c: &Coord, shape: Shape, v_start: u128, v_size: u128) -> Result<u128> {
    shape.fits(c)?;
    let ts = c.field_digits(v_start, v_size)?;
    let b = u128::from(c.b());
    let free = b.checked_pow(c.q0() - shape.f0).and_then(|lo| {
        b.checked_pow(shape.k - 1 - c.k1())
            .and_then(|hi| lo.checked_mul(hi))
    });
    let count = free.and_then(|f| f.checked_mul(ts.end - ts.start));
    count.ok_or_else(|| anyhow::anyhow!("the slice count of shape {shape:?} overflows"))
}

/// Checks 3–5 of a submission against the claim's field: why the body is
/// not a search of it (`422`), or `Ok`.
///
/// # Errors
/// The first problem found, as a message for the client.
pub fn check_against_field(body: &SubmissionBody, row: &FieldRow, c: &Coord) -> Result<(), String> {
    let f = &body.field;
    let mut differ = Vec::new();
    if f.base != row.base {
        differ.push(format!("base {} (the claim's: {})", f.base, row.base));
    }
    if f.coordinate != row.coordinate {
        differ.push(format!(
            "coordinate {:?} (the claim's: {:?})",
            f.coordinate, row.coordinate
        ));
    }
    if f.v_start != row.v_start {
        differ.push(format!(
            "v_start {} (the claim's: {})",
            f.v_start, row.v_start
        ));
    }
    if f.v_size != row.v_size {
        differ.push(format!("v_size {} (the claim's: {})", f.v_size, row.v_size));
    }
    if f.range_size != row.n_count {
        differ.push(format!(
            "range_size {} (the claim's: {})",
            f.range_size, row.n_count
        ));
    }
    if !differ.is_empty() {
        return Err(format!(
            "the submission describes another field: {}",
            differ.join(", ")
        ));
    }

    if !body.nice_numbers.windows(2).all(|w| w[0] < w[1]) {
        return Err("nice_numbers are not ascending and distinct".to_string());
    }
    for &n in &body.nice_numbers {
        let inside = c
            .field_contains(row.v_start, row.v_size, n)
            .map_err(|e| e.to_string())?;
        if !inside {
            return Err(format!("nice number {n} is not in the field"));
        }
        if get_num_unique_digits(n, row.base) != row.base {
            return Err(format!("{n} is not nice in base {}", row.base));
        }
    }

    let (Some(survivors), Some(checked), Some(slices)) =
        (body.survivors, body.checked, body.slices)
    else {
        return Err("the counters survivors, checked and slices must all be present".to_string());
    };
    let shape = parse_shape(&body.shape).map_err(|e| e.to_string())?;
    let want = slice_count(c, shape, row.v_start, row.v_size).map_err(|e| e.to_string())?;
    if u128::from(slices) != want {
        return Err(format!(
            "slices {slices}, but the field has {want} slices under shape {}",
            body.shape
        ));
    }
    if checked > survivors {
        return Err(format!("checked {checked} exceeds survivors {survivors}"));
    }
    Ok(())
}

/// What a submission records about its search: what a resubmission under
/// the same claim must repeat, and what a check is compared on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubmittedResult {
    pub username: String,
    pub client_version: String,
    pub nice_numbers: Vec<u128>,
    pub shape: String,
    pub survivors: u64,
    pub checked: u64,
    pub slices: u64,
}

impl SubmittedResult {
    /// The result of a body that passed [`check_against_field`].
    ///
    /// # Errors
    /// A counter is missing (the check refuses that first).
    pub fn of_body(body: &SubmissionBody) -> Result<Self> {
        let (Some(survivors), Some(checked), Some(slices)) =
            (body.survivors, body.checked, body.slices)
        else {
            anyhow::bail!("a submission without its counters");
        };
        ensure!(checked <= survivors, "checked exceeds survivors");
        Ok(Self {
            username: body.username.clone(),
            client_version: body.client_version.clone(),
            nice_numbers: body.nice_numbers.clone(),
            shape: body.shape.clone(),
            survivors,
            checked,
            slices,
        })
    }

    /// The same submission again (a resubmission after a lost reply):
    /// everything but the telemetry is equal. The field is equal already
    /// (check 3 compares it with the claim's row).
    #[must_use]
    pub fn same(&self, other: &Self) -> bool {
        self == other
    }

    /// A further search agrees with the canon: the same nice numbers, and
    /// the same counters when the shape is the same (the counters are
    /// properties of shape and field).
    #[must_use]
    pub fn agrees(&self, canon: &Self) -> bool {
        self.nice_numbers == canon.nice_numbers
            && (self.shape != canon.shape
                || (self.survivors, self.checked, self.slices)
                    == (canon.survivors, canon.checked, canon.slices))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Base 10, coordinate `midout:0,1,0`: digit 0 of n is the field's fixed
    /// digit, so the field at `v_start` 101 is every n ending in 9 (49 ... 99),
    /// which holds the nice number 69.
    fn b10_row() -> FieldRow {
        FieldRow {
            base: 10,
            coordinate: "midout:0,1,0".to_string(),
            v_start: 101,
            v_size: 6,
            n_count: 6,
        }
    }

    fn b10_body_json() -> Value {
        serde_json::from_slice(B10_BODY).unwrap()
    }

    const B10_BODY: &[u8] =
        br#"{"claim_id": 1000000000000000, "username": "test", "client_version": "3.4.9-dev",
                "field": {"base": 10, "coordinate": "midout:0,1,0", "v_start": "101", "v_size": "6",
                          "range_size": "6"},
                "nice_numbers": ["69"], "shape": "0,2", "survivors": 1, "checked": 1, "slices": 1,
                "telemetry": {"route": "midout"}}"#;

    fn b10_body() -> SubmissionBody {
        parse_submission(B10_BODY).unwrap()
    }

    fn check(body: &SubmissionBody) -> Result<(), String> {
        let row = b10_row();
        check_against_field(body, &row, &row.coord().unwrap())
    }

    /// A NUL in a string of the body outside the telemetry is refused as
    /// malformed; in the telemetry it drops the telemetry and nothing else.
    #[test]
    fn a_nul_in_any_string_is_malformed() {
        let ok = b10_body_json();
        let parsed = parse_submission(ok.to_string().as_bytes()).unwrap();
        assert_eq!(parsed.telemetry_dropped, None);
        assert!(parsed.telemetry.is_some());
        for (path, value) in [
            ("/username", serde_json::json!("a\u{0}")),
            ("/client_version", serde_json::json!("\u{0}")),
            ("/shape", serde_json::json!("0,2\u{0}")),
            ("/field/coordinate", serde_json::json!("midout:0,1,0\u{0}")),
        ] {
            let mut v = ok.clone();
            *v.pointer_mut(path).unwrap() = value;
            match parse_submission(v.to_string().as_bytes()) {
                Err(BodyRefusal::Malformed(m)) => assert!(m.contains("NUL"), "{path}: {m}"),
                other => panic!("{path}: {other:?}"),
            }
        }
        for telemetry in [
            serde_json::json!({"a": ["b", {"c": "\u{0}"}]}),
            serde_json::json!({"\u{0}": true}),
            // dropped before its size is looked at
            serde_json::json!({"pad": "x".repeat(TELEMETRY_MAX_BYTES), "k": "\u{0}"}),
        ] {
            let mut v = ok.clone();
            v["telemetry"] = telemetry;
            let b = parse_submission(v.to_string().as_bytes()).unwrap();
            assert_eq!(b.telemetry, None);
            assert_eq!(
                b.telemetry_dropped.as_deref(),
                Some("it contains a NUL character")
            );
            assert_eq!(
                SubmittedResult::of_body(&b).unwrap(),
                SubmittedResult::of_body(&parsed).unwrap()
            );
        }
    }

    /// More than 64 nice numbers is refused before anything else looks at
    /// them; 64 parse.
    #[test]
    fn at_most_64_nice_numbers() {
        let mut v = b10_body_json();
        let numbers: Vec<String> = (0..64).map(|n| n.to_string()).collect();
        v["nice_numbers"] = serde_json::json!(numbers);
        assert_eq!(
            parse_submission(v.to_string().as_bytes())
                .unwrap()
                .nice_numbers
                .len(),
            64
        );
        let numbers: Vec<String> = (0..100_000).map(|n| n.to_string()).collect();
        v["nice_numbers"] = serde_json::json!(numbers);
        assert_eq!(
            parse_submission(v.to_string().as_bytes()),
            Err(BodyRefusal::TooManyNumbers(
                "the submission reports 100000 nice numbers: at most 64".to_string()
            ))
        );
    }

    /// A submission of a base-64 field, as the client sends it, parses.
    #[test]
    fn example_submission_parses() {
        let b = parse_submission(
            br#"{"claim_id": 1000000000000417, "username": "...", "client_version": "3.5.0",
 "field": {"base": 64, "coordinate": "midout:4,8,5", "v_start": "37778931862957161709568",
           "v_size": "144115188075855872", "range_size": "144115188075855872"},
 "nice_numbers": [], "shape": "4,10", "survivors": 0, "checked": 0, "slices": 4096, "telemetry": {}}"#,
        )
        .unwrap();
        assert_eq!(b.claim_id, 1_000_000_000_000_417);
        assert_eq!(b.field.v_size, 1 << 57);
        assert_eq!(
            (b.survivors, b.checked, b.slices),
            (Some(0), Some(0), Some(4096))
        );
        let row = FieldRow {
            base: 64,
            coordinate: "midout:4,8,5".to_string(),
            v_start: 37_778_931_862_957_161_709_568,
            v_size: 1 << 57,
            n_count: 1 << 57,
        };
        assert_eq!(check_against_field(&b, &row, &row.coord().unwrap()), Ok(()));
    }

    /// A real body passes; telemetry may be absent or null.
    #[test]
    fn a_search_of_the_field_passes() {
        assert_eq!(check(&b10_body()), Ok(()));
        let b = parse_submission(
            br#"{"claim_id": 7, "username": "u", "client_version": "v",
                "field": {"base": 10, "coordinate": "midout:0,1,0", "v_start": "101", "v_size": "6",
                          "range_size": "6"},
                "nice_numbers": [], "shape": "0,2", "survivors": 0, "checked": 0, "slices": 1}"#,
        )
        .unwrap();
        assert_eq!(b.telemetry, None);
        assert_eq!(check(&b), Ok(()));
    }

    /// Check 1: what does not parse is 400, what is too large 413.
    #[test]
    fn bodies_that_are_not_submissions_are_refused() {
        let malformed = |s: &str| {
            matches!(
                parse_submission(s.as_bytes()),
                Err(BodyRefusal::Malformed(_))
            )
        };
        let good = r#"{"claim_id": 7, "username": "u", "client_version": "v",
            "field": {"base": 10, "coordinate": "midout:0,1,0", "v_start": "101", "v_size": "6",
                      "range_size": "6"},
            "nice_numbers": [], "shape": "0,2", "survivors": 0, "checked": 0, "slices": 1, "telemetry": {}}"#;
        assert!(!malformed(good));
        assert!(malformed("not json"));
        assert!(malformed("[]"));
        assert!(malformed(
            &good.replace(r#""claim_id": 7"#, r#""claim_id": "7""#)
        ));
        assert!(malformed(
            &good.replace(r#""claim_id": 7"#, r#""claim_id": 7.5"#)
        ));
        assert!(malformed(&good.replace(r#""claim_id": 7,"#, "")));
        assert!(malformed(
            &good.replace(r#""v_start": "101""#, r#""v_start": 101"#)
        ));
        assert!(malformed(
            &good.replace(r#""v_start": "101""#, r#""v_start": "0101""#)
        ));
        assert!(malformed(
            &good.replace(r#""nice_numbers": []"#, r#""nice_numbers": [69]"#)
        ));
        assert!(malformed(
            &good.replace(r#""survivors": 0"#, r#""survivors": -1"#)
        ));
        assert!(malformed(
            &good.replace(r#""telemetry": {}"#, r#""telemetry": 3"#)
        ));
        let pad = "x".repeat(TELEMETRY_MAX_BYTES);
        let big = good.replace(
            r#""telemetry": {}"#,
            &format!(r#""telemetry": {{"p": "{pad}"}}"#),
        );
        assert!(matches!(
            parse_submission(big.as_bytes()),
            Err(BodyRefusal::TooLarge(_))
        ));
        let huge = vec![b' '; MAX_BODY_BYTES + 1];
        assert!(matches!(
            parse_submission(&huge),
            Err(BodyRefusal::TooLarge(_))
        ));
    }

    /// Check 3: every value of the field is compared with the claim's row.
    #[test]
    fn another_field_is_refused() {
        let mut b = b10_body();
        b.field.v_start = 95;
        b.nice_numbers.clear();
        let e = check(&b).unwrap_err();
        assert!(
            e.contains("another field") && e.contains("v_start 95"),
            "{e}"
        );
        let mut b = b10_body();
        b.field.v_size = 12;
        assert!(check(&b).unwrap_err().contains("v_size"));
        let mut b = b10_body();
        b.field.range_size = 5;
        assert!(check(&b).unwrap_err().contains("range_size"));
        let mut b = b10_body();
        b.field.coordinate = "midout:0,2,1".to_string();
        assert!(check(&b).unwrap_err().contains("coordinate"));
        let mut b = b10_body();
        b.field.base = 11;
        assert!(check(&b).unwrap_err().contains("base"));
    }

    /// Check 4: a number outside the field, one that is not nice, and a list
    /// out of order are refused; 69 in its field passes.
    #[test]
    fn nice_numbers_are_checked() {
        let mut b = b10_body();
        b.nice_numbers = vec![68];
        // 68 ends in 8: another field
        assert!(check(&b).unwrap_err().contains("not in the field"));
        b.nice_numbers = vec![59];
        assert!(check(&b).unwrap_err().contains("not nice"));
        b.nice_numbers = vec![1000];
        assert!(check(&b).unwrap_err().contains("not in the field"));
        b.nice_numbers = vec![69, 69];
        assert!(check(&b).unwrap_err().contains("ascending"));
        b.nice_numbers = vec![];
        assert_eq!(check(&b), Ok(()));
    }

    /// Membership goes through the coordinate: at base 10 under
    /// `midout:0,1,0`, every n of the range is in exactly one of the ten
    /// fields, the one of its last digit.
    #[test]
    fn every_n_is_in_the_field_of_its_fixed_digits() {
        let c = Coord::with_digits(10, 0, 1, 0).unwrap();
        let q = c.quantum();
        for n in c.start()..c.end() {
            let homes: Vec<u128> = (0..10)
                .filter(|t| c.field_contains(c.start() + t * q, q, n).unwrap())
                .collect();
            assert_eq!(homes, vec![n % 10], "n {n}");
        }
        assert!(!c.field_contains(c.start(), q, c.end()).unwrap());
        assert!(c.field_contains(c.start() + 1, q, 50).is_err());
    }

    /// Check 5: the counters must be present, the slice count right for the
    /// submitted shape, and `checked` at most `survivors`.
    #[test]
    fn counters_are_checked() {
        let mut b = b10_body();
        b.slices = None;
        assert!(check(&b).unwrap_err().contains("counters"));
        let mut b = b10_body();
        b.slices = Some(2);
        let e = check(&b).unwrap_err();
        assert!(e.contains("slices 2, but the field has 1"), "{e}");
        let mut b = b10_body();
        b.shape = "1,2".to_string();
        assert!(check(&b).unwrap_err().contains("cannot search"));
        let mut b = b10_body();
        b.shape = "0,02".to_string();
        assert!(check(&b).unwrap_err().contains("not F0,K"));
        let mut b = b10_body();
        b.checked = Some(2);
        assert!(check(&b).unwrap_err().contains("exceeds"));
    }

    /// The slice count is the number of slices `Shape::slices_of` lists, on a
    /// base where a field has more than one, and 4,096 for one base-64
    /// quantum under its shape.
    #[test]
    fn slice_count_is_the_slices_listed() {
        let c = Coord::with_digits(20, 1, 3, 2).unwrap();
        let q = c.quantum();
        let mut tried = 0;
        for shape in [
            Shape { f0: 0, k: 4 },
            Shape { f0: 1, k: 4 },
            Shape { f0: 2, k: 5 },
        ] {
            if shape.fits(&c).is_err() {
                continue;
            }
            tried += 1;
            for (t0, nq) in [(0u128, 1u128), (3, 2), (5, 7)] {
                let listed: u128 = (t0..t0 + nq)
                    .map(|t| shape.slices_of(&c, t).count() as u128)
                    .sum();
                assert_eq!(
                    slice_count(&c, shape, c.start() + t0 * q, nq * q).unwrap(),
                    listed,
                    "{shape:?} {t0} {nq}"
                );
            }
        }
        assert!(tried >= 2, "{tried} shapes fit");
        let c64 = Coord::for_base(64).unwrap();
        assert_eq!(
            slice_count(&c64, Shape::for_coord(&c64), c64.start(), c64.quantum()).unwrap(),
            4096
        );
    }

    /// A resubmission is the same when all but the telemetry is; a check
    /// agrees on the numbers, and on the counters only under the same shape.
    #[test]
    fn sameness_and_agreement() {
        let a = SubmittedResult::of_body(&b10_body()).unwrap();
        let mut b = b10_body();
        b.telemetry = Some(serde_json::json!({"other": true}));
        assert!(a.same(&SubmittedResult::of_body(&b).unwrap()));
        let mut other = a.clone();
        other.username = "someone".to_string();
        assert!(!a.same(&other));
        assert!(other.agrees(&a));
        let mut more = a.clone();
        more.survivors += 1;
        assert!(!a.same(&more) && !more.agrees(&a));
        more.shape = "0,3".to_string();
        assert!(
            more.agrees(&a),
            "counters of another shape are not compared"
        );
        let mut fewer = a.clone();
        fewer.nice_numbers.clear();
        assert!(!fewer.agrees(&a));
    }
}
