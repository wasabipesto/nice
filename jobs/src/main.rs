//! Scheduled jobs for the nice project.
//!
//! By default this runs *incrementally*: only fields that received a new
//! detailed submission since the last run get their consensus re-evaluated,
//! and only chunks containing fields with any new submission get their
//! statistics recomputed. The boundary is the `job_state` watermark (the
//! highest submission id already processed), advanced at the end of each
//! successful run. Consensus and the derived statistics are pure functions of
//! a field's submissions, so a field with no new submissions cannot change -
//! with one exception:
//!
//! Manual edits that create no submission, such as disqualifying one, are
//! invisible to the watermark. After making one, run the full sweep:
//!
//! ```text
//! just jobs-full        # cargo run -r -p nice_jobs -- --full
//! ```
//!
//! `--full` re-evaluates every field with detailed submissions and recomputes
//! every chunk and base, exactly like the job always did, and then advances
//! the watermark like any other successful run.
//!
//! The same goes for the leaderboard and activity chart: they are derived from
//! daily search totals that each run only adds its new submissions to (see
//! `db_util::cache`), and a manual edit reaches them only when `--full`
//! rebuilds the totals from every submission.
//!
//! Middle-out bases (those with a `midout_bases` row) are skipped by the
//! per-base pass, which would zero their `bases` row: they have no `chunks`.
//! The middle-out pass (`db_util::midout_jobs`) reads only new middle-out
//! submissions: it recomputes the middle-out chunks holding their fields
//! (every middle-out chunk under `--full`) and those bases' progress, and
//! counts each qualified submission's `n_count` into the daily totals as
//! mode `midout`, behind its own cursor. With no middle-out rows it does
//! nothing; on a schema without the middle-out tables it says so once (WARN)
//! and is skipped. Each run ends the pass with one summary line of what the
//! middle-out tables hold that an operator must look at (WARN or ERROR when
//! there is any), and an ERROR line for each middle-out chunk whose fields
//! do not hold its range (reported as not searched).
//!
//! A jobs binary from before the middle-out pass must not run `--full` once
//! middle-out rows exist: it would rewrite those bases' rows as unsearched
//! (`minimum_cl` 255) and delete the middle-out credit.

#![warn(clippy::all, clippy::pedantic)]
#![allow(clippy::too_many_lines)]

use nice_common::DOWNSAMPLE_CUTOFF_PERCENT;
use nice_common::consensus;
use nice_common::db_util;
use nice_common::distribution_stats::{self, DistributionAccumulator};
use nice_common::number_stats::{self, NumbersAccumulator};
use nice_common::{FieldRecord, SubmissionRecord};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use db_util::job_state::WATERMARK_SAFETY_MARGIN;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let full = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => false,
        ["--full"] => true,
        _ => {
            eprintln!("usage: nice_jobs [--full]");
            std::process::exit(2);
        }
    };

    let started = Instant::now();

    // get db connection
    let mut conn = db_util::get_database_connection();
    println!("Database connection established. Scheduled jobs started.");

    // Establish the submission window for this run. The watermark and the
    // search totals' cursor are read even in full mode so a missing migration
    // fails here rather than at the end.
    let watermark = db_util::job_state::get_watermark(&mut conn).unwrap();
    db_util::job_state::get_cache_cursor(&mut conn).unwrap();
    let max_submission_id = db_util::submissions::get_max_submission_id(&mut conn).unwrap();
    // The middle-out pass needs the middle-out tables; without them (the
    // migration not applied) the n-range work runs as before.
    let midout_present = db_util::midout_jobs::midout_tables_present(&mut conn).unwrap();
    let (midout_bases, midout_cursor, max_midout_submission_id) = if midout_present {
        (
            db_util::midout_jobs::midout_base_ids(&mut conn).unwrap(),
            db_util::midout_jobs::get_midout_cursor(&mut conn).unwrap(),
            db_util::midout_jobs::max_midout_submission_id(&mut conn).unwrap(),
        )
    } else {
        eprintln!(
            "WARN: the middle-out tables are missing (schema/migrations/2026-12-02_midout.sql is not applied); the middle-out pass is skipped."
        );
        (HashSet::new(), 0, 0)
    };
    let window_start = if full { 0 } else { watermark };
    println!(
        "Mode: {}. Processing submissions {} through {}.",
        if full { "FULL SWEEP" } else { "incremental" },
        window_start + 1,
        max_submission_id
    );

    // Which chunks contain fields with new submissions (either mode - both
    // bump field check levels at submit time), and which fields need their
    // consensus (re-)evaluated (new detailed submissions only). In full mode
    // every chunk is a target and the per-base consensus query is used.
    let mut dirty_chunks_by_base: HashMap<u32, HashSet<u32>> = HashMap::new();
    let mut dirty_bases: HashSet<u32> = HashSet::new();
    let mut fields_by_base: HashMap<u32, Vec<FieldRecord>> = HashMap::new();
    if !full {
        for (base, chunk_id) in db_util::submissions::get_chunks_with_new_submissions(
            &mut conn,
            watermark,
            max_submission_id,
        )
        .unwrap()
        {
            dirty_bases.insert(base);
            if let Some(chunk_id) = chunk_id {
                dirty_chunks_by_base
                    .entry(base)
                    .or_default()
                    .insert(chunk_id);
            }
        }
        for field in db_util::fields::get_fields_with_new_detailed_submissions(
            &mut conn,
            watermark,
            max_submission_id,
        )
        .unwrap()
        {
            fields_by_base.entry(field.base).or_default().push(field);
        }
    }

    let mut skipped_bases: Vec<u32> = Vec::new();
    let mut skipped_midout_bases: Vec<u32> = Vec::new();
    let mut total_fields_evaluated: usize = 0;
    let mut total_fields_updated: usize = 0;
    let mut total_chunks_updated: usize = 0;

    // get all bases
    let bases = db_util::bases::get_all_bases(&mut conn).unwrap();
    for base_record in bases {
        let base = base_record.base;

        // Middle-out bases have no chunks: their progress is the middle-out
        // pass's below.
        if midout_bases.contains(&base) {
            skipped_midout_bases.push(base);
            continue;
        }

        if !full && !dirty_bases.contains(&base) {
            skipped_bases.push(base);
            continue;
        }

        println!("=== BASE {base} CONSENSUS ===");

        let fields_to_check: Vec<FieldRecord> = if full {
            db_util::fields::get_fields_in_base_with_detailed_subs(&mut conn, base).unwrap()
        } else {
            fields_by_base.remove(&base).unwrap_or_default()
        };

        let mut fields_evaluated: usize = 0;
        let mut fields_updated: usize = 0;
        for field in fields_to_check {
            fields_evaluated += 1;

            // Get all qualified and detailed submissions for the field
            let submissions = db_util::submissions::get_submissions_qualified_detailed_for_field(
                &mut conn,
                field.field_id,
            )
            .unwrap();

            // Establish the consensus
            let (canon_submission, check_level) =
                consensus::evaluate_consensus(&field, &submissions).unwrap();

            match &canon_submission {
                None => {
                    if field.canon_submission_id.is_some() || field.check_level > 1 {
                        println!(
                            "WARNING: Field #{} claimed to be checked (Submission #{:?}, CL{}) but no submissions were found, so it was reset to CL{}.",
                            field.field_id,
                            field.canon_submission_id,
                            field.check_level,
                            check_level
                        );
                        db_util::fields::update_field_canon_and_cl(
                            &mut conn,
                            field.field_id,
                            None,
                            check_level,
                        )
                        .unwrap();
                        fields_updated += 1;
                    }
                }
                #[allow(clippy::cast_possible_truncation)] // TODO: fix submission_id type mismatch
                Some(sub) => {
                    // Update the field if necessary
                    if field.canon_submission_id != Some(sub.submission_id as u32)
                        || field.check_level != check_level
                    {
                        db_util::fields::update_field_canon_and_cl(
                            &mut conn,
                            field.field_id,
                            Some(sub.submission_id as u32),
                            check_level,
                        )
                        .unwrap();
                        println!(
                            "Field #{}: CL{}, Canon Submission #{}, Updated!",
                            field.field_id, check_level, sub.submission_id
                        );
                        fields_updated += 1;
                    }
                }
            }
        }
        println!("Consensus: {fields_evaluated} fields evaluated, {fields_updated} updated.");
        total_fields_evaluated += fields_evaluated;
        total_fields_updated += fields_updated;

        println!("=== BASE {base} DOWNSAMPLING ===");

        // Get all chunks for the base, and decide which need recomputing.
        let chunks = db_util::chunks::get_chunks_in_base(&mut conn, base).unwrap();
        let target_chunk_ids: HashSet<u32> = if full {
            chunks.iter().map(|c| c.chunk_id).collect()
        } else {
            dirty_chunks_by_base.remove(&base).unwrap_or_default()
        };

        // Recompute field-level statistics for the target chunks only. Chunks
        // without new submissions cannot have changed: field check levels move
        // only at submit time or in the consensus pass above, and both imply a
        // new submission in this run's window.
        let chunk_stats_batch = if full {
            db_util::fields::get_chunk_stats_batch(&mut conn, base).unwrap()
        } else {
            let ids: Vec<u32> = target_chunk_ids.iter().copied().collect();
            db_util::fields::get_chunk_stats_for_chunks(&mut conn, &ids).unwrap()
        };
        let mut chunk_stats_map: HashMap<u32, _> = HashMap::new();
        for stats in chunk_stats_batch {
            #[allow(clippy::cast_sign_loss)]
            let chunk_id = stats.chunk_id as u32;
            chunk_stats_map.insert(chunk_id, stats);
        }

        let mut chunks_updated: usize = 0;
        for chunk in &chunks {
            if !target_chunk_ids.contains(&chunk.chunk_id) {
                continue;
            }
            let chunk_size = chunk.range_size;

            // Use pre-fetched stats
            let (minimum_cl, checked_niceonly, checked_detailed) =
                if let Some(stats) = chunk_stats_map.get(&chunk.chunk_id) {
                    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                    let minimum_cl = stats.minimum_cl as u8;

                    // Convert BigDecimal to u128
                    let checked_niceonly = stats
                        .checked_niceonly
                        .to_string()
                        .parse::<u128>()
                        .unwrap_or(0);
                    let checked_detailed = stats
                        .checked_detailed
                        .to_string()
                        .parse::<u128>()
                        .unwrap_or(0);

                    (minimum_cl, checked_niceonly, checked_detailed)
                } else {
                    // No stats found, chunk has no fields or all at CL0
                    (0, 0, 0)
                };

            #[allow(clippy::cast_precision_loss)]
            let chunk_percent_checked_detailed = checked_detailed as f32 / chunk_size as f32;

            // Update chunk record
            let mut updated_chunk = chunk.clone();
            updated_chunk.checked_niceonly = checked_niceonly;
            updated_chunk.checked_detailed = checked_detailed;
            updated_chunk.minimum_cl = minimum_cl;
            if chunk_percent_checked_detailed > DOWNSAMPLE_CUTOFF_PERCENT {
                // only update these detailed stats if we have a representative
                // sample; the chunk's canon submissions are fetched here (and
                // only here), bounding memory to one chunk at a time
                let submissions: Vec<SubmissionRecord> =
                    db_util::submissions::get_canon_submissions_for_chunk(
                        &mut conn,
                        chunk.chunk_id,
                    )
                    .unwrap();
                updated_chunk.distribution =
                    distribution_stats::downsample_distributions(&submissions, base);
                updated_chunk.numbers = number_stats::downsample_numbers(&submissions);
                let (niceness_mean, niceness_stdev) =
                    distribution_stats::mean_stdev_from_distribution(&updated_chunk.distribution);
                updated_chunk.niceness_mean = Some(niceness_mean);
                updated_chunk.niceness_stdev = Some(niceness_stdev);
            } else {
                // otherwise reset to "no data" default
                updated_chunk.distribution = Vec::new();
                updated_chunk.numbers = Vec::new();
                updated_chunk.niceness_mean = None;
                updated_chunk.niceness_stdev = None;
            }

            // save it
            if *chunk != updated_chunk {
                println!(
                    "Chunk #{}: CL{}, Checked {:.1}%, Updated!",
                    chunk.chunk_id,
                    minimum_cl,
                    chunk_percent_checked_detailed * 100f32
                );
                db_util::chunks::update_chunk(&mut conn, updated_chunk.chunk_id, updated_chunk)
                    .unwrap();
                chunks_updated += 1;
            }
        }
        println!(
            "Downsampling: {} of {} chunks recomputed, {} updated.",
            target_chunk_ids.len(),
            chunks.len(),
            chunks_updated
        );
        total_chunks_updated += chunks_updated;

        // Base-level totals come from the chunk rows just updated - reading
        // ~100 chunk rows instead of re-aggregating over every field.
        let (base_checked_niceonly, base_checked_detailed, base_minimum_cl) =
            db_util::chunks::get_base_totals_from_chunks(&mut conn, base).unwrap();

        #[allow(clippy::cast_precision_loss)]
        let base_percent_checked_detailed =
            base_checked_detailed as f32 / base_record.range_size as f32;

        print!("Base {base}: ");
        print!(
            "CL{}, Checked {:.1}%, ",
            base_minimum_cl,
            base_percent_checked_detailed * 100f32
        );

        // update base record
        let mut updated_base = base_record.clone();
        updated_base.checked_niceonly = base_checked_niceonly;
        updated_base.checked_detailed = base_checked_detailed;
        updated_base.minimum_cl = base_minimum_cl;
        if base_percent_checked_detailed > DOWNSAMPLE_CUTOFF_PERCENT {
            // only update these detailed stats if we have a representative
            // sample. The base-level aggregation streams the base's canon
            // submissions one chunk at a time through accumulators - the same
            // arithmetic as aggregating them all at once, without ever holding
            // more than one chunk's submissions in memory.
            let mut dist_acc = DistributionAccumulator::new(base);
            let mut num_acc = NumbersAccumulator::new();
            for chunk in &chunks {
                let submissions = db_util::submissions::get_canon_submissions_for_chunk(
                    &mut conn,
                    chunk.chunk_id,
                )
                .unwrap();
                dist_acc.fold(&submissions);
                num_acc.fold(&submissions);
            }
            updated_base.distribution = dist_acc.finalize();
            updated_base.numbers = num_acc.finalize();
            let (niceness_mean, niceness_stdev) =
                distribution_stats::mean_stdev_from_distribution(&updated_base.distribution);
            updated_base.niceness_mean = Some(niceness_mean);
            updated_base.niceness_stdev = Some(niceness_stdev);
            print!("Mean {niceness_mean:.2}, StDev {niceness_stdev:.2}, ");
        } else {
            // otherwise reset to "no data" default
            updated_base.distribution = Vec::new();
            updated_base.numbers = Vec::new();
            updated_base.niceness_mean = None;
            updated_base.niceness_stdev = None;
        }

        // save it
        if base_record == updated_base {
            println!("No change.");
        } else {
            db_util::bases::update_base(&mut conn, updated_base.base, updated_base).unwrap();
            println!("Updated!");
        }
        println!();
    }

    if !skipped_bases.is_empty() {
        println!(
            "Skipped {} bases with no new submissions: {skipped_bases:?}",
            skipped_bases.len()
        );
    }
    if !skipped_midout_bases.is_empty() {
        println!("Skipped middle-out bases: {skipped_midout_bases:?}");
    }

    // Middle-out progress (`midout_progress`).
    let progress = if midout_present {
        midout_progress(&mut conn, full, midout_cursor, max_midout_submission_id)
    } else {
        db_util::midout_jobs::MidoutProgress::default()
    };

    // Advance the watermark, held back by the safety margin (see its docs).
    // This runs only after every consensus and stats update above committed,
    // so a crash anywhere earlier leaves the window to be redone next run.
    let new_watermark = (max_submission_id - WATERMARK_SAFETY_MARGIN).max(watermark);
    db_util::job_state::set_watermark(&mut conn, new_watermark).unwrap();
    println!("Watermark advanced: {watermark} -> {new_watermark}.");

    println!("=== REFRESHING SEARCH CACHES ===");
    let totals_up_to = (max_submission_id - WATERMARK_SAFETY_MARGIN).max(0);
    if full {
        db_util::cache::rebuild_search_totals(&mut conn, totals_up_to).unwrap();
        println!("Search totals rebuilt through submission {totals_up_to}.");
    } else {
        for (after, up_to) in db_util::cache::update_search_totals(&mut conn, totals_up_to).unwrap()
        {
            println!(
                "Search totals: added submissions {} through {up_to}.",
                after + 1
            );
        }
    }
    // Middle-out credit, behind the same margin as the n-range totals.
    if midout_present {
        let midout_up_to = (max_midout_submission_id - WATERMARK_SAFETY_MARGIN).max(0);
        for (after, up_to) in db_util::midout_jobs::update_midout_totals(
            &mut conn,
            midout_up_to,
            db_util::cache::MAX_CACHE_WINDOW,
        )
        .unwrap()
        {
            println!(
                "Search totals: added middle-out submissions {} through {up_to}.",
                after + 1
            );
        }
    }
    db_util::cache::refresh_search_caches(&mut conn).unwrap();
    println!("Search caches refreshed.");

    println!(
        "Done in {:.1}s: {total_fields_evaluated} fields evaluated ({total_fields_updated} updated), {total_chunks_updated} chunks updated, {} middle-out chunks updated.",
        started.elapsed().as_secs_f32(),
        progress.chunks_updated
    );
}

/// The middle-out pass's progress: recompute the chunks of every submission
/// since the credit cursor (every chunk under `--full`) and every chunk
/// without fields; an ERROR line for each chunk whose fields do not hold its
/// range; then the middle-out totals and the findings not reported before.
fn midout_progress(
    conn: &mut db_util::PgConnection,
    full: bool,
    midout_cursor: i64,
    max_midout_submission_id: i64,
) -> db_util::midout_jobs::MidoutProgress {
    // The chunks of every submission since the credit cursor are
    // recomputed, the newest included: a chunk's statistics are a function
    // of its fields' current levels, so recomputing one again next run (the
    // cursor is held back like the watermark) costs a read and changes
    // nothing. No submission points at a chunk without fields, so those are
    // added every run.
    println!("=== MIDOUT PROGRESS ===");
    let midout_chunks = if full {
        db_util::midout_jobs::all_midout_chunks(conn).unwrap()
    } else {
        let mut ids = db_util::midout_jobs::chunks_with_new_midout_submissions(
            conn,
            midout_cursor,
            max_midout_submission_id,
        )
        .unwrap();
        ids.extend(db_util::midout_jobs::chunks_without_fields(conn).unwrap());
        ids.sort_unstable();
        ids.dedup();
        ids
    };
    let progress = db_util::midout_jobs::recompute_midout_chunks(conn, &midout_chunks).unwrap();
    for chunk in &progress.incomplete {
        eprintln!("ERROR: {chunk}.");
    }
    let scope = if full {
        "Every middle-out chunk".to_string()
    } else {
        format!(
            "Middle-out submissions {} through {max_midout_submission_id}",
            midout_cursor + 1
        )
    };
    println!(
        "{scope}: {} chunks recomputed, {} updated, {} bases updated.",
        progress.chunks_recomputed, progress.chunks_updated, progress.bases_updated
    );
    // The standing totals, every run; a missing canon row at ERROR until
    // an operator resets the field.
    let totals = db_util::midout_jobs::midout_totals(conn).unwrap();
    println!("{}", totals.summary());
    if let Some(line) = totals.missing_canon_line() {
        eprintln!("{line}");
    }
    // Disagreements and nice numbers at ERROR/WARN once: only those of
    // submissions above the findings cursor
    // (`midout_job_state.last_reported_submission_id`, not the credit
    // cursor), which moves in the same transaction after they are printed.
    match db_util::midout_jobs::midout_findings_watermark(conn).unwrap() {
        None => eprintln!(
            "WARN: the middle-out findings were not read: another session held midout_submissions for 2 s; the next run reports them."
        ),
        Some(up_to) => {
            let new = db_util::midout_jobs::report_new_midout_findings(conn, up_to, |new| {
                for line in new.lines() {
                    eprintln!("{line}");
                }
                Ok(())
            })
            .unwrap();
            if new.up_to > new.after {
                println!(
                    "Middle-out findings reported through submission {}.",
                    new.up_to
                );
            }
        }
    }
    progress
}
