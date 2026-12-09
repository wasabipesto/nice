#!/usr/bin/env rust-script
//! ```cargo
//! [dependencies]
//! nice_common = { path = "../common", features = ["database"] }
//! clap = "4.6"
//! read_input = "0.8"
//! ```
//!
//! Make a base a middle-out base: write its `bases` and `midout_bases` rows,
//! its progress chunks and one field per quantum of its coordinate (every
//! value of the digits the coordinate fixes), in one transaction, the fields
//! in batches of 10,000. Every field is checked with `Coord::field_digits`
//! and `Coord::n_count`; overlaps with fields the base already has, a base
//! that already exists as an n-range base, a base that has chunks and no
//! fields, a change of coordinate, and (unless `--any-coordinate`) a base
//! or coordinate no client build searches are refused. Reads `DATABASE_URL`.
//! `--help` prints the operator's notes (rollout, undo, resets).
//!
//! ```text
//! rust-script scripts/insert_midout_fields.rs --base 64
//! rust-script scripts/insert_midout_fields.rs --base 10 --coordinate midout:0,1,0 --any-coordinate
//! ```

use clap::Parser;
use nice_common::db_util::midout::{insert_midout_base_rows, plan_midout_base};
use nice_common::midout::coord::{Coord, coord_digits};
use nice_common::midout::wire::{coordinate_id, parse_coordinate_id};
use read_input::prelude::*;

#[derive(Parser)]
#[command(
    about = "Make a base a middle-out base: its bases, midout_bases, chunk and field rows.",
    after_long_help = nice_common::midout::OPERATOR_NOTES
)]
pub struct Cli {
    /// The base.
    #[arg(short, long)]
    base: u32,

    /// The coordinate, `midout:K0,K1,Q0` (default: the base's own).
    #[arg(short, long)]
    coordinate: Option<String>,

    /// Accept a base or coordinate no client build searches (small bases,
    /// for tests against the CPU reference; bases 68-70, which have a
    /// coordinate but no client path).
    #[arg(long)]
    any_coordinate: bool,
}

fn main() {
    let cli = Cli::parse();
    let base = cli.base;
    let coordinate = match cli.coordinate {
        Some(c) => c,
        None => {
            let (k0, k1, q0) = coord_digits(base).unwrap_or_else(|| {
                panic!("base {base} has no default coordinate; give --coordinate")
            });
            coordinate_id(k0, k1, q0)
        }
    };
    let (k0, k1, q0) = parse_coordinate_id(&coordinate).unwrap();
    let coord = Coord::with_digits(base, k0, k1, q0).unwrap();
    // A field no client searches stops every client that draws it.
    if !coord.is_searched_by_clients() && !cli.any_coordinate {
        panic!(
            "no client build searches base {base} under '{coordinate}' (clients search bases {:?} under their known coordinates); pass --any-coordinate to insert it anyway",
            nice_common::midout::coord::CLIENT_BASES
        );
    }
    let plan = plan_midout_base(&coord).unwrap();

    println!("Base {base}, coordinate {coordinate}:");
    println!(
        "  n range:  [{}, {}), {} n",
        coord.start(),
        coord.end(),
        coord.end() - coord.start()
    );
    println!("  v range:  [{}, {})", coord.start(), coord.v_end());
    println!("  quantum:  {} of v", coord.quantum());
    println!(
        "  fields:   {} (one quantum each; every one checked)",
        plan.fields.len()
    );
    println!("  chunks:   {}", plan.chunks.len());
    for (i, c) in plan.chunks.iter().enumerate() {
        if i < 3 || i + 3 >= plan.chunks.len() {
            println!(
                "    chunk {i}: v [{}, {}), {} n",
                c.v_start, c.v_end, c.n_count
            );
        } else if i == 3 {
            println!("    ...");
        }
    }
    println!();
    print!("Add to database? [y/N] ");
    let confirm = input::<String>().get();
    if !["y", "Y", "ye", "yes"].contains(&confirm.as_str()) {
        return;
    }

    let mut conn = nice_common::db_util::get_database_connection();
    let started = std::time::Instant::now();
    match insert_midout_base_rows(&mut conn, base, &coordinate) {
        Ok(done) => println!(
            "Inserted base {base}: {} chunks, {} fields, in {:.1}s.",
            done.chunks,
            done.fields,
            started.elapsed().as_secs_f32()
        ),
        Err(e) => {
            eprintln!("Refused, nothing written: {e:#}");
            std::process::exit(1);
        }
    }
}
