//! Quick test: search one HMM profile against predicted proteins to debug 0-hits issue.
use crispr_cas_finder_core::casfinder::{MAX_DOMAIN_INCLUSION_EVALUE, MIN_PROFILE_COVERAGE};
use crispr_cas_finder_core::hmmer_core::{
    alphabet::Alphabet,
    background::BackgroundModel,
    modelconfig,
    pipeline::search::{CapacityHints, FilterPolicy, SearchOutcome, SearchPlan, SearchQuery},
    profile::Profile,
    sequence::DigitalSequence,
};
use crispr_cas_finder_core::hmmer_io::HmmFile;
use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: {} <profile.hmm> <proteins.faa>", args[0]);
        std::process::exit(1);
    }

    let hmm_path = &args[1];
    let faa_path = &args[2];

    // Parse proteins
    let abc = Alphabet::amino();
    let faa_content = std::fs::read_to_string(faa_path).expect("read faa");
    let mut targets: Vec<DigitalSequence> = Vec::new();
    let mut current_name = String::new();
    let mut current_seq = Vec::new();
    for line in faa_content.lines() {
        if let Some(header) = line.strip_prefix('>') {
            if !current_name.is_empty() && !current_seq.is_empty() {
                targets.push(DigitalSequence::from_bytes(
                    &current_name,
                    &current_seq,
                    &abc,
                ));
            }
            current_name = header
                .split(char::is_whitespace)
                .next()
                .unwrap_or_default()
                .to_string();
            current_seq = Vec::new();
        } else {
            current_seq.extend_from_slice(line.trim().as_bytes());
        }
    }
    if !current_name.is_empty() && !current_seq.is_empty() {
        targets.push(DigitalSequence::from_bytes(
            &current_name,
            &current_seq,
            &abc,
        ));
    }
    println!("Loaded {} protein targets", targets.len());
    if let Some(t) = targets.first() {
        println!("  First target: name={}, len={}", t.name, t.len());
    }

    // Parse HMM
    let mut hfp = HmmFile::open(hmm_path, None).expect("open hmm");
    let (_habc, hmm) = hfp.read().expect("read hmm");
    println!("HMM: name={}, nodes={}", hmm.name, hmm.num_nodes);

    let avg_len = if targets.is_empty() {
        400
    } else {
        targets.iter().map(|s| s.len()).sum::<usize>() / targets.len()
    };
    println!("Average target length: {}", avg_len);

    let bg = BackgroundModel::new(&abc);
    let mut gm = Profile::new(hmm.num_nodes, &abc);
    modelconfig::profile_config(&hmm, &bg, &mut gm, avg_len);

    let query = SearchQuery::from_configured_profile(gm, bg).expect("query config");
    // First run with default filters to check what happens
    let plan = SearchPlan::builder(query)
        .filters(FilterPolicy::default())
        .build()
        .expect("search plan config");
    let mut worker = plan
        .spawn_worker(CapacityHints {
            target_length: avg_len,
        })
        .expect("spawn worker");

    let mut total_hits = 0;
    let mut total_domains = 0;
    let mut total_included = 0;
    let mut passing_coverage = 0;
    // The E-value of a domain is its P-value times the number of targets.
    let database_size = targets.len().max(1) as f64;
    let mut filter_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();

    for seq in &targets {
        let is_target = seq.name == "CP014688.1_298";
        if is_target {
            println!("  >>> Target seq CP014688.1_298: len={}", seq.len());
        }
        let report = worker.search(seq).expect("search");
        if is_target {
            println!(
                "  >>> trace: null_score={:?}, msv_filter={:?}, vit_filter={:?}, fwd_raw={:?}, domain_count={}, filter={:?}",
                report.trace.null_score,
                report.trace.msv_filter_score,
                report.trace.viterbi_filter_score,
                report.trace.forward_raw_score,
                report.trace.domain_count,
                report.trace.filter_reason,
            );
        }
        match report.outcome {
            SearchOutcome::Hit(ref hit) => {
                total_hits += 1;
                if is_target {
                    println!(
                        "  >>> Got Hit for CP014688.1_298, {} domains",
                        hit.domains.len()
                    );
                }
                for domain in &hit.domains {
                    total_domains += 1;
                    // Print ALL domains for target or high-scoring
                    if is_target || domain.bitscore > 20.0 {
                        println!(
                            "  DOM: seq={} score={:.1} pvalue={:.2e} hmm={}-{}/{} aln={}-{}/{} env={}-{} env_score={:.1} bias={:.1}",
                            hit.name,
                            domain.bitscore,
                            domain.log_pvalue.exp(),
                            domain.hmm_from,
                            domain.hmm_to,
                            hmm.num_nodes,
                            domain.alignment_start,
                            domain.alignment_end,
                            seq.len(),
                            domain.envelope_start,
                            domain.envelope_end,
                            domain.envelope_score,
                            domain.domain_bias,
                        );
                    }
                    // What the Cas search keeps: a domain under the inclusion
                    // E-value that covers enough of the profile.
                    let i_evalue = domain.log_pvalue.exp() * database_size;
                    if !i_evalue.is_finite() || i_evalue > MAX_DOMAIN_INCLUSION_EVALUE {
                        continue;
                    }
                    total_included += 1;
                    let prof_cov =
                        (domain.hmm_to - domain.hmm_from + 1) as f64 / hmm.num_nodes as f64;
                    if prof_cov >= MIN_PROFILE_COVERAGE {
                        passing_coverage += 1;
                        println!(
                            "  HIT: {} score={:.1} i_evalue={:.2e} prof_cov={:.3} hmm={}-{} aln={}-{}",
                            hit.name,
                            domain.bitscore,
                            i_evalue,
                            prof_cov,
                            domain.hmm_from,
                            domain.hmm_to,
                            domain.alignment_start,
                            domain.alignment_end,
                        );
                    }
                }
            }
            SearchOutcome::Filtered(reason) => {
                if is_target {
                    println!("  >>> CP014688.1_298 FILTERED: {:?}", reason);
                }
                let key = format!("{:?}", reason);
                *filter_counts.entry(key).or_insert(0) += 1;
            }
        }
    }

    println!("\nSummary:");
    println!("  Sequences with any hit: {}", total_hits);
    println!("  Total domains: {}", total_domains);
    println!(
        "  Domains under the inclusion E-value ({MAX_DOMAIN_INCLUSION_EVALUE}): {total_included}"
    );
    println!("  Of those, covering the profile (>={MIN_PROFILE_COVERAGE}): {passing_coverage}");
    println!("  Filter reasons:");
    for (reason, count) in &filter_counts {
        println!("    {:?}: {}", reason, count);
    }
}
