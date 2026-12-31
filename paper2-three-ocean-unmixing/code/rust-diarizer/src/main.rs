//! Standalone CLI for six-channel streaming underwater hydrophone array unmixing.

use physeter_dsp::alpha_diarizer::run_alpha_diarize_cli;
use std::env;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 || args[1] != "alpha-diarize" {
        eprintln!(
            "Usage: physeter-dsp alpha-diarize <clicks.csv> <ribbon1s.csv> <input1.flac> [input2.flac ...]"
        );
        std::process::exit(2);
    }

    let out_clicks = PathBuf::from(&args[2]);
    let out_ribbon = PathBuf::from(&args[3]);
    if let Err(e) = run_alpha_diarize_cli(&out_clicks, &out_ribbon, &args[4..]) {
        eprintln!("[error] {}", e);
        std::process::exit(1);
    }
}
