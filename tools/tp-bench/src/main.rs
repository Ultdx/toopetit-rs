//! `tp-bench` — Automated validation and performance benchmark suite for `toopetit-rs`.
//!
//! Subcommands:
//!   tp-bench shaders [--dir=shaders] [--naga-only]
//!   tp-bench column  [--scene=monde|dunes|all] [--n=200] [--rounds=2]
//!   tp-bench ragdoll [--count=16,32,64] [--warm=120] [--steps=300]

mod column;
mod ragdoll;
mod shaders;

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "Usage:\n  tp-bench shaders [--dir=shaders] [--naga-only]\n  tp-bench column [--scene=monde|dunes|all] [--n=200] [--rounds=2]\n  tp-bench ragdoll [--count=16,32,64] [--warm=120] [--steps=300]"
        );
        return ExitCode::FAILURE;
    }

    let sub = args[0].as_str();
    let rest = &args[1..];
    match sub {
        "shaders" => shaders::run(rest),
        "column" => column::run(rest),
        "ragdoll" => ragdoll::run(rest),
        other => {
            eprintln!("Unknown subcommand: {other}");
            ExitCode::FAILURE
        }
    }
}

pub fn flag_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let prefix = format!("--{name}=");
    args.iter().find_map(|a| a.strip_prefix(&prefix))
}

pub fn has_flag(args: &[String], name: &str) -> bool {
    let flag = format!("--{name}");
    args.iter().any(|a| a == &flag)
}
