//! `tp-bench` — Automated validation and performance benchmark suite for `toopetit-rs`.
//!
//! Subcommands:
//!   tp-bench shaders    [--dir=shaders] [--naga-only]
//!   tp-bench column     [--scene=world|dunes|all] [--n=200] [--rounds=2]
//!   tp-bench ragdoll    [--count=16,32,64] [--warm=120] [--steps=300]
//!   tp-bench gen-parity [--scenes=dunes,mountains,test-rules,test-inclusions,test-landscape]
//!   tp-bench gpu        [--scenes=lab,dunes,mountains,test-forest,test-landscape] [--width=1280] [--height=720] [--frames=16]
//!   tp-bench collapse   [--steps=300]
//!   tp-bench crash
//!   tp-bench dig        [--cases=tunnel,shock,blade] [--cpu | --net] [--strokes=24] [--every=12] [--scale=1] [--csv=path] [--shots=folder]
//!   tp-bench fell       [--blows=4] [--every=240] [--seconds=40] [--list=12]   (what a forest cut again and again leaves awake)
//!   tp-bench fine       [--sizes=1,2,4,10]
//!   tp-bench water
//!   tp-bench load       [--load=half|full|both] [--steps=240]
//!   tp-bench limp       [--n=20] [--seconds=8] | --scene=demo-load [--actor=runner-woman] [--at=x,y,z] [--seconds=20]
//!   tp-bench stream     [--scene=dunes] [--at=x,z] [--speed=15] [--seconds=20] [--pool=0|n|off] [--free]
//!   tp-bench play       [--scenes=lab,dunes] [--minutes=3] [--seed=1] [--actions] [--only=slice,grab] [--threads=0]
//!   tp-bench city-blast [--four] [--radius=1.5] [--steps=120] [--scenes-dir=…]
//!   tp-bench actors     [--scene=test-models] [--actor=id] [--clip=run] [--with=JSON] [--at=0.5,0.9] [--from=yaw:pitch:distance:height;…] [--cost=8]
//!   tp-bench net        [--scene=test-river] [--bots=4] [--seconds=12] [--walk] [--blasts=0] [--spread=6] [--quic]

mod actors;
mod blow;
mod load;
mod city_blast;
mod collapse;
mod column;
mod crash;
mod dig;
mod fell;
mod fine;
mod gen_parity;
mod given;
mod gpu;
mod limp;
mod net;
mod play;
mod ragdoll;
mod shaders;
mod stream;
mod water;

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "Usage:\n  tp-bench shaders [--dir=shaders] [--naga-only]\n  tp-bench column [--scene=world|dunes|all] [--n=200] [--rounds=2]\n  tp-bench ragdoll [--count=16,32,64] [--warm=120] [--steps=300]\n  tp-bench gen-parity [--scenes=dunes,mountains,test-rules,test-inclusions,test-landscape]\n  tp-bench gpu [--scenes=lab,dunes,mountains,test-forest,test-landscape] [--width=1280] [--height=720] [--frames=16]\n  tp-bench collapse [--steps=300]\n  tp-bench crash\n  tp-bench dig [--cases=tunnel,shock,blade] [--cpu | --net]\n  tp-bench water\n  tp-bench load [--load=half|full|both] [--steps=240]
  tp-bench city-blast [--four] [--steps=120]
  tp-bench actors [--scene=test-models] [--actor=id] [--clip=run] [--at=0.5] [--cost=8]
  tp-bench net [--scene=test-river] [--bots=4] [--seconds=12] [--walk] [--blasts=0] [--quic]"
        );
        return ExitCode::FAILURE;
    }

    let sub = args[0].as_str();
    let rest = &args[1..];
    match sub {
        "shaders" => shaders::run(rest),
        "column" => column::run(rest),
        "ragdoll" => ragdoll::run(rest),
        "gen-parity" => gen_parity::run(rest),
        "gpu" => gpu::run(rest),
        "collapse" => collapse::run(rest),
        "crash" => crash::run(rest),
        "dig" => dig::run(rest),
        "fell" => fell::run(rest),
        "blow" => blow::run(rest),
        "fine" => fine::run(rest),
        "water" => water::run(rest),
        "stream" => stream::run(rest),
        "load" => load::run(rest),
        "limp" => limp::run(rest),
        "play" => play::run(rest),
        "city-blast" => city_blast::run(rest),
        "net" => net::run(rest),
        "actors" => actors::run(rest),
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
