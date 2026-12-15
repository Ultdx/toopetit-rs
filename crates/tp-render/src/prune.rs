//! A program without what its scene leaves off. The driver goes through every line of a program, those behind a condition that never holds with
//! them, once for each place a function is called from: a terrain without rivers, caves nor noises took 21 s to open, 4 without their code.
//!
//! What is off is written in the text (`tell`): a field of the uniform that is nothing for this scene as a number, an `override` as a
//! `const`. The conditions that then hold always, or never, leave their one branch (`pruned`), and the functions no one calls any more go.

use naga::compact::{KeepUnused, compact};
use naga::{Block, Expression, Function, Literal, Module, Statement};

use crate::error::RenderError;

/// `code` with each `name` of `values` written as its value, where it stands as a whole word.
pub(crate) fn tell(code: &str, values: &[(&str, String)]) -> String {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = code.to_string();
    for (name, value) in values {
        let mut next = String::with_capacity(out.len());
        let mut rest = out.as_str();
        while let Some(at) = rest.find(name) {
            let end = at + name.len();
            let alone = !rest[..at].ends_with(|c| word(c) || c == '.') && !rest[end..].starts_with(word);
            next.push_str(&rest[..at]);
            next.push_str(if alone { value } else { name });
            rest = &rest[end..];
        }
        next.push_str(rest);
        out = next;
    }
    out
}

/// `code` with its `override name: type = …;` written as constants.
pub(crate) fn settle(code: &str, values: &[(&str, String)]) -> String {
    let mut out = String::with_capacity(code.len());
    for line in code.lines() {
        let told = line.strip_prefix("override ").and_then(|l| {
            let (name, rest) = l.split_once(':')?;
            let (_, value) = values.iter().find(|(n, _)| *n == name.trim())?;
            Some(format!("const {}: {} = {value};", name.trim(), rest.split('=').next()?.trim()))
        });
        out.push_str(told.as_deref().unwrap_or(line));
        out.push('\n');
    }
    out
}

/// The program `code` says, without the branches that are never taken nor the functions never called.
pub(crate) fn pruned(name: &str, code: &str) -> Result<Module, RenderError> {
    let mut module = naga::front::wgsl::parse_str(code).map_err(|e| RenderError::Config(format!("{name}: {}", e.emit_to_string(code))))?;
    let told: Vec<Option<bool>> = module
        .constants
        .iter()
        .map(|(_, c)| if let Expression::Literal(Literal::Bool(b)) = module.global_expressions[c.init] { Some(b) } else { None })
        .collect();
    let fold = |f: &mut Function| {
        let sure = |e| match f.expressions[e] {
            Expression::Literal(Literal::Bool(b)) => Some(b),
            Expression::Constant(c) => told[c.index()],
            _ => None,
        };
        f.body = folded(&f.body, &sure);
        // (`compact` keeps what has a name: a call's result whose call is gone would be the result of nothing)
        f.named_expressions.clear();
    };
    module.functions.iter_mut().for_each(|(_, f)| fold(f));
    module.entry_points.iter_mut().for_each(|e| fold(&mut e.function));
    compact(&mut module, KeepUnused::No);
    Ok(module)
}

/// `block` with each sure condition's one branch in its place. What follows a way out of the block is left out with the rest.
fn folded(block: &Block, sure: &impl Fn(naga::Handle<Expression>) -> Option<bool>) -> Block {
    let mut out = Block::with_capacity(block.len());
    for (statement, span) in block.span_iter() {
        let made = match statement {
            Statement::If { condition, accept, reject } => match sure(*condition) {
                Some(holds) => {
                    out.extend_block(folded(if holds { accept } else { reject }, sure));
                    if out.last().is_some_and(leaves) {
                        break;
                    }
                    continue;
                }
                None => Statement::If { condition: *condition, accept: folded(accept, sure), reject: folded(reject, sure) },
            },
            Statement::Block(b) => Statement::Block(folded(b, sure)),
            Statement::Loop { body, continuing, break_if } => Statement::Loop { body: folded(body, sure), continuing: folded(continuing, sure), break_if: *break_if },
            Statement::Switch { selector, cases } => Statement::Switch {
                selector: *selector,
                cases: cases.iter().map(|c| naga::SwitchCase { value: c.value, body: folded(&c.body, sure), fall_through: c.fall_through }).collect(),
            },
            other => other.clone(),
        };
        out.push(made, *span);
    }
    out
}

/// Whether nothing after `s` is reached in its block.
fn leaves(s: &Statement) -> bool {
    matches!(s, Statement::Return { .. } | Statement::Break | Statement::Continue | Statement::Kill)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_off_leaves_nothing() {
        let code = "struct U { rivers: i32, riversMost: i32, mode: i32 };
@group(0) @binding(0) var<uniform> R: U;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
override CRACKS: bool = true;
override SIDES: i32 = 4;
fn river(k: i32) -> f32 { return sin(f32(k)); }
fn crack(k: i32) -> f32 { return cos(f32(k)); }
fn noise(k: i32) -> f32 { return tan(f32(k)); }
fn map(k: i32) -> f32 { return f32(k + SIDES); }
fn relief(k: i32) -> f32 {
  if (R.mode == 2) { return map(k); }
  var h = noise(k);
  if (R.rivers > 0) { let v = river(k); h += v; }
  return h;
}
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
  let k = i32(id.x);
  if (CRACKS) { o[k] = crack(k); } else { o[k] = relief(k) + f32(R.riversMost); }
}";
        let made = |mode: &str, rivers: &str, cracks: &str| {
            let text = tell(&settle(code, &[("CRACKS", cracks.into()), ("SIDES", "2".into())]), &[("R.mode", mode.into()), ("R.rivers", rivers.into())]);
            assert!(text.contains("R.riversMost") && !text.contains("override"), "{text}");
            let m = pruned("test", &text).unwrap();
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).expect("a valid program");
            let mut names: Vec<String> = m.functions.iter().filter_map(|(_, f)| f.name.clone()).collect();
            names.sort();
            names.join(" ")
        };
        assert_eq!(made("2", "0", "false"), "map relief");
        assert_eq!(made("0", "0", "false"), "noise relief");
        assert_eq!(made("0", "R.rivers", "false"), "noise relief river");
        assert_eq!(made("R.mode", "R.rivers", "true"), "crack");
    }
}
