//! Order a finished tree walk without moving full node records at each comparison.
pub(super) type Request = (f64, usize, u32, u8, i32, i32, i32, bool);

/// Descending `total_cmp` as an ascending unsigned key. Keep *every* bit,
/// including signed zero and NaN payloads, and break ties in walk order.
fn priority(value: f64) -> u64 {
    let bits = value.to_bits();
    if value.is_sign_negative() { bits } else { bits ^ (u64::MAX >> 1) }
}

pub(super) fn schedule(mut walk: Vec<Request>, queue: &mut Vec<Request>) {
    // Reuse only a queue that already fits and is no larger than the previous
    // implementation would retain. On growth keep the ordinary stable sort.
    if walk.len() < 4096
        || queue.capacity() < walk.len()
        || queue.capacity() > walk.capacity()
        || walk.windows(2).all(|p| !p[0].0.total_cmp(&p[1].0).is_lt())
    {
        walk.sort_by(|a, b| b.0.total_cmp(&a.0));
        *queue = walk;
        return;
    }
    let mut order: Vec<_> = walk.iter().enumerate().map(|(i, r)| (priority(r.0), i)).collect();
    order.sort_unstable();
    queue.clear();
    queue.extend(order.into_iter().map(|(_, i)| walk[i]));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{hint::black_box, time::Instant};

    fn walk(n: usize) -> Vec<Request> {
        (0..n)
            .map(|i| {
                let x = (i / 4 % 128) as i32 - 60;
                let y = (i / 512 % 8) as i32 - 5;
                let z = (i / 4096) as i32;
                let distance = ((x * x + y * y + z * z) as f64).sqrt() * 16.0;
                let key = 4096.0 / (64.0 + distance) * if x < 0 { 0.25 } else { 1.0 };
                (key, n - i, i as u32, (i % 10) as u8, x, y, z, i & 1 == 0)
            })
            .collect()
    }

    fn reference(mut input: Vec<Request>, queue: &mut Vec<Request>) {
        input.sort_by(|a, b| b.0.total_cmp(&a.0));
        *queue = input;
    }

    fn check(mut rows: Vec<Request>) {
        let mut actual = vec![(3.0, 0, 3, 0, 2, 1, 0, true); rows.len()];
        schedule(rows.clone(), &mut actual);
        for size in [rows.len() / 2, rows.len() * 2] {
            let mut other = Vec::with_capacity(size);
            schedule(rows.clone(), &mut other);
            assert!(other.capacity() <= rows.len());
            assert!(other.iter().map(|r| r.1).eq(actual.iter().map(|r| r.1)));
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        assert_eq!(actual.len(), rows.len());
        for (mut a, mut b) in actual.into_iter().zip(rows) {
            assert_eq!(a.0.to_bits(), b.0.to_bits());
            a.0 = 0.0;
            b.0 = 0.0;
            assert_eq!(a, b);
        }
    }

    #[test]
    fn exact_order_for_short_large_equal_and_signed_priorities() {
        for n in [0, 1, 1024, 4095, 4096, 4097, 25000] {
            let mut rows = walk(n);
            check(rows.clone());
            rows.reverse();
            check(rows.clone());
            for r in &mut rows {
                r.0 = 1.0;
            }
            check(rows);
        }
        let mut rows = walk(10000);
        for (i, r) in rows.iter_mut().enumerate() {
            r.0 = match i % 11 {
                0 => -0.0,
                1 => 0.0,
                2 => f64::INFINITY,
                3 => f64::NEG_INFINITY,
                4 => f64::NAN,
                5 => -f64::NAN,
                _ => f64::from_bits((i as u64).wrapping_mul(0x9e3779b97f4a7c15)),
            };
        }
        check(rows);
    }

    #[test]
    #[ignore = "CPU scheduling timings"]
    fn ordering_cost() {
        for n in [2048, 8000, 24000, 64000] {
            let input = walk(n);
            let mut queue = input.clone();
            for compact in [false, true, false, true] {
                let mut times = Vec::new();
                for pass in 0..45 {
                    let rows = black_box(input.clone());
                    let start = Instant::now();
                    if compact {
                        schedule(rows, &mut queue);
                    } else {
                        reference(rows, &mut queue);
                    }
                    black_box(&queue);
                    if pass >= 5 {
                        times.push(start.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                times.sort_by(f64::total_cmp);
                println!(
                    "requests={n} compact={compact} median_ms={:.4} p95_ms={:.4}",
                    (times[19] + times[20]) * 0.5,
                    times[37]
                );
            }
        }
    }
}
