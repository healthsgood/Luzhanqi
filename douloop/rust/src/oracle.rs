//! Exact minimum-move Oracle (1:1 port of PerfectDouCPP/src/ddz/oracle.cpp).

use std::cell::RefCell;
use std::sync::OnceLock;

use crate::cards::{rank_value, CardSet, NORMAL_RANKS, RANKS};
use crate::moves::{MIN_PAIR_CHAIN, MIN_PLANE, MIN_STRAIGHT};

const MAX_A: usize = 22;
const MAX_B: usize = 15;
const MAX_C: usize = 9;
const MAX_D: usize = 6;
const F_LEN: usize = MAX_A * MAX_B * MAX_C * MAX_D;

#[inline]
fn f_idx(a: usize, b: usize, c: usize, d: usize) -> usize {
    ((a * MAX_B + b) * MAX_C + c) * MAX_D + d
}

fn enum_loose_kickers<F: FnMut(i32, i32, i32, i32)>(
    a: i32,
    b: i32,
    c: i32,
    d: i32,
    need: i32,
    mut f: F,
) {
    for s in 0..=need.min(a) {
        let r1 = need - s;
        if r1 == 0 {
            f(a - s, b, c, d);
            continue;
        }
        for bp in 0..=b.min(r1) {
            for pu in bp..=(2 * bp).min(r1) {
                let r2 = r1 - pu;
                let pair_left_singles = 2 * bp - pu;
                if r2 == 0 {
                    f(a - s + pair_left_singles, b - bp, c, d);
                    continue;
                }
                for bt in 0..=c.min(r2) {
                    for tu in bt..=(3 * bt).min(r2) {
                        let r3 = r2 - tu;
                        for t2 in 0..=bt {
                            for t1 in 0..=(bt - t2) {
                                let t3 = bt - t1 - t2;
                                if t1 + 2 * t2 + 3 * t3 != tu {
                                    continue;
                                }
                                if r3 == 0 {
                                    f(a - s + pair_left_singles + t2, b - bp + t1, c - bt, d);
                                    continue;
                                }
                                for bd in 0..=d.min(r3) {
                                    for bu in bd..=(4 * bd).min(r3) {
                                        if bu != r3 {
                                            continue;
                                        }
                                        for u3 in 0..=bd {
                                            for u2 in 0..=(bd - u3) {
                                                for u1 in 0..=(bd - u2 - u3) {
                                                    let u4 = bd - u1 - u2 - u3;
                                                    if u1 + 2 * u2 + 3 * u3 + 4 * u4 != bu {
                                                        continue;
                                                    }
                                                    f(
                                                        a - s + pair_left_singles + t2 + u3,
                                                        b - bp + t1 + u2,
                                                        c - bt + u1,
                                                        d - bd,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn build_f_table() -> Vec<i8> {
    let mut table = vec![-1i8; F_LEN];
    table[f_idx(0, 0, 0, 0)] = 0;

    let f_get = |tbl: &[i8], a: i32, b: i32, c: i32, d: i32| -> i32 {
        if a < 0 || b < 0 || c < 0 || d < 0 {
            return 100;
        }
        let (au, bu, cu, du) = (a as usize, b as usize, c as usize, d as usize);
        if au >= MAX_A || bu >= MAX_B || cu >= MAX_C || du >= MAX_D {
            return a + b + c + d;
        }
        let v = tbl[f_idx(au, bu, cu, du)];
        if v < 0 {
            a + b + c + d
        } else {
            v as i32
        }
    };

    for total in 1..=20 {
        for a in 0..MAX_A {
            for b in 0..MAX_B {
                for c in 0..MAX_C {
                    for d in 0..MAX_D {
                        if a + 2 * b + 3 * c + 4 * d != total {
                            continue;
                        }
                        let (ai, bi, ci, di) = (a as i32, b as i32, c as i32, d as i32);
                        let mut best = ai + bi + ci + di;
                        if ai >= 1 {
                            best = best.min(1 + f_get(&table, ai - 1, bi, ci, di));
                        }
                        if bi >= 1 {
                            best = best.min(1 + f_get(&table, ai, bi - 1, ci, di));
                        }
                        if ci >= 1 {
                            best = best.min(1 + f_get(&table, ai, bi, ci - 1, di));
                        }
                        if di >= 1 {
                            best = best.min(1 + f_get(&table, ai, bi, ci, di - 1));
                        }
                        if ci >= 1 {
                            enum_loose_kickers(ai, bi, ci - 1, di, 1, |na, nb, nc, nd| {
                                best = best.min(1 + f_get(&table, na, nb, nc, nd));
                            });
                            if bi >= 1 {
                                best = best.min(1 + f_get(&table, ai, bi - 1, ci - 1, di));
                            }
                            if ci >= 2 {
                                best = best.min(1 + f_get(&table, ai + 1, bi, ci - 2, di));
                            }
                            if di >= 1 {
                                best = best.min(1 + f_get(&table, ai, bi, ci - 1, di - 1));
                            }
                        }
                        if di >= 1 {
                            enum_loose_kickers(ai, bi, ci, di - 1, 2, |na, nb, nc, nd| {
                                best = best.min(1 + f_get(&table, na, nb, nc, nd));
                            });
                            if bi >= 2 {
                                best = best.min(1 + f_get(&table, ai, bi - 2, ci, di - 1));
                            }
                            if bi >= 1 && ci >= 1 {
                                best = best.min(1 + f_get(&table, ai + 1, bi - 1, ci - 1, di - 1));
                            }
                            if ci >= 2 {
                                best = best.min(1 + f_get(&table, ai + 2, bi, ci - 2, di - 1));
                            }
                        }
                        table[f_idx(a, b, c, d)] = best as i8;
                    }
                }
            }
        }
    }
    table
}

fn f_dp(a: i32, b: i32, c: i32, d: i32) -> i32 {
    static F_TABLE: OnceLock<Vec<i8>> = OnceLock::new();
    let tbl = F_TABLE.get_or_init(build_f_table);
    if a < 0 || b < 0 || c < 0 || d < 0 {
        return 100;
    }
    let (au, bu, cu, du) = (a as usize, b as usize, c as usize, d as usize);
    if au >= MAX_A || bu >= MAX_B || cu >= MAX_C || du >= MAX_D {
        return a + b + c + d;
    }
    let v = tbl[f_idx(au, bu, cu, du)];
    if v < 0 {
        a + b + c + d
    } else {
        v as i32
    }
}

const CACHE_SLOTS: usize = 65536;
const CACHE_MASK: usize = CACHE_SLOTS - 1;

#[derive(Clone, Copy, Default)]
struct CacheEntry {
    key: u64,
    val: i8,
}

thread_local! {
    static MEMO: RefCell<Vec<CacheEntry>> = RefCell::new(vec![CacheEntry::default(); CACHE_SLOTS]);
}

#[inline]
fn pack_key(cnt: &[u8; RANKS]) -> u64 {
    let mut k = 0u64;
    for r in 0..RANKS {
        k |= (cnt[r] as u64) << (3 * r);
    }
    k
}

#[inline]
fn hash_key(mut k: u64) -> usize {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^= k >> 33;
    (k as usize) & CACHE_MASK
}

#[inline]
fn has_potential_chain(cnt: &[u8; RANKS]) -> bool {
    let (mut cur1, mut max1) = (0usize, 0usize);
    let (mut cur2, mut max2) = (0usize, 0usize);
    let (mut cur3, mut max3) = (0usize, 0usize);
    // Note: matching oracle.cpp (ranks 0..12 = 3..2, stop at 2 via rank check < 12)
    for r in 0..12 {
        let c = cnt[r];
        if c >= 1 {
            cur1 += 1;
            max1 = max1.max(cur1);
        } else {
            cur1 = 0;
        }
        if c >= 2 {
            cur2 += 1;
            max2 = max2.max(cur2);
        } else {
            cur2 = 0;
        }
        if c >= 3 {
            cur3 += 1;
            max3 = max3.max(cur3);
        } else {
            cur3 = 0;
        }
    }
    max1 >= MIN_STRAIGHT || max2 >= MIN_PAIR_CHAIN || max3 >= MIN_PLANE
}

fn lower_bound(cnt: &[u8; RANKS]) -> i32 {
    let (mut a, mut b, mut c, mut d) = (0i32, 0i32, 0i32, 0i32);
    for r in 0..NORMAL_RANKS {
        match cnt[r] {
            1 => a += 1,
            2 => b += 1,
            3 => c += 1,
            4 => d += 1,
            _ => {}
        }
    }
    let jokers = if cnt[13] > 0 && cnt[14] > 0 {
        1
    } else {
        (if cnt[13] > 0 { 1 } else { 0 }) + (if cnt[14] > 0 { 1 } else { 0 })
    };
    f_dp(a, b, c, d) + jokers
}

fn enum_wing_multisets<F: FnMut(&[u8; RANKS])>(
    cnt: &[u8; RANKS],
    rank: usize,
    need: u8,
    pick: &mut [u8; RANKS],
    f: &mut F,
) {
    if need == 0 {
        f(pick);
        return;
    }
    if rank == RANKS {
        return;
    }
    let mx = cnt[rank].min(need);
    for take in 0..=mx {
        pick[rank] = take;
        enum_wing_multisets(cnt, rank + 1, need - take, pick, f);
    }
    pick[rank] = 0;
}

fn enum_pair_combos<F: FnMut(&[usize])>(
    pair_ranks: &[usize],
    len: usize,
    idx: usize,
    start: usize,
    sel: &mut [usize],
    f: &mut F,
) {
    if idx == len {
        f(sel);
        return;
    }
    let np = pair_ranks.len();
    for x in start..=(np - (len - idx)) {
        sel[idx] = pair_ranks[x];
        enum_pair_combos(pair_ranks, len, idx + 1, x + 1, sel, f);
    }
}

fn solve(cnt: [u8; RANKS]) -> i32 {
    let key = pack_key(&cnt);
    if key == 0 {
        return 0;
    }
    let h = hash_key(key);
    let cached = MEMO.with(|m| {
        let tbl = m.borrow();
        let e = tbl[h];
        if e.key == key && e.val > 0 {
            Some(e.val as i32)
        } else {
            None
        }
    });
    if let Some(v) = cached {
        return v;
    }

    if !has_potential_chain(&cnt) {
        let ans = lower_bound(&cnt);
        MEMO.with(|m| {
            m.borrow_mut()[h] = CacheEntry {
                key,
                val: ans as i8,
            };
        });
        return ans;
    }

    let mut best = 100i32;
    if cnt[13] > 0 || cnt[14] > 0 {
        let mut rem = cnt;
        rem[13] = 0;
        rem[14] = 0;
        best = best.min(1 + solve(rem));
    }
    best = best.min(lower_bound(&cnt));

    if best > 1 {
        let configs = [(1u8, MIN_STRAIGHT, false), (2u8, MIN_PAIR_CHAIN, false), (3u8, MIN_PLANE, true)];
        for (repeat, min_len, trios) in configs {
            let mut i = 0usize;
            while i < NORMAL_RANKS {
                if cnt[i] < repeat {
                    i += 1;
                    continue;
                }
                let mut j = i;
                while j + 1 < NORMAL_RANKS
                    && cnt[j + 1] >= repeat
                    && rank_value(j + 1) - rank_value(j) == 1
                {
                    j += 1;
                }
                let run_len = j - i + 1;
                if run_len >= min_len {
                    for len in min_len..=run_len {
                        for s in i..=(j + 1 - len) {
                            let mut rem = cnt;
                            for x in 0..len {
                                rem[s + x] -= repeat;
                            }
                            if 1 + lower_bound(&rem) < best {
                                best = best.min(1 + solve(rem));
                            }
                            if trios {
                                if 4 * len <= 20 {
                                    let mut pick = [0u8; RANKS];
                                    enum_wing_multisets(&rem, 0, len as u8, &mut pick, &mut |w| {
                                        let mut after = rem;
                                        for r in 0..RANKS {
                                            after[r] -= w[r];
                                        }
                                        if 1 + lower_bound(&after) < best {
                                            best = best.min(1 + solve(after));
                                        }
                                    });
                                }
                                if 5 * len <= 20 {
                                    let pair_ranks: Vec<usize> =
                                        (0..NORMAL_RANKS).filter(|&r| rem[r] >= 2).collect();
                                    if pair_ranks.len() >= len {
                                        let mut sel = vec![0usize; len];
                                        enum_pair_combos(&pair_ranks, len, 0, 0, &mut sel, &mut |chosen| {
                                            let mut after = rem;
                                            for &r in chosen {
                                                after[r] -= 2;
                                            }
                                            if 1 + lower_bound(&after) < best {
                                                best = best.min(1 + solve(after));
                                            }
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                i = j + 1;
            }
        }
    }

    MEMO.with(|m| {
        m.borrow_mut()[h] = CacheEntry {
            key,
            val: best as i8,
        };
    });
    best
}

pub fn min_steps(hand: &CardSet) -> i32 {
    solve(hand.c)
}
