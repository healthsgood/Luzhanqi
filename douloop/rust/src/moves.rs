//! Move type detection, move generation, and legal-action filtering (1:1 port of PerfectDouCPP / DouZero).

use std::collections::HashSet;

use crate::cards::{rank_value, value_rank, CardSet, NORMAL_RANKS, RANKS};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum MoveType {
    Pass = 0,
    Single = 1,
    Pair = 2,
    Triple = 3,
    Bomb = 4,
    Rocket = 5,
    TripleOne = 6,
    TripleTwo = 7,
    Straight = 8,
    PairStraight = 9,
    Plane = 10,
    PlaneSolo = 11,
    PlanePair = 12,
    FourTwo = 13,
    FourTwoPair = 14,
    Wrong = 15,
}

pub const MIN_STRAIGHT: usize = 5;
pub const MIN_PAIR_CHAIN: usize = 3;
pub const MIN_PLANE: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoveInfo {
    pub kind: MoveType,
    pub rank: i32,
    pub len: usize,
}

impl Default for MoveInfo {
    fn default() -> Self {
        Self {
            kind: MoveType::Wrong,
            rank: -1,
            len: 1,
        }
    }
}

#[inline]
fn values_of(m: &CardSet) -> Vec<i32> {
    let mut v = Vec::with_capacity(m.total());
    for r in 0..RANKS {
        let val = rank_value(r);
        for _ in 0..m.c[r] {
            v.push(val);
        }
    }
    v
}

#[inline]
fn continuous(v: &[i32]) -> bool {
    for i in 1..v.len() {
        if v[i] - v[i - 1] != 1 {
            return false;
        }
    }
    true
}

fn for_each_combination<F: FnMut(&[usize])>(n: usize, num: usize, mut f: F) {
    if num == 0 || num > n {
        return;
    }
    let mut idx: Vec<usize> = (0..num).collect();
    loop {
        f(&idx);
        let mut i = num;
        while i > 0 {
            i -= 1;
            if idx[i] != i + n - num {
                idx[i] += 1;
                for j in (i + 1)..num {
                    idx[j] = idx[j - 1] + 1;
                }
                break;
            }
            if i == 0 {
                return;
            }
        }
    }
}

fn from_ranks(ranks: &[usize], repeat: u8) -> CardSet {
    let mut m = CardSet::empty();
    for &r in ranks {
        m.add(r, repeat);
    }
    m
}

fn dedupe(moves: &mut Vec<CardSet>) {
    let mut seen = HashSet::with_capacity(moves.len() * 2 + 1);
    moves.retain(|m| seen.insert(m.key()));
}

pub fn detect_move(m: &CardSet) -> MoveInfo {
    let mut info = MoveInfo::default();
    let size = m.total();

    if size == 0 {
        info.kind = MoveType::Pass;
        return info;
    }
    if size == 1 {
        for r in 0..RANKS {
            if m.c[r] != 0 {
                info.kind = MoveType::Single;
                info.rank = r as i32;
                return info;
            }
        }
    }
    if size == 2 {
        for r in 0..NORMAL_RANKS {
            if m.c[r] == 2 {
                info.kind = MoveType::Pair;
                info.rank = r as i32;
                return info;
            }
        }
        if m.c[13] == 1 && m.c[14] == 1 {
            info.kind = MoveType::Rocket;
            return info;
        }
        return info;
    }
    if size == 3 {
        for r in 0..RANKS {
            if m.c[r] == 3 {
                info.kind = MoveType::Triple;
                info.rank = r as i32;
                return info;
            }
        }
        return info;
    }
    if size == 4 {
        for r in 0..NORMAL_RANKS {
            if m.c[r] == 4 {
                info.kind = MoveType::Bomb;
                info.rank = r as i32;
                return info;
            }
        }
        let mut distinct = 0;
        let mut tri_rank = -1;
        for r in 0..RANKS {
            if m.c[r] == 3 {
                tri_rank = r as i32;
                distinct += 1;
            } else if m.c[r] == 1 {
                distinct += 1;
            } else if m.c[r] != 0 {
                return info;
            }
        }
        if distinct == 2 && tri_rank >= 0 {
            info.kind = MoveType::TripleOne;
            info.rank = tri_rank;
            return info;
        }
        return info;
    }

    let vals = values_of(m);
    if continuous(&vals) {
        info.kind = MoveType::Straight;
        info.rank = value_rank(vals[0]) as i32;
        info.len = size;
        return info;
    }

    if size == 5 {
        let mut distinct = 0;
        let mut tri_rank = -1;
        for r in 0..RANKS {
            if m.c[r] == 3 {
                tri_rank = r as i32;
                distinct += 1;
            } else if m.c[r] == 2 {
                distinct += 1;
            } else if m.c[r] != 0 {
                return info;
            }
        }
        if distinct == 2 && tri_rank >= 0 {
            info.kind = MoveType::TripleTwo;
            info.rank = tri_rank;
            return info;
        }
        return info;
    }

    let mut by_count = [0usize; 9];
    let mut distinct = 0usize;
    let mut present = Vec::with_capacity(RANKS);
    for r in 0..RANKS {
        let c = m.c[r] as usize;
        if c > 0 {
            by_count[c] += 1;
            distinct += 1;
            present.push(r);
        }
    }

    if size == 6 && (distinct == 2 || distinct == 3) && by_count[4] == 1 && (by_count[2] == 1 || by_count[1] == 2) {
        info.kind = MoveType::FourTwo;
        for r in 0..RANKS {
            if m.c[r] == 4 {
                info.rank = r as i32;
                break;
            }
        }
        return info;
    }
    if size == 8 && (((distinct == 3 || distinct == 2) && by_count[4] == 1 && by_count[2] == 2) || by_count[4] == 2) {
        info.kind = MoveType::FourTwoPair;
        for r in (0..RANKS).rev() {
            if m.c[r] == 4 {
                info.rank = r as i32;
                break;
            }
        }
        return info;
    }

    if distinct == by_count[2] {
        let pair_vals: Vec<i32> = present.iter().map(|&r| rank_value(r)).collect();
        if continuous(&pair_vals) {
            info.kind = MoveType::PairStraight;
            info.rank = present[0] as i32;
            info.len = distinct;
            return info;
        }
    }
    if distinct == by_count[3] {
        let trio_vals: Vec<i32> = present.iter().map(|&r| rank_value(r)).collect();
        if continuous(&trio_vals) {
            info.kind = MoveType::Plane;
            info.rank = present[0] as i32;
            info.len = distinct;
            return info;
        }
    }

    if by_count[3] >= MIN_PLANE {
        let mut tri_ranks = Vec::new();
        let mut solo_count = 0usize;
        let mut pair_count = 0usize;
        let mut bad = false;
        for r in 0..RANKS {
            match m.c[r] {
                3 => tri_ranks.push(r),
                1 => solo_count += 1,
                2 => pair_count += 1,
                0 => {}
                _ => {
                    bad = true;
                    break;
                }
            }
        }
        if !bad {
            let tri_vals: Vec<i32> = tri_ranks.iter().map(|&r| rank_value(r)).collect();
            if continuous(&tri_vals) {
                let n_tri = tri_ranks.len();
                if n_tri == solo_count + 2 * pair_count {
                    info.kind = MoveType::PlaneSolo;
                    info.rank = tri_ranks[0] as i32;
                    info.len = n_tri;
                    return info;
                }
                if n_tri == pair_count && distinct == 2 * n_tri {
                    info.kind = MoveType::PlanePair;
                    info.rank = tri_ranks[0] as i32;
                    info.len = n_tri;
                    return info;
                }
            }
            if tri_ranks.len() == 4 {
                let check_sub = |from: usize| {
                    let sub = [
                        rank_value(tri_ranks[from]),
                        rank_value(tri_ranks[from + 1]),
                        rank_value(tri_ranks[from + 2]),
                    ];
                    continuous(&sub)
                };
                if check_sub(1) {
                    info.kind = MoveType::PlaneSolo;
                    info.rank = tri_ranks[1] as i32;
                    info.len = 3;
                    return info;
                }
                if check_sub(0) {
                    info.kind = MoveType::PlaneSolo;
                    info.rank = tri_ranks[0] as i32;
                    info.len = 3;
                    return info;
                }
            }
        }
    }

    info
}

#[inline]
pub fn is_bomb_like(m: &CardSet) -> bool {
    let t = detect_move(m).kind;
    t == MoveType::Bomb || t == MoveType::Rocket
}

fn gen_singles(present: &[usize]) -> Vec<CardSet> {
    present
        .iter()
        .map(|&r| {
            let mut m = CardSet::empty();
            m.add(r, 1);
            m
        })
        .collect()
}

fn gen_pairs(hand: &CardSet) -> Vec<CardSet> {
    let mut out = Vec::new();
    for r in 0..RANKS {
        if hand.c[r] >= 2 {
            let mut m = CardSet::empty();
            m.add(r, 2);
            out.push(m);
        }
    }
    out
}

fn gen_triples(hand: &CardSet) -> Vec<CardSet> {
    let mut out = Vec::new();
    for r in 0..RANKS {
        if hand.c[r] >= 3 {
            let mut m = CardSet::empty();
            m.add(r, 3);
            out.push(m);
        }
    }
    out
}

fn gen_bombs(hand: &CardSet) -> Vec<CardSet> {
    let mut out = Vec::new();
    for r in 0..NORMAL_RANKS {
        if hand.c[r] == 4 {
            let mut m = CardSet::empty();
            m.add(r, 4);
            out.push(m);
        }
    }
    out
}

fn gen_rocket(hand: &CardSet) -> Vec<CardSet> {
    if hand.c[13] >= 1 && hand.c[14] >= 1 {
        let mut m = CardSet::empty();
        m.add(13, 1);
        m.add(14, 1);
        vec![m]
    } else {
        vec![]
    }
}

fn gen_triple_solo(hand: &CardSet, present: &[usize]) -> Vec<CardSet> {
    let mut out = Vec::new();
    for t in 0..RANKS {
        if hand.c[t] < 3 {
            continue;
        }
        for &k in present {
            if k == t {
                continue;
            }
            let mut m = CardSet::empty();
            m.add(t, 3);
            m.add(k, 1);
            out.push(m);
        }
    }
    out
}

fn gen_triple_pair(hand: &CardSet) -> Vec<CardSet> {
    let mut out = Vec::new();
    for t in 0..RANKS {
        if hand.c[t] < 3 {
            continue;
        }
        for p in 0..NORMAL_RANKS {
            if p == t || hand.c[p] < 2 {
                continue;
            }
            let mut m = CardSet::empty();
            m.add(t, 3);
            m.add(p, 2);
            out.push(m);
        }
    }
    out
}

fn gen_serials(hand: &CardSet, repeat: u8, min_len: usize, fixed_len: usize) -> Vec<CardSet> {
    let mut ranks = Vec::new();
    for r in 0..RANKS {
        if hand.c[r] >= repeat {
            ranks.push(r);
        }
    }
    let mut runs = Vec::new();
    let mut i = 0;
    while i < ranks.len() {
        let mut j = i;
        while j + 1 < ranks.len() && rank_value(ranks[j + 1]) - rank_value(ranks[j]) == 1 {
            j += 1;
        }
        runs.push((i, j - i + 1));
        i = j + 1;
    }
    let mut out = Vec::new();
    for (start, longest) in runs {
        if longest < min_len {
            continue;
        }
        if fixed_len > 0 {
            if longest < fixed_len {
                continue;
            }
            for idx in 0..=(longest - fixed_len) {
                out.push(from_ranks(&ranks[start + idx..start + idx + fixed_len], repeat));
            }
        } else {
            for len in min_len..=longest {
                for idx in 0..=(longest - len) {
                    out.push(from_ranks(&ranks[start + idx..start + idx + len], repeat));
                }
            }
        }
    }
    out
}

fn gen_plane_solo(hand: &CardSet, fixed_len: usize) -> Vec<CardSet> {
    let planes = gen_serials(hand, 3, MIN_PLANE, fixed_len);
    let mut out = Vec::new();
    for pl in planes {
        let mut rest = Vec::new();
        let mut chain_len = 0;
        for r in 0..RANKS {
            if pl.c[r] == 3 {
                chain_len += 1;
                continue;
            }
            for _ in 0..hand.c[r] {
                rest.push(rank_value(r));
            }
        }
        for_each_combination(rest.len(), chain_len, |idx| {
            let mut m = pl;
            for &ii in idx {
                m.add(value_rank(rest[ii]), 1);
            }
            out.push(m);
        });
    }
    out
}

fn gen_plane_pair(hand: &CardSet, fixed_len: usize) -> Vec<CardSet> {
    let planes = gen_serials(hand, 3, MIN_PLANE, fixed_len);
    let mut out = Vec::new();
    for pl in planes {
        let mut cands = Vec::new();
        let mut chain_len = 0;
        for r in 0..RANKS {
            if pl.c[r] == 3 {
                chain_len += 1;
                continue;
            }
            if r < NORMAL_RANKS && hand.c[r] >= 2 {
                cands.push(r);
            }
        }
        for_each_combination(cands.len(), chain_len, |idx| {
            let mut m = pl;
            for &ii in idx {
                m.add(cands[ii], 2);
            }
            out.push(m);
        });
    }
    out
}

fn gen_four_two(hand: &CardSet) -> Vec<CardSet> {
    let mut out = Vec::new();
    for f in 0..NORMAL_RANKS {
        if hand.c[f] != 4 {
            continue;
        }
        let mut rest = Vec::new();
        for r in 0..RANKS {
            let n = hand.c[r] - if r == f { 4 } else { 0 };
            for _ in 0..n {
                rest.push(rank_value(r));
            }
        }
        for_each_combination(rest.len(), 2, |idx| {
            let mut m = CardSet::empty();
            m.add(f, 4);
            m.add(value_rank(rest[idx[0]]), 1);
            m.add(value_rank(rest[idx[1]]), 1);
            out.push(m);
        });
    }
    out
}

fn gen_four_two_pair(hand: &CardSet) -> Vec<CardSet> {
    let mut out = Vec::new();
    for f in 0..NORMAL_RANKS {
        if hand.c[f] != 4 {
            continue;
        }
        let mut pair_ranks = Vec::new();
        for r in 0..NORMAL_RANKS {
            if r != f && hand.c[r] >= 2 {
                pair_ranks.push(r);
            }
        }
        for_each_combination(pair_ranks.len(), 2, |idx| {
            let mut m = CardSet::empty();
            m.add(f, 4);
            m.add(pair_ranks[idx[0]], 2);
            m.add(pair_ranks[idx[1]], 2);
            out.push(m);
        });
    }
    out
}

pub fn gen_all_moves(hand: &CardSet) -> Vec<CardSet> {
    let present: Vec<usize> = (0..RANKS).filter(|&r| hand.c[r] > 0).collect();
    let mut out = Vec::new();
    out.extend(gen_singles(&present));
    out.extend(gen_pairs(hand));
    out.extend(gen_triples(hand));
    out.extend(gen_bombs(hand));
    out.extend(gen_rocket(hand));
    out.extend(gen_triple_solo(hand, &present));
    out.extend(gen_triple_pair(hand));
    out.extend(gen_serials(hand, 1, MIN_STRAIGHT, 0));
    out.extend(gen_serials(hand, 2, MIN_PAIR_CHAIN, 0));
    out.extend(gen_serials(hand, 3, MIN_PLANE, 0));
    out.extend(gen_plane_solo(hand, 0));
    out.extend(gen_plane_pair(hand, 0));
    out.extend(gen_four_two(hand));
    out.extend(gen_four_two_pair(hand));
    dedupe(&mut out);
    out
}

fn gen_by_type(hand: &CardSet, kind: MoveType, len: usize) -> Vec<CardSet> {
    let present: Vec<usize> = (0..RANKS).filter(|&r| hand.c[r] > 0).collect();
    let mut out = match kind {
        MoveType::Single => gen_singles(&present),
        MoveType::Pair => gen_pairs(hand),
        MoveType::Triple => gen_triples(hand),
        MoveType::Bomb => {
            let mut v = gen_bombs(hand);
            v.extend(gen_rocket(hand));
            v
        }
        MoveType::TripleOne => gen_triple_solo(hand, &present),
        MoveType::TripleTwo => gen_triple_pair(hand),
        MoveType::Straight => gen_serials(hand, 1, MIN_STRAIGHT, len),
        MoveType::PairStraight => gen_serials(hand, 2, MIN_PAIR_CHAIN, len),
        MoveType::Plane => gen_serials(hand, 3, MIN_PLANE, len),
        MoveType::PlaneSolo => gen_plane_solo(hand, len),
        MoveType::PlanePair => gen_plane_pair(hand, len),
        MoveType::FourTwo => gen_four_two(hand),
        MoveType::FourTwoPair => gen_four_two_pair(hand),
        _ => Vec::new(),
    };
    dedupe(&mut out);
    out
}

fn beats(mv: &CardSet, rival: &CardSet, rival_type: MoveType) -> bool {
    let a = detect_move(mv);
    let b = detect_move(rival);
    if a.kind == MoveType::Rocket {
        return true;
    }
    if a.kind == MoveType::Bomb && rival_type != MoveType::Bomb {
        return true;
    }
    match rival_type {
        MoveType::Single
        | MoveType::Pair
        | MoveType::Triple
        | MoveType::Bomb
        | MoveType::Straight
        | MoveType::PairStraight
        | MoveType::Plane => a.kind == rival_type && a.len == b.len && a.rank > b.rank,
        MoveType::TripleOne
        | MoveType::TripleTwo
        | MoveType::FourTwo
        | MoveType::FourTwoPair => a.kind == rival_type && a.rank > b.rank,
        MoveType::PlaneSolo | MoveType::PlanePair => {
            if a.kind != rival_type || a.len != b.len {
                return false;
            }
            let mut ra = -1i32;
            let mut rb = -1i32;
            for r in 0..RANKS {
                if mv.c[r] == 3 {
                    ra = r as i32;
                }
                if rival.c[r] == 3 {
                    rb = r as i32;
                }
            }
            ra > rb
        }
        _ => false,
    }
}

pub fn legal_moves(hand: &CardSet, to_beat: &CardSet) -> Vec<CardSet> {
    if to_beat.is_empty() {
        return gen_all_moves(hand);
    }
    let rival = detect_move(to_beat);
    if rival.kind == MoveType::Rocket {
        return vec![CardSet::empty()];
    }
    let mut moves = Vec::new();
    if rival.kind == MoveType::Bomb {
        for m in gen_by_type(hand, MoveType::Bomb, 0) {
            if beats(&m, to_beat, MoveType::Bomb) {
                moves.push(m);
            }
        }
    } else {
        for m in gen_by_type(hand, rival.kind, rival.len) {
            if beats(&m, to_beat, rival.kind) {
                moves.push(m);
            }
        }
        for m in gen_by_type(hand, MoveType::Bomb, 0) {
            if beats(&m, to_beat, rival.kind) {
                moves.push(m);
            }
        }
    }
    moves.push(CardSet::empty()); // pass
    moves
}
