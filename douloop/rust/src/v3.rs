//! DouLoop v3 zero-cheating encoder + batched env (`4x15` thermometer, PDC-grade structure,
//! split 报单/报双, relative `last_player`, `sz==nxt_n/prev_n`, `is_unbeatable_now`,
//! full `2x15` belief target, and `2x60` open-hand delta for unified `open_vgod`).
//!
//! Strictly separate from v2 (`182/32`) so all existing v2 checkpoints remain untouched.

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::thread;

use crate::batch::select_candidates_pub;
use crate::cards::{CardSet, Rng, NORMAL_RANKS, RANKS};
use crate::game::{Game, RulesConfig, DL_HIST_DIM, DL_MAX_HIST, DL_RULE_DIM, SEAT_LANDLORD};
use crate::moves::{detect_move, MoveInfo, MoveType, MIN_PAIR_CHAIN, MIN_PLANE, MIN_STRAIGHT};
use crate::oracle::min_steps;

pub const DL3_MAT_DIM: usize = 4 * RANKS; // 60
pub const DL3_OWN_DIM: usize = DL3_MAT_DIM + 4 * RANKS + 2; // 122
pub const DL3_POOL_DIM: usize = 2 * DL3_MAT_DIM + 3; // 123
pub const DL3_PUB_DIM: usize = 3 * DL3_MAT_DIM; // 180

// Exact layout of meta:
//   0..20  : nxt_left one-hot (1..20)
//   20..40 : prev_left one-hot (1..20)
//   40..44 : nxt==1, nxt==2, prev==1, prev==2
//   44..47 : last_player relative [self, next, prev]
//   47..50 : role one-hot [L, down, up] (also fed to AdaLN-Zero!)
//   50     : bomb_count / 6.0
//   51     : open_mask[next]
//   52     : open_mask[prev]
//   53     : own_total / 20.0
pub const DL3_META_EXACT_DIM: usize = 54;
pub const DL3_STATIC_DIM: usize = DL3_OWN_DIM + DL3_POOL_DIM + DL3_PUB_DIM + DL3_META_EXACT_DIM; // 479
pub const DL3_ACT_DIM: usize = DL3_MAT_DIM + 20; // 80
pub const DL3_OPEN_DELTA_DIM: usize = 2 * DL3_MAT_DIM; // 120
pub const DL3_BELIEF_FULL_DIM: usize = 2 * RANKS; // 30 (raw counts 0..4 for next & prev)
pub const DL3_BELIEF_BASIC_DIM: usize = 6;

pub const DL3_OFF_OWN: usize = 0;
pub const DL3_OFF_POOL: usize = DL3_OWN_DIM; // 122
pub const DL3_OFF_PUB: usize = DL3_OFF_POOL + DL3_POOL_DIM; // 245
pub const DL3_OFF_META: usize = DL3_OFF_PUB + DL3_PUB_DIM; // 425
pub const DL3_OFF_OPEN_NEXT: usize = DL3_OFF_PUB + DL3_MAT_DIM; // 305
pub const DL3_OFF_OPEN_PREV: usize = DL3_OFF_PUB + 2 * DL3_MAT_DIM; // 365

#[inline]
fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

#[inline]
fn write_therm_4x15(dst: &mut [f32], cs: &CardSet) {
    for r in 0..RANKS {
        let c = cs.c[r] as usize;
        dst[r] = if c >= 1 { 1.0 } else { 0.0 };
        dst[RANKS + r] = if c >= 2 { 1.0 } else { 0.0 };
        dst[2 * RANKS + r] = if c >= 3 { 1.0 } else { 0.0 };
        dst[3 * RANKS + r] = if c >= 4 { 1.0 } else { 0.0 };
    }
}

#[inline]
fn in_chain(cnt: &[u8; RANKS], r: usize, min_len: usize, need: u8) -> bool {
    let mut lo = r;
    let mut hi = r;
    while lo > 0 && cnt[lo - 1] >= need && crate::cards::rank_value(lo) - crate::cards::rank_value(lo - 1) == 1 {
        lo -= 1;
    }
    while hi + 1 < NORMAL_RANKS && cnt[hi + 1] >= need && crate::cards::rank_value(hi + 1) - crate::cards::rank_value(hi) == 1 {
        hi += 1;
    }
    hi - lo + 1 >= min_len
}

#[inline]
fn is_largest(a: &MoveInfo) -> bool {
    match a.kind {
        MoveType::Rocket => true,
        MoveType::Single => a.rank == 14,
        MoveType::Bomb
        | MoveType::Pair
        | MoveType::Triple
        | MoveType::TripleOne
        | MoveType::TripleTwo
        | MoveType::FourTwo
        | MoveType::FourTwoPair => a.rank == 12,
        MoveType::Straight
        | MoveType::PairStraight
        | MoveType::Plane
        | MoveType::PlaneSolo
        | MoveType::PlanePair => a.rank + (a.len as i32) - 1 == 11,
        _ => false,
    }
}

/// Strictly zero-cheating check using ONLY public `others` pool and public `max_opp_cards`:
/// returns true if no opponent could possibly beat `info` with a higher same-type move OR bomb/rocket.
#[inline]
fn is_unbeatable_now(info: &MoveInfo, mv_size: usize, others: &CardSet, max_opp_cards: usize) -> bool {
    if info.kind == MoveType::Pass {
        return false;
    }
    if info.kind == MoveType::Rocket {
        return true;
    }
    let others_has_rocket = max_opp_cards >= 2 && others.c[13] > 0 && others.c[14] > 0;
    if others_has_rocket {
        return false;
    }
    let mut others_max_bomb: i32 = -1;
    if max_opp_cards >= 4 {
        for r in 0..NORMAL_RANKS {
            if others.c[r] >= 4 {
                others_max_bomb = r as i32;
            }
        }
    }
    if info.kind == MoveType::Bomb {
        return others_max_bomb <= info.rank;
    }
    // Any non-bomb move is beaten by any possible 4-of-a-kind held by a single opponent.
    if others_max_bomb >= 0 {
        return false;
    }
    if max_opp_cards < mv_size {
        return true;
    }
    let rk = info.rank.max(0) as usize;
    match info.kind {
        MoveType::Single => {
            for r in (rk + 1)..RANKS {
                if others.c[r] >= 1 {
                    return false;
                }
            }
            true
        }
        MoveType::Pair => {
            for r in (rk + 1)..NORMAL_RANKS {
                if others.c[r] >= 2 {
                    return false;
                }
            }
            true
        }
        MoveType::Triple => {
            for r in (rk + 1)..NORMAL_RANKS {
                if others.c[r] >= 3 {
                    return false;
                }
            }
            true
        }
        MoveType::TripleOne => {
            if others.total() < 4 {
                return true;
            }
            for r in (rk + 1)..NORMAL_RANKS {
                if others.c[r] >= 3 {
                    return false;
                }
            }
            true
        }
        MoveType::TripleTwo => {
            if others.total() < 5 {
                return true;
            }
            for r in (rk + 1)..NORMAL_RANKS {
                if others.c[r] >= 3 {
                    // Require at least one other rank with >= 2 cards to form a valid pair kicker.
                    if (0..NORMAL_RANKS).any(|q| q != r && others.c[q] >= 2) {
                        return false;
                    }
                }
            }
            true
        }
        MoveType::Straight => {
            let l = info.len;
            for st in (rk + 1)..NORMAL_RANKS {
                if st + l > 12 {
                    break;
                }
                if (st..st + l).all(|r| others.c[r] >= 1) {
                    return false;
                }
            }
            true
        }
        MoveType::PairStraight => {
            let l = info.len;
            for st in (rk + 1)..NORMAL_RANKS {
                if st + l > 12 {
                    break;
                }
                if (st..st + l).all(|r| others.c[r] >= 2) {
                    return false;
                }
            }
            true
        }
        MoveType::Plane | MoveType::PlaneSolo | MoveType::PlanePair => {
            let l = info.len;
            for st in (rk + 1)..NORMAL_RANKS {
                if st + l > 12 {
                    break;
                }
                if (st..st + l).all(|r| others.c[r] >= 3) {
                    return false;
                }
            }
            true
        }
        MoveType::FourTwo | MoveType::FourTwoPair => true, // no rocket & no bomb in `others`
        _ => is_largest(info),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_douloop_v3_into(
    g: &Game,
    legal: &[CardSet],
    cand_ids: &[usize],
    h_cap: usize,
    m_cap: usize,
    s_out: &mut [f32],
    h_out: &mut [f32],
    hv_out: &mut [u8],
    a_out: &mut [f32],
    av_out: &mut [u8],
    r_out: &mut [f32],
) -> (usize, usize) {
    let seat = g.turn;
    let nxt = g.next_seat();
    let prev = g.prev_seat();
    let own = &g.hand[seat];
    let others = g.hand[prev].add_set(&g.hand[nxt]);
    let played_all = g.played[0].add_set(&g.played[1]).add_set(&g.played[2]);
    let own_min_steps = min_steps(own);
    let own_total_u = own.total();
    let nxt_n = g.hand[nxt].total();
    let prev_n = g.hand[prev].total();

    s_out[..DL3_STATIC_DIM].fill(0.0);

    // 1. tok_own (0..122)
    write_therm_4x15(&mut s_out[DL3_OFF_OWN..DL3_OFF_OWN + DL3_MAT_DIM], own);
    for r in 0..NORMAL_RANKS {
        if in_chain(&own.c, r, MIN_STRAIGHT, 1) {
            s_out[DL3_OFF_OWN + 60 + r] = 1.0;
        }
        if in_chain(&own.c, r, MIN_PAIR_CHAIN, 2) {
            s_out[DL3_OFF_OWN + 75 + r] = 1.0;
        }
        if in_chain(&own.c, r, MIN_PLANE, 3) {
            s_out[DL3_OFF_OWN + 90 + r] = 1.0;
        }
        if own.c[r] >= 4 {
            s_out[DL3_OFF_OWN + 105 + r] = 1.0;
        }
    }
    s_out[DL3_OFF_OWN + 120] = if own.c[13] > 0 && own.c[14] > 0 { 1.0 } else { 0.0 };
    s_out[DL3_OFF_OWN + 121] = (own_min_steps as f32) / 20.0;

    // 2. tok_pool (122..245)
    write_therm_4x15(&mut s_out[DL3_OFF_POOL..DL3_OFF_POOL + DL3_MAT_DIM], &others);
    write_therm_4x15(&mut s_out[DL3_OFF_POOL + DL3_MAT_DIM..DL3_OFF_POOL + 2 * DL3_MAT_DIM], &played_all);
    let mut others_bombs = 0.0f32;
    let mut others_max_single = 0.0f32;
    for r in 0..RANKS {
        if others.c[r] > 0 {
            others_max_single = (r as f32 + 1.0) / (RANKS as f32);
        }
        if r < NORMAL_RANKS && others.c[r] >= 4 {
            others_bombs += 1.0;
        }
    }
    s_out[DL3_OFF_POOL + 120] = if others.c[13] > 0 && others.c[14] > 0 { 1.0 } else { 0.0 };
    s_out[DL3_OFF_POOL + 121] = others_bombs / 4.0;
    s_out[DL3_OFF_POOL + 122] = others_max_single;

    // 3. tok_pub (245..425) - open slots strictly zero unless revealed!
    write_therm_4x15(&mut s_out[DL3_OFF_PUB..DL3_OFF_PUB + DL3_MAT_DIM], &g.bottom);
    if g.open_mask[nxt] {
        write_therm_4x15(&mut s_out[DL3_OFF_OPEN_NEXT..DL3_OFF_OPEN_NEXT + DL3_MAT_DIM], &g.hand[nxt]);
    }
    if g.open_mask[prev] {
        write_therm_4x15(&mut s_out[DL3_OFF_OPEN_PREV..DL3_OFF_OPEN_PREV + DL3_MAT_DIM], &g.hand[prev]);
    }

    // 4. tok_meta (425..479)
    {
        let mt = &mut s_out[DL3_OFF_META..DL3_STATIC_DIM];
        if nxt_n >= 1 && nxt_n <= 20 {
            mt[nxt_n - 1] = 1.0;
        }
        if prev_n >= 1 && prev_n <= 20 {
            mt[20 + prev_n - 1] = 1.0;
        }
        mt[40] = if nxt_n == 1 { 1.0 } else { 0.0 };
        mt[41] = if nxt_n == 2 { 1.0 } else { 0.0 };
        mt[42] = if prev_n == 1 { 1.0 } else { 0.0 };
        mt[43] = if prev_n == 2 { 1.0 } else { 0.0 };
        let last_rel = if g.last_player == seat {
            0
        } else if g.last_player == nxt {
            1
        } else {
            2
        };
        mt[44 + last_rel] = 1.0;
        mt[47 + seat] = 1.0;
        mt[50] = (g.bomb_count as f32) / 6.0;
        mt[51] = if g.open_mask[nxt] { 1.0 } else { 0.0 };
        mt[52] = if g.open_mask[prev] { 1.0 } else { 0.0 };
        mt[53] = (own_total_u as f32) / 20.0;
    }

    // History stream (same compact 24-dim event format, newest-right padded)
    let h_used = h_cap.min(DL_MAX_HIST);
    let hlen = g.seq.len().min(h_used);
    h_out[..h_cap * DL_HIST_DIM].fill(0.0);
    hv_out[..h_cap].fill(0);
    for i in 0..hlen {
        let idx = g.seq.len() - hlen + i;
        let mv = &g.seq[idx];
        let act_seat = g.seq_seat[idx] as usize;
        let rel = if act_seat == seat {
            0
        } else if act_seat == nxt {
            1
        } else {
            2
        };
        let slot = h_cap - hlen + i;
        hv_out[slot] = 1;
        let row = &mut h_out[slot * DL_HIST_DIM..(slot + 1) * DL_HIST_DIM];
        row[rel] = 1.0;
        row[4] = 1.0;
        for r in 0..RANKS {
            row[5 + r] = (mv.c[r] as f32) / 8.0;
        }
        let info = detect_move(mv);
        row[20] = (info.kind as u8 as f32) / 15.0;
        row[21] = if info.rank >= 0 { (info.rank as f32) / 14.0 } else { 0.0 };
        row[22] = (info.len as f32) / 12.0;
        row[23] = 1.0;
    }

    // Candidate actions (80 dims: 4x15 thermometer + 20 descriptors)
    let own_total_f = (own_total_u.max(1)) as f32;
    let is_peasant = seat != SEAT_LANDLORD;
    let teammate = if seat == 2 { 1 } else { 2 };
    let overtaking_teammate = is_peasant && g.last_player == teammate;
    let max_opp_cards = nxt_n.max(prev_n);
    let m = cand_ids.len().min(m_cap);
    a_out[..m_cap * DL3_ACT_DIM].fill(0.0);
    av_out[..m_cap].fill(0);
    for (j, &li) in cand_ids[..m].iter().enumerate() {
        let mv = &legal[li];
        let info = detect_move(mv);
        let sz = mv.total();
        av_out[j] = 1;
        let row = &mut a_out[j * DL3_ACT_DIM..(j + 1) * DL3_ACT_DIM];
        write_therm_4x15(&mut row[..DL3_MAT_DIM], mv);
        let is_bomb = info.kind == MoveType::Bomb || info.kind == MoveType::Rocket;
        row[60] = (info.kind as u8 as f32) / 15.0;
        row[61] = if info.rank >= 0 { (info.rank as f32) / 14.0 } else { 0.0 };
        row[62] = (info.len as f32) / 12.0;
        row[63] = (sz as f32) / 20.0;
        row[64] = if info.kind == MoveType::Pass { 1.0 } else { 0.0 };
        row[65] = if is_bomb { 1.0 } else { 0.0 };
        row[66] = if is_largest(&info) { 1.0 } else { 0.0 };
        let mut after = *own;
        after.sub(mv);
        row[67] = (after.total() as f32) / 20.0;
        row[68] = if after.is_empty() { 1.0 } else { 0.0 };
        row[69] = if sz > 0 && sz == nxt_n { 1.0 } else { 0.0 };
        row[70] = if sz > 0 && sz == prev_n { 1.0 } else { 0.0 };
        let after_steps = min_steps(&after);
        row[71] = (after_steps as f32) / 20.0;
        row[72] = ((own_min_steps - after_steps) as f32) / 5.0;
        let mut breaks_bomb = false;
        let mut breaks_trio = false;
        let mut breaks_pair = false;
        if info.kind != MoveType::Pass && !is_bomb {
            for r in 0..RANKS {
                if mv.c[r] == 0 {
                    continue;
                }
                if (r < NORMAL_RANKS && own.c[r] >= 4)
                    || (r >= 13 && own.c[13] > 0 && own.c[14] > 0)
                {
                    breaks_bomb = true;
                }
                if own.c[r] == 3 && mv.c[r] < 3 {
                    breaks_trio = true;
                }
                if own.c[r] == 2 && mv.c[r] == 1 {
                    breaks_pair = true;
                }
            }
        }
        row[73] = if breaks_bomb { 1.0 } else { 0.0 };
        row[74] = if breaks_trio { 1.0 } else { 0.0 };
        row[75] = if breaks_pair { 1.0 } else { 0.0 };
        row[76] = if after_steps <= 1 && !after.is_empty() { 1.0 } else { 0.0 };
        row[77] = (sz as f32) / own_total_f;
        row[78] = if overtaking_teammate && info.kind != MoveType::Pass { 1.0 } else { 0.0 };
        row[79] = if is_unbeatable_now(&info, sz, &others, max_opp_cards) { 1.0 } else { 0.0 };
    }

    r_out[..DL_RULE_DIM].copy_from_slice(&g.rules.to_vec());
    (hlen, m)
}

#[inline]
fn encode_belief_full_into(g: &Game, out: &mut [u8]) {
    let nxt = g.next_seat();
    let prev = g.prev_seat();
    for r in 0..RANKS {
        out[r] = g.hand[nxt].c[r].min(4);
        out[RANKS + r] = g.hand[prev].c[r].min(4);
    }
}

#[inline]
fn encode_open_delta_v3_into(g: &Game, out: &mut [f32]) {
    let nxt = g.next_seat();
    let prev = g.prev_seat();
    write_therm_4x15(&mut out[0..DL3_MAT_DIM], &g.hand[nxt]);
    write_therm_4x15(&mut out[DL3_MAT_DIM..2 * DL3_MAT_DIM], &g.hand[prev]);
}

fn sample_open_mask(rng: &mut Rng, open_prob: f32) -> [bool; 3] {
    if open_prob <= 0.0 || (rng.below(10_000) as f32 / 10_000.0) >= open_prob {
        return [false, false, false];
    }
    match rng.below(4) {
        0 | 1 => [true, true, true],
        2 => [true, false, false],
        _ => {
            if rng.below(2) == 0 {
                [false, true, false]
            } else {
                [false, false, true]
            }
        }
    }
}

struct V3Slot {
    game: Game,
    legal: Vec<CardSet>,
    cand_ids: Vec<usize>,
    ep_steps: u32,
}

impl V3Slot {
    fn new(rules: RulesConfig, seed: u64, seat_rot: usize, m_cap: usize, om: [bool; 3]) -> Self {
        let mut r = rules;
        r.allow_open_cards = om[0] || om[1] || om[2];
        let mut game = Game::new(r);
        game.deal_with_seed(seed, seat_rot);
        game.open_mask = om;
        let legal = game.legal();
        let mut s = Self {
            game,
            legal,
            cand_ids: Vec::with_capacity(m_cap),
            ep_steps: 0,
        };
        s.skip_forced();
        select_candidates_pub(&s.legal, &s.game.hand[s.game.turn], m_cap, &mut s.cand_ids);
        s
    }

    fn reset(&mut self, seed: u64, seat_rot: usize, m_cap: usize, om: [bool; 3]) {
        self.game.rules.allow_open_cards = om[0] || om[1] || om[2];
        self.game.deal_with_seed(seed, seat_rot);
        self.game.open_mask = om;
        self.legal = self.game.legal();
        self.ep_steps = 0;
        self.skip_forced();
        select_candidates_pub(&self.legal, &self.game.hand[self.game.turn], m_cap, &mut self.cand_ids);
    }

    #[inline]
    fn skip_forced(&mut self) {
        while !self.game.over && self.legal.len() == 1 {
            let mv = self.legal[0];
            self.game.step(&mv);
            if !self.game.over {
                self.legal = self.game.legal();
            }
        }
    }
}

#[pyclass(name = "DouLoopV3EnvBatch")]
pub struct PyDouLoopV3EnvBatch {
    slots: Vec<V3Slot>,
    batch_size: usize,
    max_hist: usize,
    max_actions: usize,
    num_threads: usize,
    open_cards_prob: f32,
    rng: Rng,
    next_seed: u64,
    games_started: u64,
    s_buf: Vec<f32>,
    h_buf: Vec<f32>,
    hv_buf: Vec<u8>,
    a_buf: Vec<f32>,
    av_buf: Vec<u8>,
    r_buf: Vec<f32>,
    seat_buf: Vec<u8>,
    belief_full_buf: Vec<u8>,
    belief_basic_buf: Vec<f32>,
    open_delta_buf: Vec<f32>,
    done_buf: Vec<u8>,
    winner_buf: Vec<i8>,
    payoff_l_buf: Vec<f32>,
    payoff_p_buf: Vec<f32>,
    spring_buf: Vec<u8>,
    bombs_buf: Vec<u8>,
    ep_steps_buf: Vec<u16>,
    hlen_buf: Vec<u16>,
    mlen_buf: Vec<u16>,
}

impl PyDouLoopV3EnvBatch {
    fn encode_all(&mut self) -> (usize, usize) {
        let b = self.batch_size;
        let hc = self.max_hist;
        let mc = self.max_actions;
        let n_thr = self.num_threads.min(b).max(1);
        let chunk = (b + n_thr - 1) / n_thr;
        let mut max_h = 1usize;
        let mut max_m = 1usize;
        let slots = &self.slots;

        let mut s_chunks: Vec<&mut [f32]> = self.s_buf.chunks_mut(chunk * DL3_STATIC_DIM).collect();
        let mut h_chunks: Vec<&mut [f32]> = self.h_buf.chunks_mut(chunk * hc * DL_HIST_DIM).collect();
        let mut hv_chunks: Vec<&mut [u8]> = self.hv_buf.chunks_mut(chunk * hc).collect();
        let mut a_chunks: Vec<&mut [f32]> = self.a_buf.chunks_mut(chunk * mc * DL3_ACT_DIM).collect();
        let mut av_chunks: Vec<&mut [u8]> = self.av_buf.chunks_mut(chunk * mc).collect();
        let mut r_chunks: Vec<&mut [f32]> = self.r_buf.chunks_mut(chunk * DL_RULE_DIM).collect();
        let mut st_chunks: Vec<&mut [u8]> = self.seat_buf.chunks_mut(chunk).collect();
        let mut bf_chunks: Vec<&mut [u8]> = self.belief_full_buf.chunks_mut(chunk * DL3_BELIEF_FULL_DIM).collect();
        let mut bb_chunks: Vec<&mut [f32]> = self.belief_basic_buf.chunks_mut(chunk * DL3_BELIEF_BASIC_DIM).collect();
        let mut od_chunks: Vec<&mut [f32]> = self.open_delta_buf.chunks_mut(chunk * DL3_OPEN_DELTA_DIM).collect();
        let mut hl_chunks: Vec<&mut [u16]> = self.hlen_buf.chunks_mut(chunk).collect();
        let mut ml_chunks: Vec<&mut [u16]> = self.mlen_buf.chunks_mut(chunk).collect();

        let locals: Vec<(usize, usize)> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(s_chunks.len());
            for (ci, (((((((((((sc, hc_b), hvc), ac), avc), rc), stc), bfc), bbc), odc), hlc), mlc)) in s_chunks
                .drain(..)
                .zip(h_chunks.drain(..))
                .zip(hv_chunks.drain(..))
                .zip(a_chunks.drain(..))
                .zip(av_chunks.drain(..))
                .zip(r_chunks.drain(..))
                .zip(st_chunks.drain(..))
                .zip(bf_chunks.drain(..))
                .zip(bb_chunks.drain(..))
                .zip(od_chunks.drain(..))
                .zip(hl_chunks.drain(..))
                .zip(ml_chunks.drain(..))
                .enumerate()
            {
                let start = ci * chunk;
                let end = (start + chunk).min(b);
                let sl = &slots[start..end];
                handles.push(scope.spawn(move || {
                    let mut lh = 1usize;
                    let mut lm = 1usize;
                    for (k, s) in sl.iter().enumerate() {
                        let (hl, ml) = encode_douloop_v3_into(
                            &s.game,
                            &s.legal,
                            &s.cand_ids,
                            hc,
                            mc,
                            &mut sc[k * DL3_STATIC_DIM..(k + 1) * DL3_STATIC_DIM],
                            &mut hc_b[k * hc * DL_HIST_DIM..(k + 1) * hc * DL_HIST_DIM],
                            &mut hvc[k * hc..(k + 1) * hc],
                            &mut ac[k * mc * DL3_ACT_DIM..(k + 1) * mc * DL3_ACT_DIM],
                            &mut avc[k * mc..(k + 1) * mc],
                            &mut rc[k * DL_RULE_DIM..(k + 1) * DL_RULE_DIM],
                        );
                        encode_belief_full_into(
                            &s.game,
                            &mut bfc[k * DL3_BELIEF_FULL_DIM..(k + 1) * DL3_BELIEF_FULL_DIM],
                        );
                        crate::game::encode_belief_targets_into(
                            &s.game,
                            &mut bbc[k * DL3_BELIEF_BASIC_DIM..(k + 1) * DL3_BELIEF_BASIC_DIM],
                        );
                        encode_open_delta_v3_into(
                            &s.game,
                            &mut odc[k * DL3_OPEN_DELTA_DIM..(k + 1) * DL3_OPEN_DELTA_DIM],
                        );
                        stc[k] = s.game.turn as u8;
                        hlc[k] = hl as u16;
                        mlc[k] = ml as u16;
                        if hl > lh {
                            lh = hl;
                        }
                        if ml > lm {
                            lm = ml;
                        }
                    }
                    (lh, lm)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for (lh, lm) in locals {
            if lh > max_h {
                max_h = lh;
            }
            if lm > max_m {
                max_m = lm;
            }
        }
        (max_h, max_m)
    }
}

#[pymethods]
impl PyDouLoopV3EnvBatch {
    #[new]
    #[pyo3(signature = (
        batch_size = 1024,
        max_hist = 64,
        max_actions = 128,
        allow_spring_double = false,
        open_cards_prob = 0.0,
        seed = 202601,
        num_threads = 10,
    ))]
    fn new(
        batch_size: usize,
        max_hist: usize,
        max_actions: usize,
        allow_spring_double: bool,
        open_cards_prob: f32,
        seed: u64,
        num_threads: usize,
    ) -> Self {
        let mut base_rules = RulesConfig::default();
        base_rules.allow_spring_double = allow_spring_double;
        let mut rng = Rng::new(seed ^ 0xD001_0003_C0DE_2026);
        let mut slots = Vec::with_capacity(batch_size);
        let mut next_seed = seed;
        for i in 0..batch_size {
            let om = sample_open_mask(&mut rng, open_cards_prob);
            slots.push(V3Slot::new(base_rules.clone(), next_seed, i % 3, max_actions, om));
            next_seed = next_seed.wrapping_add(1);
        }
        Self {
            slots,
            batch_size,
            max_hist,
            max_actions,
            num_threads: num_threads.max(1),
            open_cards_prob: open_cards_prob.clamp(0.0, 1.0),
            rng,
            next_seed,
            games_started: batch_size as u64,
            s_buf: vec![0.0; batch_size * DL3_STATIC_DIM],
            h_buf: vec![0.0; batch_size * max_hist * DL_HIST_DIM],
            hv_buf: vec![0; batch_size * max_hist],
            a_buf: vec![0.0; batch_size * max_actions * DL3_ACT_DIM],
            av_buf: vec![0; batch_size * max_actions],
            r_buf: vec![0.0; batch_size * DL_RULE_DIM],
            seat_buf: vec![0; batch_size],
            belief_full_buf: vec![0; batch_size * DL3_BELIEF_FULL_DIM],
            belief_basic_buf: vec![0.0; batch_size * DL3_BELIEF_BASIC_DIM],
            open_delta_buf: vec![0.0; batch_size * DL3_OPEN_DELTA_DIM],
            done_buf: vec![0; batch_size],
            winner_buf: vec![-1; batch_size],
            payoff_l_buf: vec![0.0; batch_size],
            payoff_p_buf: vec![0.0; batch_size],
            spring_buf: vec![0; batch_size],
            bombs_buf: vec![0; batch_size],
            ep_steps_buf: vec![0; batch_size],
            hlen_buf: vec![0; batch_size],
            mlen_buf: vec![0; batch_size],
        }
    }

    /// Returns `(s[479], h[H,24], hv[H], a[M,80], av[M], r[12], seat, belief_full_u8[30], max_h, max_m)`.
    fn encode_batch<'py>(
        &mut self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        usize,
        usize,
    ) {
        let (max_h, max_m) = py.allow_threads(|| self.encode_all());
        (
            PyBytes::new(py, f32_as_bytes(&self.s_buf)),
            PyBytes::new(py, f32_as_bytes(&self.h_buf)),
            PyBytes::new(py, &self.hv_buf),
            PyBytes::new(py, f32_as_bytes(&self.a_buf)),
            PyBytes::new(py, &self.av_buf),
            PyBytes::new(py, f32_as_bytes(&self.r_buf)),
            PyBytes::new(py, &self.seat_buf),
            PyBytes::new(py, &self.belief_full_buf),
            max_h,
            max_m,
        )
    }

    fn last_belief_basic<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, f32_as_bytes(&self.belief_basic_buf))
    }

    /// Training-only open-hand `4x15` delta `[B, 120]` (`next[60], prev[60]`). NEVER passed to blind Actor!
    fn last_open_delta<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, f32_as_bytes(&self.open_delta_buf))
    }

    fn step_batch<'py>(
        &mut self,
        py: Python<'py>,
        actions: Vec<usize>,
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    )> {
        if actions.len() != self.batch_size {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "actions len {} != batch_size {}",
                actions.len(),
                self.batch_size
            )));
        }
        let mc = self.max_actions;
        for i in 0..self.batch_size {
            let s = &mut self.slots[i];
            let ci = actions[i].min(s.cand_ids.len().saturating_sub(1));
            let li = s.cand_ids[ci];
            let mv = s.legal[li];
            s.game.step(&mv);
            s.ep_steps = s.ep_steps.saturating_add(1);
            if !s.game.over {
                s.legal = s.game.legal();
                s.skip_forced();
            }
            if s.game.over {
                self.done_buf[i] = 1;
                self.winner_buf[i] = s.game.winner as i8;
                self.payoff_l_buf[i] = s.game.payoff(0);
                self.payoff_p_buf[i] = s.game.payoff(1);
                self.spring_buf[i] = if s.game.is_spring() { 1 } else { 0 };
                self.bombs_buf[i] = s.game.bomb_count.min(255) as u8;
                self.ep_steps_buf[i] = s.ep_steps.min(u16::MAX as u32) as u16;
                let sd = self.next_seed;
                self.next_seed = self.next_seed.wrapping_add(1);
                let rot = (self.games_started % 3) as usize;
                self.games_started += 1;
                let om = sample_open_mask(&mut self.rng, self.open_cards_prob);
                s.reset(sd, rot, mc, om);
            } else {
                self.done_buf[i] = 0;
                self.winner_buf[i] = -1;
                self.payoff_l_buf[i] = 0.0;
                self.payoff_p_buf[i] = 0.0;
                self.spring_buf[i] = 0;
                self.bombs_buf[i] = 0;
                self.ep_steps_buf[i] = 0;
                select_candidates_pub(&s.legal, &s.game.hand[s.game.turn], mc, &mut s.cand_ids);
            }
        }
        let ep_bytes = unsafe {
            std::slice::from_raw_parts(self.ep_steps_buf.as_ptr() as *const u8, self.ep_steps_buf.len() * 2)
        };
        let win_bytes = unsafe {
            std::slice::from_raw_parts(self.winner_buf.as_ptr() as *const u8, self.winner_buf.len())
        };
        Ok((
            PyBytes::new(py, &self.done_buf),
            PyBytes::new(py, win_bytes),
            PyBytes::new(py, f32_as_bytes(&self.payoff_l_buf)),
            PyBytes::new(py, f32_as_bytes(&self.payoff_p_buf)),
            PyBytes::new(py, &self.spring_buf),
            PyBytes::new(py, &self.bombs_buf),
            PyBytes::new(py, ep_bytes),
        ))
    }

    /// Public-only test/debug check verifying `encode_douloop_v3` matches `open_mask` & swaps.
    fn last_open_flags(&self) -> Vec<u8> {
        self.slots
            .iter()
            .map(|s| {
                let g = &s.game;
                let mut f = 0u8;
                if g.open_mask[g.next_seat()] {
                    f |= 1;
                }
                if g.open_mask[g.prev_seat()] {
                    f |= 2;
                }
                f
            })
            .collect()
    }

    /// Testing helper: clone current state hands into a swapped-hidden-hands check.
    fn debug_swap_hidden_test(&self, idx: usize) -> bool {
        let s = &self.slots[idx];
        let g1 = &s.game;
        if g1.open_mask[g1.next_seat()] || g1.open_mask[g1.prev_seat()] || g1.over {
            return true;
        }
        let mut g2 = g1.clone();
        let o1 = g2.next_seat();
        let o2 = g2.prev_seat();
        let (mut a, mut b) = (-1isize, -1isize);
        for r in 0..RANKS {
            if a < 0 && g2.hand[o1].c[r] > 0 && g2.hand[o2].c[r] == 0 {
                a = r as isize;
            } else if b < 0 && g2.hand[o2].c[r] > 0 && g2.hand[o1].c[r] == 0 {
                b = r as isize;
            }
        }
        if a < 0 || b < 0 {
            return true;
        }
        g2.hand[o1].c[a as usize] -= 1;
        g2.hand[o1].c[b as usize] += 1;
        g2.hand[o2].c[b as usize] -= 1;
        g2.hand[o2].c[a as usize] += 1;
        let l1 = g1.legal();
        let l2 = g2.legal();
        let mut c1 = Vec::new();
        let mut c2 = Vec::new();
        select_candidates_pub(&l1, &g1.hand[g1.turn], self.max_actions, &mut c1);
        select_candidates_pub(&l2, &g2.hand[g2.turn], self.max_actions, &mut c2);
        let (mut s1, mut h1, mut hv1, mut a1, mut av1, mut r1) = (
            vec![0.0; DL3_STATIC_DIM],
            vec![0.0; self.max_hist * DL_HIST_DIM],
            vec![0u8; self.max_hist],
            vec![0.0; self.max_actions * DL3_ACT_DIM],
            vec![0u8; self.max_actions],
            vec![0.0; DL_RULE_DIM],
        );
        let (mut s2, mut h2, mut hv2, mut a2, mut av2, mut r2) = (
            vec![0.0; DL3_STATIC_DIM],
            vec![0.0; self.max_hist * DL_HIST_DIM],
            vec![0u8; self.max_hist],
            vec![0.0; self.max_actions * DL3_ACT_DIM],
            vec![0u8; self.max_actions],
            vec![0.0; DL_RULE_DIM],
        );
        encode_douloop_v3_into(g1, &l1, &c1, self.max_hist, self.max_actions, &mut s1, &mut h1, &mut hv1, &mut a1, &mut av1, &mut r1);
        encode_douloop_v3_into(&g2, &l2, &c2, self.max_hist, self.max_actions, &mut s2, &mut h2, &mut hv2, &mut a2, &mut av2, &mut r2);
        s1 == s2 && h1 == h2 && hv1 == hv2 && a1 == a2 && av1 == av2 && r1 == r2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_unbeatable_now_public_bounds() {
        let bomb3 = CardSet::from_str_cards("3333");
        let single_a = detect_move(&CardSet::from_str_cards("A"));
        assert!(!is_unbeatable_now(&single_a, 1, &bomb3, 4)); // 1 opp could hold 3333
        assert!(is_unbeatable_now(&single_a, 1, &bomb3, 3)); // neither opp has >= 4 cards

        let single_r = detect_move(&CardSet::from_str_cards("R"));
        let rocket_pool = CardSet::from_str_cards("BR");
        assert!(!is_unbeatable_now(&single_a, 1, &rocket_pool, 2));
        assert!(is_unbeatable_now(&single_r, 1, &rocket_pool, 1));
        let pair_a = detect_move(&CardSet::from_str_cards("AA"));
        assert!(!is_unbeatable_now(&pair_a, 2, &rocket_pool, 2));
        assert!(is_unbeatable_now(&pair_a, 2, &rocket_pool, 1));

        // TripleTwo cannot be beaten by KKK + 3 + 4 (no pair kicker available)
        let tri2 = detect_move(&CardSet::from_str_cards("99933"));
        let no_pair = CardSet::from_str_cards("KKK34");
        let with_pair = CardSet::from_str_cards("KKK33");
        assert!(is_unbeatable_now(&tri2, 5, &no_pair, 5));
        assert!(!is_unbeatable_now(&tri2, 5, &with_pair, 5));

        // Straight impossible when max_opp_cards < len
        let str5 = detect_move(&CardSet::from_str_cards("34567"));
        let higher = CardSet::from_str_cards("45678");
        assert!(!is_unbeatable_now(&str5, 5, &higher, 5));
        assert!(is_unbeatable_now(&str5, 5, &higher, 4));
    }
}
