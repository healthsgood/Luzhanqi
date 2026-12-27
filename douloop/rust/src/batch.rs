//! High-throughput multi-threaded batched 3P DouDizhu environment for M3 Max RL-Zero.
//!
//! Design goals:
//!   - Zero per-step Python game loop (all B games live in contiguous Rust Vecs).
//!   - Zero per-step heap allocation during encode (reusable flat buffers).
//!   - Zero-overhead PyBytes transfer -> `np.frombuffer` in Python (<0.2ms for B=1024).
//!   - Automatic forced-move (`num_legal == 1`) skip (cuts GPU forward passes ~15-20%).
//!   - Automatic instant game reset inside `step_batch` with exact zero-sum payoffs.
//!   - Optional training-only belief targets (`[B, 6]`, never fed to Actor).

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::thread;

use crate::cards::CardSet;
use crate::game::{
    encode_belief_targets_into, encode_douloop_obs_into, Game, RulesConfig, DL_ACT_DIM,
    DL_HIST_DIM, DL_RULE_DIM, DL_STATIC_FEATS,
};
use crate::cards::{Rng, RANKS};
use crate::moves::{detect_move, MoveType};

pub const DL_BELIEF_DIM: usize = 6;
/// Compact open-hand delta for unified `open_vgod` baseline:
/// `[next_hand(15), prev_hand(15)]` normalized by 8.0 (patches s[45:60], s[75:90], s[118:120]=1).
pub const DL_OPEN_DELTA_DIM: usize = 2 * RANKS; // 30

#[inline]
fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

struct Slot {
    game: Game,
    legal: Vec<CardSet>,
    cand_ids: Vec<usize>,
    ep_steps: u32,
}

pub fn select_candidates_pub(legal: &[CardSet], hand: &CardSet, m_cap: usize, out: &mut Vec<usize>) {
    select_candidates(legal, hand, m_cap, out);
}

fn select_candidates(legal: &[CardSet], hand: &CardSet, m_cap: usize, out: &mut Vec<usize>) {
    out.clear();
    let m = legal.len();
    if m <= m_cap {
        out.extend(0..m);
        return;
    }
    // Always preserve PASS, instant winning moves, and bombs/rockets first.
    let mut rest: Vec<usize> = Vec::with_capacity(m);
    for (i, mv) in legal.iter().enumerate() {
        let info = detect_move(mv);
        let mut after = *hand;
        after.sub(mv);
        let is_must = info.kind == MoveType::Pass
            || after.is_empty()
            || info.kind == MoveType::Bomb
            || info.kind == MoveType::Rocket;
        if is_must && out.len() < m_cap {
            out.push(i);
        } else {
            rest.push(i);
        }
    }
    let need = m_cap.saturating_sub(out.len());
    if need > 0 && !rest.is_empty() {
        if rest.len() <= need {
            out.extend_from_slice(&rest);
        } else {
            // Deterministic evenly-spaced spread across remaining legal moves.
            for k in 0..need {
                let idx = (k * rest.len()) / need;
                out.push(rest[idx]);
            }
        }
    }
    out.sort_unstable();
}

impl Slot {
    fn new(rules: RulesConfig, seed: u64, seat_rot: usize, m_cap: usize) -> Self {
        let mut game = Game::new(rules);
        game.deal_with_seed(seed, seat_rot);
        let legal = game.legal();
        let mut s = Self {
            game,
            legal,
            cand_ids: Vec::with_capacity(m_cap),
            ep_steps: 0,
        };
        s.skip_forced();
        select_candidates(&s.legal, &s.game.hand[s.game.turn], m_cap, &mut s.cand_ids);
        s
    }

    fn reset(&mut self, seed: u64, seat_rot: usize, m_cap: usize, open_mask: [bool; 3]) {
        self.game.rules.allow_open_cards = open_mask[0] || open_mask[1] || open_mask[2];
        self.game.deal_with_seed(seed, seat_rot);
        self.game.open_mask = open_mask;
        self.legal = self.game.legal();
        self.ep_steps = 0;
        self.skip_forced();
        select_candidates(&self.legal, &self.game.hand[self.game.turn], m_cap, &mut self.cand_ids);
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

fn sample_open_mask(rng: &mut Rng, open_prob: f32) -> [bool; 3] {
    if open_prob <= 0.0 || (rng.below(10_000) as f32 / 10_000.0) >= open_prob {
        return [false, false, false];
    }
    let roll = rng.below(4);
    match roll {
        0 | 1 => [true, true, true],    // 50%: full open (calibrates exact V_open God baseline)
        2 => [true, false, false],      // 25%: Landlord open
        _ => {
            if rng.below(2) == 0 {
                [false, true, false]    // 12.5%: Down Peasant open
            } else {
                [false, false, true]    // 12.5%: Up Peasant open
            }
        }
    }
}

#[inline]
fn encode_open_delta_into(g: &Game, out: &mut [f32]) {
    let nxt = g.next_seat();
    let prev = g.prev_seat();
    for r in 0..RANKS {
        out[r] = (g.hand[nxt].c[r] as f32) / 8.0;
        out[RANKS + r] = (g.hand[prev].c[r] as f32) / 8.0;
    }
}

#[pyclass(name = "DouLoopEnvBatch")]
pub struct PyDouLoopEnvBatch {
    slots: Vec<Slot>,
    batch_size: usize,
    max_hist: usize,
    max_actions: usize,
    num_threads: usize,
    open_cards_prob: f32,
    rng: Rng,
    next_seed: u64,
    games_started: u64,
    // Reusable flat output buffers
    s_buf: Vec<f32>,
    h_buf: Vec<f32>,
    hv_buf: Vec<u8>,
    a_buf: Vec<f32>,
    av_buf: Vec<u8>,
    r_buf: Vec<f32>,
    seat_buf: Vec<u8>,
    belief_buf: Vec<f32>,
    open_delta_buf: Vec<f32>,
    // Reusable step-result buffers
    done_buf: Vec<u8>,
    winner_buf: Vec<i8>,
    payoff_l_buf: Vec<f32>,
    payoff_p_buf: Vec<f32>,
    spring_buf: Vec<u8>,
    bombs_buf: Vec<u8>,
    ep_steps_buf: Vec<u16>,
    // Per-slot actual hlen / mlen
    hlen_buf: Vec<u16>,
    mlen_buf: Vec<u16>,
}

impl PyDouLoopEnvBatch {
    fn encode_all(&mut self) -> (usize, usize) {
        let b = self.batch_size;
        let hc = self.max_hist;
        let mc = self.max_actions;
        let n_thr = self.num_threads.min(b).max(1);
        let chunk = (b + n_thr - 1) / n_thr;

        let mut max_h = 1usize;
        let mut max_m = 1usize;

        if n_thr == 1 {
            for i in 0..b {
                let s = &self.slots[i];
                let (hl, ml) = encode_douloop_obs_into(
                    &s.game,
                    &s.legal,
                    &s.cand_ids,
                    hc,
                    mc,
                    &mut self.s_buf[i * DL_STATIC_FEATS..(i + 1) * DL_STATIC_FEATS],
                    &mut self.h_buf[i * hc * DL_HIST_DIM..(i + 1) * hc * DL_HIST_DIM],
                    &mut self.hv_buf[i * hc..(i + 1) * hc],
                    &mut self.a_buf[i * mc * DL_ACT_DIM..(i + 1) * mc * DL_ACT_DIM],
                    &mut self.av_buf[i * mc..(i + 1) * mc],
                    &mut self.r_buf[i * DL_RULE_DIM..(i + 1) * DL_RULE_DIM],
                );
                encode_belief_targets_into(
                    &s.game,
                    &mut self.belief_buf[i * DL_BELIEF_DIM..(i + 1) * DL_BELIEF_DIM],
                );
                encode_open_delta_into(
                    &s.game,
                    &mut self.open_delta_buf[i * DL_OPEN_DELTA_DIM..(i + 1) * DL_OPEN_DELTA_DIM],
                );
                self.seat_buf[i] = s.game.turn as u8;
                self.hlen_buf[i] = hl as u16;
                self.mlen_buf[i] = ml as u16;
                if hl > max_h {
                    max_h = hl;
                }
                if ml > max_m {
                    max_m = ml;
                }
            }
            return (max_h, max_m);
        }

        let slots = &self.slots;
        let mut s_chunks: Vec<&mut [f32]> = self.s_buf.chunks_mut(chunk * DL_STATIC_FEATS).collect();
        let mut h_chunks: Vec<&mut [f32]> = self.h_buf.chunks_mut(chunk * hc * DL_HIST_DIM).collect();
        let mut hv_chunks: Vec<&mut [u8]> = self.hv_buf.chunks_mut(chunk * hc).collect();
        let mut a_chunks: Vec<&mut [f32]> = self.a_buf.chunks_mut(chunk * mc * DL_ACT_DIM).collect();
        let mut av_chunks: Vec<&mut [u8]> = self.av_buf.chunks_mut(chunk * mc).collect();
        let mut r_chunks: Vec<&mut [f32]> = self.r_buf.chunks_mut(chunk * DL_RULE_DIM).collect();
        let mut st_chunks: Vec<&mut [u8]> = self.seat_buf.chunks_mut(chunk).collect();
        let mut bf_chunks: Vec<&mut [f32]> = self.belief_buf.chunks_mut(chunk * DL_BELIEF_DIM).collect();
        let mut od_chunks: Vec<&mut [f32]> = self.open_delta_buf.chunks_mut(chunk * DL_OPEN_DELTA_DIM).collect();
        let mut hl_chunks: Vec<&mut [u16]> = self.hlen_buf.chunks_mut(chunk).collect();
        let mut ml_chunks: Vec<&mut [u16]> = self.mlen_buf.chunks_mut(chunk).collect();

        let locals: Vec<(usize, usize)> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(s_chunks.len());
            for (ci, ((((((((((sc, hc_b), hvc), ac), avc), rc), stc), bfc), odc), hlc), mlc)) in s_chunks
                .drain(..)
                .zip(h_chunks.drain(..))
                .zip(hv_chunks.drain(..))
                .zip(a_chunks.drain(..))
                .zip(av_chunks.drain(..))
                .zip(r_chunks.drain(..))
                .zip(st_chunks.drain(..))
                .zip(bf_chunks.drain(..))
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
                        let (hl, ml) = encode_douloop_obs_into(
                            &s.game,
                            &s.legal,
                            &s.cand_ids,
                            hc,
                            mc,
                            &mut sc[k * DL_STATIC_FEATS..(k + 1) * DL_STATIC_FEATS],
                            &mut hc_b[k * hc * DL_HIST_DIM..(k + 1) * hc * DL_HIST_DIM],
                            &mut hvc[k * hc..(k + 1) * hc],
                            &mut ac[k * mc * DL_ACT_DIM..(k + 1) * mc * DL_ACT_DIM],
                            &mut avc[k * mc..(k + 1) * mc],
                            &mut rc[k * DL_RULE_DIM..(k + 1) * DL_RULE_DIM],
                        );
                        encode_belief_targets_into(
                            &s.game,
                            &mut bfc[k * DL_BELIEF_DIM..(k + 1) * DL_BELIEF_DIM],
                        );
                        encode_open_delta_into(
                            &s.game,
                            &mut odc[k * DL_OPEN_DELTA_DIM..(k + 1) * DL_OPEN_DELTA_DIM],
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
impl PyDouLoopEnvBatch {
    #[new]
    #[pyo3(signature = (
        batch_size = 512,
        max_hist = 64,
        max_actions = 96,
        allow_spring_double = false,
        open_cards_prob = 0.0,
        seed = 202601,
        num_threads = 8,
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
        let mut rng = Rng::new(seed ^ 0xA5A5_5A5A_1234_5678);
        let mut slots = Vec::with_capacity(batch_size);
        let mut next_seed = seed;
        for i in 0..batch_size {
            let om = sample_open_mask(&mut rng, open_cards_prob);
            let mut r = base_rules.clone();
            r.allow_open_cards = om[0] || om[1] || om[2];
            let mut sl = Slot::new(r, next_seed, i % 3, max_actions);
            sl.game.open_mask = om;
            slots.push(sl);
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
            s_buf: vec![0.0; batch_size * DL_STATIC_FEATS],
            h_buf: vec![0.0; batch_size * max_hist * DL_HIST_DIM],
            hv_buf: vec![0; batch_size * max_hist],
            a_buf: vec![0.0; batch_size * max_actions * DL_ACT_DIM],
            av_buf: vec![0; batch_size * max_actions],
            r_buf: vec![0.0; batch_size * DL_RULE_DIM],
            seat_buf: vec![0; batch_size],
            belief_buf: vec![0.0; batch_size * DL_BELIEF_DIM],
            open_delta_buf: vec![0.0; batch_size * DL_OPEN_DELTA_DIM],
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

    #[getter]
    fn batch_size(&self) -> usize {
        self.batch_size
    }

    #[getter]
    fn max_hist(&self) -> usize {
        self.max_hist
    }

    #[getter]
    fn max_actions(&self) -> usize {
        self.max_actions
    }

    /// Encode all B active environments in parallel and return raw contiguous PyBytes buffers:
    /// `(s, h, hv, a, av, r, seat, belief, max_h, max_m)`.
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
            PyBytes::new(py, f32_as_bytes(&self.belief_buf)),
            max_h,
            max_m,
        )
    }

    /// Returns raw contiguous PyBytes for the training-only open-hand delta `[B, 30]`
    /// (next_hand[15], prev_hand[15] normalized by 8.0) from the last `encode_batch()` call.
    /// NEVER pass into Actor blind forward pass — used ONLY for `open_vgod` stop-gradient baseline!
    fn last_open_delta<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, f32_as_bytes(&self.open_delta_buf))
    }

    /// Step all B slots with candidate indices `actions[i]` (length B, indices in `0..cand_ids.len()`).
    /// Immediately resets finished games and returns raw contiguous PyBytes:
    /// `(done, winner, payoff_l, payoff_p, is_spring, bombs, ep_steps)`.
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
                select_candidates(&s.legal, &s.game.hand[s.game.turn], mc, &mut s.cand_ids);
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

    /// Expose a single slot's exact raw `(s, h, a, r)` via `encode_douloop_obs` (for parity testing).
    fn debug_slot_turn(&self, idx: usize) -> (usize, usize, bool) {
        let s = &self.slots[idx];
        (s.game.turn, s.cand_ids.len(), s.game.over)
    }

    /// Expose a single slot's `encode_douloop` for exact bitwise parity checks against `GameEngine`.
    fn debug_slot_encode(&self, idx: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let s = &self.slots[idx];
        crate::game::encode_douloop_obs(&s.game, &s.legal, self.max_hist)
    }
}
