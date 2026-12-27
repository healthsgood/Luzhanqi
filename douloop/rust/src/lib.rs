mod batch;
mod cards;
mod game;
mod moves;
mod oracle;
mod v3;

use pyo3::prelude::*;

use crate::batch::{PyDouLoopEnvBatch, DL_BELIEF_DIM, DL_OPEN_DELTA_DIM};
use crate::v3::{
    encode_douloop_v3_into, PyDouLoopV3EnvBatch, DL3_ACT_DIM, DL3_BELIEF_BASIC_DIM,
    DL3_BELIEF_FULL_DIM, DL3_OPEN_DELTA_DIM, DL3_STATIC_DIM,
};

use crate::cards::{CardSet, RANKS};
use crate::game::{
    encode_douloop_obs, encode_douzero_obs, encode_god_state, encode_pdc_actions, encode_pdc_state, Game,
    RulesConfig, DL_ACT_DIM, DL_GOD_STATIC_DIM, DL_HIST_DIM, DL_RULE_DIM, DL_STATIC_FEATS, DZ_Z_IN, DZ_Z_STEPS,
    PDC_ACTION_SIZE, PDC_EXTRA_SIZE, PDC_LSTM_IN, PDC_LSTM_STEPS, PDC_NODE_SIZE,
};
use crate::moves::detect_move;
use crate::oracle::min_steps;

pub const ENGINE_VERSION: &str = "douloop-m1-0.1.0";

#[pyclass(name = "RulesConfig")]
#[derive(Clone)]
struct PyRulesConfig {
    inner: RulesConfig,
}

#[pymethods]
impl PyRulesConfig {
    #[new]
    #[pyo3(signature = (
        num_players_4p = false,
        deal_no_shuffle = false,
        allow_open_cards = false,
        mode_bidding = false,
        allow_bomb_double = true,
        allow_spring_double = false,
        allow_redouble = false,
        multiplier_cap = 0,
        scoring_ev_mode = true,
        enable_timing_mode = false,
    ))]
    fn new(
        num_players_4p: bool,
        deal_no_shuffle: bool,
        allow_open_cards: bool,
        mode_bidding: bool,
        allow_bomb_double: bool,
        allow_spring_double: bool,
        allow_redouble: bool,
        multiplier_cap: u32,
        scoring_ev_mode: bool,
        enable_timing_mode: bool,
    ) -> Self {
        Self {
            inner: RulesConfig {
                num_players_4p,
                deal_no_shuffle,
                allow_open_cards,
                mode_bidding,
                allow_bomb_double,
                allow_spring_double,
                allow_redouble,
                multiplier_cap,
                scoring_ev_mode,
                enable_timing_mode,
            },
        }
    }
}

#[pyclass(name = "GameEngine")]
#[derive(Clone)]
struct PyGameEngine {
    inner: Game,
    cached_legal: Vec<CardSet>,
}

impl PyGameEngine {
    fn refresh_legal(&mut self) {
        self.cached_legal = self.inner.legal();
    }
}

#[pymethods]
impl PyGameEngine {
    #[new]
    #[pyo3(signature = (seed = 1, seat_rot = 0, rules = None))]
    fn new(seed: u64, seat_rot: usize, rules: Option<PyRulesConfig>) -> Self {
        let mut g = Game::new(rules.map(|r| r.inner).unwrap_or_default());
        g.deal_with_seed(seed, seat_rot);
        let mut eng = Self {
            inner: g,
            cached_legal: Vec::new(),
        };
        eng.refresh_legal();
        eng
    }

    fn set_open_mask(&mut self, mask: [bool; 3]) {
        self.inner.open_mask = mask;
        self.inner.rules.allow_open_cards = mask[0] || mask[1] || mask[2];
    }

    fn reset(&mut self, seed: u64, seat_rot: usize) {
        self.inner.deal_with_seed(seed, seat_rot);
        self.refresh_legal();
    }

    #[getter]
    fn turn(&self) -> usize {
        self.inner.turn
    }

    #[getter]
    fn over(&self) -> bool {
        self.inner.over
    }

    #[getter]
    fn winner(&self) -> i32 {
        self.inner.winner
    }

    #[getter]
    fn bomb_count(&self) -> usize {
        self.inner.bomb_count
    }

    #[getter]
    fn seq_len(&self) -> usize {
        self.inner.seq.len()
    }

    fn hand_counts(&self, seat: usize) -> Vec<u8> {
        self.inner.hand[seat % 3].c.to_vec()
    }

    fn payoff(&self, seat: usize) -> f32 {
        self.inner.payoff(seat % 3)
    }

    fn win_target(&self, seat: usize) -> f32 {
        self.inner.win_prob_target(seat % 3)
    }

    fn num_legal(&self) -> usize {
        self.cached_legal.len()
    }

    fn legal_strings(&self) -> Vec<String> {
        self.cached_legal
            .iter()
            .map(|m| if m.is_empty() { "PASS".to_string() } else { m.to_card_string() })
            .collect()
    }

    fn step_index(&mut self, idx: usize) {
        let mv = self.cached_legal[idx];
        self.inner.step(&mv);
        self.refresh_legal();
    }

    fn min_steps_for_seat(&self, seat: usize) -> i32 {
        min_steps(&self.inner.hand[seat % 3])
    }

    fn is_spring(&self) -> bool {
        self.inner.is_spring()
    }

    /// Exact PerfectDouCPP encoder: returns (x_imp[1676], seq[5400], extra[362], action_feats[M*186])
    fn encode_pdc(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let (x_imp, seq, extra) = encode_pdc_state(&self.inner);
        let acts = encode_pdc_actions(&self.inner, &self.cached_legal);
        (x_imp, seq, extra, acts)
    }

    /// Exact DouZero-ADP encoder: returns (z[810], x_batch[M * x_dim], x_dim)
    fn encode_douzero(&self) -> (Vec<f32>, Vec<f32>, usize) {
        let x_dim = if self.inner.turn == 0 { 373 } else { 484 };
        let (z, x_batch) = encode_douzero_obs(&self.inner, &self.cached_legal);
        (z, x_batch, x_dim)
    }

    /// Unified DouLoop encoder (strictly zero-cheating): (static, hist, acts, rules)
    #[pyo3(signature = (max_hist = 64))]
    fn encode_douloop(&self, max_hist: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        encode_douloop_obs(&self.inner, &self.cached_legal, max_hist)
    }

    /// DouLoop v3 zero-cheating encoder (`4x15` thermometer, PDC-grade structure): (static[479], hist[H*24], acts[M*80], rules[12])
    #[pyo3(signature = (max_hist = 64))]
    fn encode_douloop_v3(&self, max_hist: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let m = self.cached_legal.len();
        let cand_ids: Vec<usize> = (0..m).collect();
        let mut s_out = vec![0.0f32; DL3_STATIC_DIM];
        let mut h_out = vec![0.0f32; max_hist * DL_HIST_DIM];
        let mut hv_out = vec![0u8; max_hist];
        let mut a_out = vec![0.0f32; m * DL3_ACT_DIM];
        let mut av_out = vec![0u8; m];
        let mut r_out = vec![0.0f32; DL_RULE_DIM];
        encode_douloop_v3_into(
            &self.inner,
            &self.cached_legal,
            &cand_ids,
            max_hist,
            m,
            &mut s_out,
            &mut h_out,
            &mut hv_out,
            &mut a_out,
            &mut av_out,
            &mut r_out,
        );
        (s_out, h_out, a_out, r_out)
    }

    /// Privileged full-info God Critic state (TRAINING ONLY — NEVER passed to Actor!)
    fn encode_god(&self) -> Vec<f32> {
        encode_god_state(&self.inner)
    }

    /// Deep-clone the engine at the exact current game state.
    fn clone_engine(&self) -> Self {
        self.clone()
    }

    /// Zero-cheating determinization: keeps acting hand, history, public bottom-card
    /// constraints, and opponent/teammate card counts exact, while uniformly reshuffling
    /// all genuinely hidden cards between the other two seats.
    fn determinize_others(&self, seed: u64) -> Self {
        use crate::cards::Rng;
        let g = &self.inner;
        let mut out = self.clone();
        let me = g.turn % 3;
        let o1 = (me + 1) % 3;
        let o2 = (me + 2) % 3;
        let n1 = g.hand[o1].total() as usize;
        let n2 = g.hand[o2].total() as usize;

        // Public bottom-card lower bound for Landlord (seat 0) when a Peasant acts.
        let mut h1 = CardSet::empty();
        let mut h2 = CardSet::empty();
        let mut pool: Vec<u8> = Vec::with_capacity(n1 + n2);
        let mut fixed1 = 0usize;
        let mut fixed2 = 0usize;
        for r in 0..RANKS {
            let mut rem = g.hand[o1].c[r] + g.hand[o2].c[r];
            if o1 == 0 {
                let forced = g.bottom.c[r].saturating_sub(g.played[0].c[r]).min(rem);
                h1.c[r] += forced;
                rem -= forced;
                fixed1 += forced as usize;
            } else if o2 == 0 {
                let forced = g.bottom.c[r].saturating_sub(g.played[0].c[r]).min(rem);
                h2.c[r] += forced;
                rem -= forced;
                fixed2 += forced as usize;
            }
            for _ in 0..rem {
                pool.push(r as u8);
            }
        }
        let mut rng = Rng::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        for i in (1..pool.len()).rev() {
            let j = rng.below(i + 1);
            pool.swap(i, j);
        }
        let need1 = n1.saturating_sub(fixed1);
        for &r in &pool[..need1] {
            h1.c[r as usize] += 1;
        }
        for &r in &pool[need1..] {
            h2.c[r as usize] += 1;
        }
        debug_assert_eq!(h1.total() as usize, n1);
        debug_assert_eq!(h2.total() as usize, n2);
        debug_assert_eq!(fixed2 + pool.len().saturating_sub(need1), n2);
        out.inner.hand[o1] = h1;
        out.inner.hand[o2] = h2;
        out.refresh_legal();
        out
    }
}

#[pyfunction]
fn detect_move_type(card_str: &str) -> (u8, i32, usize) {
    let cs = CardSet::from_str_cards(card_str);
    let info = detect_move(&cs);
    (info.kind as u8, info.rank, info.len)
}

#[pyfunction]
fn min_steps_str(card_str: &str) -> i32 {
    min_steps(&CardSet::from_str_cards(card_str))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ENGINE_VERSION", ENGINE_VERSION)?;
    m.add("RANKS", RANKS)?;
    m.add("PDC_NODE_SIZE", PDC_NODE_SIZE)?;
    m.add("PDC_LSTM_STEPS", PDC_LSTM_STEPS)?;
    m.add("PDC_LSTM_IN", PDC_LSTM_IN)?;
    m.add("PDC_EXTRA_SIZE", PDC_EXTRA_SIZE)?;
    m.add("PDC_ACTION_SIZE", PDC_ACTION_SIZE)?;
    m.add("DZ_Z_STEPS", DZ_Z_STEPS)?;
    m.add("DZ_Z_IN", DZ_Z_IN)?;
    m.add("DL_STATIC_FEATS", DL_STATIC_FEATS)?;
    m.add("DL_HIST_DIM", DL_HIST_DIM)?;
    m.add("DL_ACT_DIM", DL_ACT_DIM)?;
    m.add("DL_RULE_DIM", DL_RULE_DIM)?;
    m.add("DL_GOD_STATIC_DIM", DL_GOD_STATIC_DIM)?;
    m.add("DL_BELIEF_DIM", DL_BELIEF_DIM)?;
    m.add("DL_OPEN_DELTA_DIM", DL_OPEN_DELTA_DIM)?;
    m.add("DL3_STATIC_DIM", DL3_STATIC_DIM)?;
    m.add("DL3_ACT_DIM", DL3_ACT_DIM)?;
    m.add("DL3_OPEN_DELTA_DIM", DL3_OPEN_DELTA_DIM)?;
    m.add("DL3_BELIEF_FULL_DIM", DL3_BELIEF_FULL_DIM)?;
    m.add("DL3_BELIEF_BASIC_DIM", DL3_BELIEF_BASIC_DIM)?;
    m.add_class::<PyRulesConfig>()?;
    m.add_class::<PyGameEngine>()?;
    m.add_class::<PyDouLoopEnvBatch>()?;
    m.add_class::<PyDouLoopV3EnvBatch>()?;
    m.add_function(wrap_pyfunction!(detect_move_type, m)?)?;
    m.add_function(wrap_pyfunction!(min_steps_str, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::Rng;
    use crate::moves::MoveType;

    #[test]
    fn test_move_detection() {
        assert_eq!(detect_move(&CardSet::from_str_cards("")).kind, MoveType::Pass);
        assert_eq!(detect_move(&CardSet::from_str_cards("34567")).kind, MoveType::Straight);
        assert_eq!(detect_move(&CardSet::from_str_cards("BR")).kind, MoveType::Rocket);
        assert_eq!(detect_move(&CardSet::from_str_cards("AAAA")).kind, MoveType::Bomb);
        assert_eq!(detect_move(&CardSet::from_str_cards("33344456")).kind, MoveType::PlaneSolo);
        assert_eq!(detect_move(&CardSet::from_str_cards("3334445566")).kind, MoveType::PlanePair);
        assert_eq!(detect_move(&CardSet::from_str_cards("777789")).kind, MoveType::FourTwo);
        assert_eq!(detect_move(&CardSet::from_str_cards("77778899")).kind, MoveType::FourTwoPair);
        assert_eq!(detect_move(&CardSet::from_str_cards("TJQKA2")).kind, MoveType::Wrong);
    }

    #[test]
    fn test_oracle_sanity() {
        assert_eq!(min_steps(&CardSet::from_str_cards("34567")), 1);
        assert_eq!(min_steps(&CardSet::from_str_cards("BR")), 1);
        assert_eq!(min_steps(&CardSet::from_str_cards("33344456")), 1);
        assert_eq!(min_steps(&CardSet::from_str_cards("3334")), 1);
        assert_eq!(min_steps(&CardSet::from_str_cards("3579BR")), 5);
    }

    #[test]
    fn test_bitwise_zero_cheating_invariance() {
        let mut g1 = Game::new(RulesConfig::default());
        g1.deal_with_seed(20261226, 0);
        // Play 3 random moves so history is non-empty
        let mut rng = Rng::new(77);
        for _ in 0..3 {
            let l = g1.legal();
            let mv = l[rng.below(l.len())];
            g1.step(&mv);
        }
        // Swap hidden cards between the two non-acting opponents (preserving their totals!)
        let mut g2 = g1.clone();
        let opp1 = g2.next_seat();
        let opp2 = g2.prev_seat();
        let mut a = -1isize;
        let mut b = -1isize;
        for r in 0..RANKS {
            if a < 0 && g2.hand[opp1].c[r] > 0 && g2.hand[opp2].c[r] == 0 {
                a = r as isize;
            } else if b < 0 && g2.hand[opp2].c[r] > 0 && g2.hand[opp1].c[r] == 0 {
                b = r as isize;
            }
        }
        assert!(a >= 0 && b >= 0);
        let (au, bu) = (a as usize, b as usize);
        g2.hand[opp1].c[au] -= 1;
        g2.hand[opp1].c[bu] += 1;
        g2.hand[opp2].c[bu] -= 1;
        g2.hand[opp2].c[au] += 1;
        assert_eq!(g1.hand[opp1].total(), g2.hand[opp1].total());
        assert_eq!(g1.hand[opp2].total(), g2.hand[opp2].total());

        // DouLoop actor observation MUST be bitwise identical!
        let l1 = g1.legal();
        let l2 = g2.legal();
        let (s1, h1, a1, r1) = encode_douloop_obs(&g1, &l1, 64);
        let (s2, h2, a2, r2) = encode_douloop_obs(&g2, &l2, 64);
        assert_eq!(s1, s2);
        assert_eq!(h1, h2);
        assert_eq!(a1, a2);
        assert_eq!(r1, r2);

        // PerfectDouCPP actor observation MUST also be bitwise identical (while extra differs!)
        let (p1, seq1, ex1) = encode_pdc_state(&g1);
        let (p2, seq2, ex2) = encode_pdc_state(&g2);
        assert_eq!(p1, p2);
        assert_eq!(seq1, seq2);
        assert_ne!(ex1, ex2);

        // Privileged God Critic state MUST distinguish swapped hidden hands while Actor stays blind!
        let god1 = encode_god_state(&g1);
        let god2 = encode_god_state(&g2);
        assert_eq!(god1.len(), DL_GOD_STATIC_DIM);
        assert_ne!(god1, god2);

        // Zero-cheating determinization preserves acting hand, counts, union, bottom bounds & actor obs!
        let eng = PyGameEngine {
            inner: g1.clone(),
            cached_legal: l1.clone(),
        };
        for s in 10..30u64 {
            let det = eng.determinize_others(s);
            let me = eng.inner.turn;
            let o1 = (me + 1) % 3;
            let o2 = (me + 2) % 3;
            assert_eq!(det.inner.hand[me].c, eng.inner.hand[me].c);
            assert_eq!(det.inner.hand[o1].total(), eng.inner.hand[o1].total());
            assert_eq!(det.inner.hand[o2].total(), eng.inner.hand[o2].total());
            for r in 0..RANKS {
                assert_eq!(
                    det.inner.hand[o1].c[r] + det.inner.hand[o2].c[r],
                    eng.inner.hand[o1].c[r] + eng.inner.hand[o2].c[r]
                );
                if me != 0 {
                    let forced = eng.inner.bottom.c[r].saturating_sub(eng.inner.played[0].c[r]);
                    assert!(det.inner.hand[0].c[r] >= forced);
                }
            }
            let (ds, dh, da, dr) = encode_douloop_obs(&det.inner, &det.cached_legal, 64);
            assert_eq!(ds, s1);
            assert_eq!(dh, h1);
            assert_eq!(da, a1);
            assert_eq!(dr, r1);
        }
    }

    #[test]
    fn test_random_games_zero_sum_and_terminate() {
        let mut rng = Rng::new(12345);
        for seed in 1..=50u64 {
            let mut g = Game::new(RulesConfig::default());
            g.deal_with_seed(seed, (seed % 3) as usize);
            let mut steps = 0;
            while !g.over && steps < 400 {
                let l = g.legal();
                assert!(!l.is_empty());
                let mv = l[rng.below(l.len())];
                g.step(&mv);
                steps += 1;
            }
            assert!(g.over);
            let sum = g.payoff(0) + g.payoff(1) + g.payoff(2);
            assert!((sum).abs() < 1e-5, "payoff must be zero-sum: {sum}");
        }
    }
}
