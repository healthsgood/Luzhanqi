mod engine;
mod graph;
mod mcts;
mod teacher;

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn f32_slice_as_bytes(slice: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4) }
}

fn u32_slice_as_bytes(slice: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4) }
}

fn u16_slice_as_bytes(slice: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 2) }
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 4;
    let mut out = Vec::with_capacity(n);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

use crate::engine::{
    GamePhase, GameState, RulesConfig, ACTION_ACCEPT_DRAW, ACTION_DECLINE_DRAW,
    ACTION_OFFER_DRAW, ACTION_SPACE, ACTION_SPACE_V4, GLOBAL_FEATURES, GLOBAL_FEATURES_V4,
    SPATIAL_CHANNELS,
};
use crate::graph::{COLS, NODE_COUNT, ROWS};
use crate::mcts::BatchedIsmcts;
use crate::teacher::generate_teacher_dataset;

#[pyclass(name = "RulesConfig")]
#[derive(Clone)]
pub struct PyRulesConfig {
    pub inner: RulesConfig,
}

#[pymethods]
impl PyRulesConfig {
    #[new]
    #[pyo3(signature = (mine_is_smallest=true, flag_is_smallest=true, hq_allow_attack=false, draw_70_enabled=false, max_total_steps=400, max_no_capture_steps=0, mutual_draw_enabled=false))]
    fn new(
        mine_is_smallest: bool,
        flag_is_smallest: bool,
        hq_allow_attack: bool,
        draw_70_enabled: bool,
        max_total_steps: u16,
        max_no_capture_steps: u16,
        mutual_draw_enabled: bool,
    ) -> Self {
        Self {
            inner: RulesConfig {
                mine_is_smallest,
                flag_is_smallest,
                hq_allow_attack,
                draw_70_enabled,
                max_total_steps,
                max_no_capture_steps,
                mutual_draw_enabled,
            },
        }
    }

    #[getter]
    fn mine_is_smallest(&self) -> bool { self.inner.mine_is_smallest }
    #[getter]
    fn flag_is_smallest(&self) -> bool { self.inner.flag_is_smallest }
    #[getter]
    fn hq_allow_attack(&self) -> bool { self.inner.hq_allow_attack }
    #[getter]
    fn draw_70_enabled(&self) -> bool { self.inner.draw_70_enabled }
    #[getter]
    fn max_total_steps(&self) -> u16 { self.inner.max_total_steps }
    #[getter]
    fn mutual_draw_enabled(&self) -> bool { self.inner.mutual_draw_enabled }
}

#[pyclass(name = "GameEngine")]
#[derive(Clone)]
pub struct PyGameEngine {
    pub state: GameState,
}

#[pymethods]
impl PyGameEngine {
    #[new]
    #[pyo3(signature = (rules=None, seed=42))]
    fn new(rules: Option<PyRulesConfig>, seed: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let r = rules.map(|x| x.inner).unwrap_or_default();
        Self {
            state: GameState::new_random(r, &mut rng),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (seed, max_total_steps=400, mutual_draw=false))]
    fn new_sampled_rules(seed: u64, max_total_steps: u16, mutual_draw: bool) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let r = if mutual_draw {
            RulesConfig::sample_for_training_v4(&mut rng, max_total_steps)
        } else {
            RulesConfig::sample_for_training(&mut rng, max_total_steps)
        };
        Self {
            state: GameState::new_random(r, &mut rng),
        }
    }

    #[getter]
    fn current_turn(&self) -> u8 { self.state.current_turn }
    #[getter]
    fn phase(&self) -> u8 { self.state.phase as u8 }
    #[getter]
    fn win_cause(&self) -> u8 { self.state.win_cause as u8 }
    #[getter]
    fn draw_cause(&self) -> u8 { self.state.draw_cause as u8 }
    #[getter]
    fn is_over(&self) -> bool { self.state.phase != GamePhase::Playing }
    #[getter]
    fn total_steps(&self) -> u16 { self.state.total_steps }
    #[getter]
    fn steps_since_capture(&self) -> u16 { self.state.steps_since_capture }
    #[getter]
    fn has_pending_draw(&self) -> bool { self.state.pending_draw_from.is_some() }
    #[getter]
    fn can_offer_draw(&self) -> bool { self.state.can_offer_draw() }
    #[getter]
    fn draw_cooldown(&self) -> u8 { self.state.draw_cooldown }
    #[getter]
    fn mutual_draw_enabled(&self) -> bool { self.state.rules.mutual_draw_enabled }

    fn legal_actions(&self) -> Vec<u16> {
        self.state.legal_actions()
    }

    fn apply_action(&mut self, action_id: u16) -> bool {
        self.state.apply_action(action_id)
    }

    fn terminal_value(&self, perspective_slot: u8) -> f32 {
        self.state.terminal_value(perspective_slot)
    }

    fn adjudicated_value(&self, perspective_slot: u8) -> f32 {
        self.state.adjudicated_value(perspective_slot)
    }

    /// Encode canonical zero-cheating observation with symmetry `sym` (0..4).
    /// Returns `(spatial_flat[2040], global_flat[32])`.
    #[pyo3(signature = (sym=0))]
    fn encode_observation(&self, sym: u8) -> (Vec<f32>, Vec<f32>) {
        let mut sp = vec![0.0f32; SPATIAL_CHANNELS * NODE_COUNT];
        let mut gl = vec![0.0f32; GLOBAL_FEATURES];
        self.state.encode_observation(sym, &mut sp, &mut gl);
        (sp, gl)
    }

    /// Encode v4 canonical observation including 3 mutual-draw global features (`global_flat[35]`).
    #[pyo3(signature = (sym=0))]
    fn encode_observation_v4(&self, sym: u8) -> (Vec<f32>, Vec<f32>) {
        let mut sp = vec![0.0f32; SPATIAL_CHANNELS * NODE_COUNT];
        let mut gl = vec![0.0f32; GLOBAL_FEATURES_V4];
        self.state.encode_observation_v4(sym, &mut sp, &mut gl);
        (sp, gl)
    }

    fn clone_engine(&self) -> Self {
        self.clone()
    }

    #[staticmethod]
    fn sym_action(action_id: u16, sym: u8) -> u16 {
        GameState::sym_action(action_id, sym)
    }

    /// Pick a move using the built-in zero-cheating LLM-evolved Gen 7 heuristic champion (`teacher.rs`).
    /// `temperature <= 0.01` = greedy argmax; higher = softer/weaker heuristic play.
    #[pyo3(signature = (prev_move=None, temperature=0.0, seed=1234))]
    fn g7_action(&self, prev_move: Option<u16>, temperature: f32, seed: u64) -> Option<u16> {
        let (acts, scores) = crate::teacher::score_legal_actions_zero_cheating(&self.state, prev_move);
        if acts.is_empty() {
            return None;
        }
        if temperature <= 0.01 || acts.len() == 1 {
            let mut best = 0usize;
            for i in 1..scores.len() {
                if scores[i] > scores[best] {
                    best = i;
                }
            }
            return Some(acts[best]);
        }
        let probs = crate::teacher::scores_to_probs(&scores, temperature);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let r: f32 = rng.gen();
        let mut acc = 0.0f32;
        for (i, &p) in probs.iter().enumerate() {
            acc += p;
            if acc >= r {
                return Some(acts[i]);
            }
        }
        acts.last().copied()
    }
}

#[pyclass(name = "BatchedIsmcts")]
pub struct PyBatchedIsmcts {
    inner: BatchedIsmcts,
    rng: Xoshiro256PlusPlus,
}

#[pymethods]
impl PyBatchedIsmcts {
    #[new]
    #[pyo3(signature = (engines, determinizations=4, c_puct=1.5, seed=1234))]
    fn new(
        engines: Vec<PyRef<PyGameEngine>>,
        determinizations: usize,
        c_puct: f32,
        seed: u64,
    ) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let states: Vec<GameState> = engines.iter().map(|e| e.state.clone()).collect();
        let inner = BatchedIsmcts::new(&states, determinizations.max(1), c_puct, &mut rng);
        Self { inner, rng }
    }

    fn select_batch(&mut self) -> (usize, Vec<f32>, Vec<f32>) {
        self.inner.select_batch()
    }

    /// Zero-boxing raw f32 byte buffer version of `select_batch` (5-10x faster Python<->Rust transfer).
    fn select_batch_bytes<'py>(&mut self, py: Python<'py>) -> (usize, Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        let (n, sp, gl) = self.inner.select_batch();
        (n, PyBytes::new(py, f32_slice_as_bytes(&sp)), PyBytes::new(py, f32_slice_as_bytes(&gl)))
    }

    #[pyo3(signature = (policy_logits_flat, values, add_dirichlet=false, dirichlet_eps=0.25))]
    fn apply_eval_batch(
        &mut self,
        policy_logits_flat: Vec<f32>,
        values: Vec<f32>,
        add_dirichlet: bool,
        dirichlet_eps: f32,
    ) {
        self.inner.apply_eval_batch(
            &policy_logits_flat,
            &values,
            add_dirichlet,
            dirichlet_eps,
            &mut self.rng,
        );
    }

    /// Zero-boxing raw f32 byte buffer version of `apply_eval_batch`.
    #[pyo3(signature = (policy_logits_bytes, values_bytes, add_dirichlet=false, dirichlet_eps=0.25))]
    fn apply_eval_batch_bytes(
        &mut self,
        policy_logits_bytes: &[u8],
        values_bytes: &[u8],
        add_dirichlet: bool,
        dirichlet_eps: f32,
    ) {
        let logits = bytes_to_f32_vec(policy_logits_bytes);
        let vals = bytes_to_f32_vec(values_bytes);
        self.inner.apply_eval_batch(&logits, &vals, add_dirichlet, dirichlet_eps, &mut self.rng);
    }

    fn collect_policies(&self) -> Vec<(Vec<u16>, Vec<f32>, f32)> {
        self.inner.collect_policies()
    }
}

/// Generate a fast zero-cheating tactical teacher dataset across all 16 rule combos in pure Rust.
/// Returns `(num_pos, decisive_games, avg_steps, spatial_u8, global_f32, values_f32, pol_offsets_u32, pol_actions_u16, pol_probs_f32)`.
#[pyfunction]
#[pyo3(signature = (num_games, seed=2026, max_total_steps=360))]
fn generate_teacher_games<'py>(
    py: Python<'py>,
    num_games: usize,
    seed: u64,
    max_total_steps: u16,
) -> (
    usize,
    usize,
    f32,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
) {
    let ds = py.allow_threads(|| {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        generate_teacher_dataset(num_games, max_total_steps, &mut rng)
    });
    (
        ds.num_positions,
        ds.decisive_games,
        ds.avg_steps,
        PyBytes::new(py, &ds.spatial_u8),
        PyBytes::new(py, f32_slice_as_bytes(&ds.global_f32)),
        PyBytes::new(py, f32_slice_as_bytes(&ds.values_f32)),
        PyBytes::new(py, u32_slice_as_bytes(&ds.pol_offsets_u32)),
        PyBytes::new(py, u16_slice_as_bytes(&ds.pol_actions_u16)),
        PyBytes::new(py, f32_slice_as_bytes(&ds.pol_probs_f32)),
    )
}

/// High-throughput zero-Python-boxing batch environment for Pure 0-Search PPO (`mlx_pg` / `mlx_pg_v4`).
/// Eliminates ~120M Python float allocations per iteration by returning raw contiguous `PyBytes` buffers
/// and performing masked softmax sampling + `apply_action` straight in Rust.
#[pyclass(name = "PgEnvBatch")]
pub struct PyPgEnvBatch {
    states: Vec<GameState>,
    mutual_draw: bool,
    rng: Xoshiro256PlusPlus,
}

#[pymethods]
impl PyPgEnvBatch {
    #[new]
    #[pyo3(signature = (n_games, seed=2026, max_total_steps=400, mutual_draw=false))]
    fn new(n_games: usize, seed: u64, max_total_steps: u16, mutual_draw: bool) -> Self {
        let states: Vec<GameState> = (0..n_games)
            .map(|i| {
                let mut r = Xoshiro256PlusPlus::seed_from_u64(seed.wrapping_mul(10007).wrapping_add(i as u64));
                let rules = if mutual_draw {
                    RulesConfig::sample_for_training_v4(&mut r, max_total_steps)
                } else {
                    RulesConfig::sample_for_training(&mut r, max_total_steps)
                };
                GameState::new_random(rules, &mut r)
            })
            .collect();
        Self {
            states,
            mutual_draw,
            rng: Xoshiro256PlusPlus::seed_from_u64(seed.wrapping_add(999_983)),
        }
    }

    fn len(&self) -> usize {
        self.states.len()
    }

    fn active_indices(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.states.len());
        for (i, st) in self.states.iter().enumerate() {
            if st.phase == GamePhase::Playing {
                out.push(i);
            }
        }
        out
    }

    fn current_turns(&self, indices: Vec<usize>) -> Vec<u8> {
        indices.into_iter().map(|i| self.states[i].current_turn).collect()
    }

    /// Encode canonical zero-cheating observations & legal moves for `indices` as contiguous raw bytes.
    /// Returns `(sp_f32_bytes, gl_f32_bytes, legal_offsets_u32_bytes, legal_actions_u16_bytes)`.
    fn encode_batch<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    ) {
        let b = indices.len();
        let sp_stride = SPATIAL_CHANNELS * NODE_COUNT;
        let gl_stride = if self.mutual_draw { GLOBAL_FEATURES_V4 } else { GLOBAL_FEATURES };
        let use_v4 = self.mutual_draw;

        let mut sp = vec![0.0f32; b * sp_stride];
        let mut gl = vec![0.0f32; b * gl_stride];
        let mut offsets = Vec::with_capacity(b + 1);
        let mut acts = Vec::with_capacity(b * 32);
        offsets.push(0u32);

        for (k, &gi) in indices.iter().enumerate() {
            let st = &self.states[gi];
            let sp_row = &mut sp[k * sp_stride..(k + 1) * sp_stride];
            let gl_row = &mut gl[k * gl_stride..(k + 1) * gl_stride];
            if use_v4 {
                st.encode_observation_v4(0, sp_row, gl_row);
            } else {
                st.encode_observation(0, sp_row, gl_row);
            }
            let leg = st.legal_actions();
            acts.extend_from_slice(&leg);
            offsets.push(acts.len() as u32);
        }

        (
            PyBytes::new(py, f32_slice_as_bytes(&sp)),
            PyBytes::new(py, f32_slice_as_bytes(&gl)),
            PyBytes::new(py, u32_slice_as_bytes(&offsets)),
            PyBytes::new(py, u16_slice_as_bytes(&acts)),
        )
    }

    /// Masked softmax sampling + `apply_action` straight in Rust using raw `logits_f32` bytes.
    /// Returns `(chosen_i32_bytes, old_log_prob_f32_bytes)`.
    fn sample_and_step<'py>(
        &mut self,
        py: Python<'py>,
        indices: Vec<usize>,
        logits_bytes: &[u8],
        action_stride: usize,
        offsets_bytes: &[u8],
        actions_bytes: &[u8],
        temperature: f32,
    ) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        let b = indices.len();
        let logits_ptr = logits_bytes.as_ptr() as *const f32;
        let off_ptr = offsets_bytes.as_ptr() as *const u32;
        let act_ptr = actions_bytes.as_ptr() as *const u16;
        let inv_t = 1.0f32 / temperature.max(1e-3);

        let mut chosen = vec![-1i32; b];
        let mut old_lps = vec![0.0f32; b];

        for (k, &gi) in indices.iter().enumerate() {
            let p0 = unsafe { *off_ptr.add(k) as usize };
            let p1 = unsafe { *off_ptr.add(k + 1) as usize };
            let n_acts = p1 - p0;
            if n_acts == 0 {
                continue;
            }
            let row_base = k * action_stride;
            let mut max_v = f32::NEG_INFINITY;
            for j in 0..n_acts {
                let a = unsafe { *act_ptr.add(p0 + j) as usize };
                let v = unsafe { *logits_ptr.add(row_base + a) } * inv_t;
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum_e = 0.0f32;
            for j in 0..n_acts {
                let a = unsafe { *act_ptr.add(p0 + j) as usize };
                let raw = (unsafe { *logits_ptr.add(row_base + a) } * inv_t - max_v).clamp(-40.0, 0.0);
                sum_e += raw.exp();
            }
            let log_z = if sum_e > 0.0 && sum_e.is_finite() {
                sum_e.ln()
            } else {
                (n_acts as f32).ln()
            };
            let pick = if sum_e > 0.0 && sum_e.is_finite() {
                let target = self.rng.gen::<f32>() * sum_e;
                let mut acc = 0.0f32;
                let mut idx = n_acts - 1;
                for j in 0..n_acts {
                    let a = unsafe { *act_ptr.add(p0 + j) as usize };
                    let raw = (unsafe { *logits_ptr.add(row_base + a) } * inv_t - max_v).clamp(-40.0, 0.0);
                    acc += raw.exp();
                    if acc >= target {
                        idx = j;
                        break;
                    }
                }
                idx
            } else {
                self.rng.gen_range(0..n_acts)
            };
            let act_u16 = unsafe { *act_ptr.add(p0 + pick) };
            let raw_pick = unsafe { *logits_ptr.add(row_base + act_u16 as usize) } * inv_t - max_v;
            let lp = if sum_e > 0.0 && sum_e.is_finite() {
                raw_pick - log_z
            } else {
                -(n_acts as f32).ln()
            };
            chosen[k] = act_u16 as i32;
            old_lps[k] = lp;
            self.states[gi].apply_action(act_u16);
        }

        let ch_bytes = unsafe {
            std::slice::from_raw_parts(chosen.as_ptr() as *const u8, chosen.len() * 4)
        };
        (
            PyBytes::new(py, ch_bytes),
            PyBytes::new(py, f32_slice_as_bytes(&old_lps)),
        )
    }

    /// Step a batch of games using the built-in zero-cheating Gen 7 heuristic (`teacher.rs`),
    /// parallelized across CPU cores via zero-dependency `std::thread::scope` (no `unsafe`, no Mutex).
    /// `temps[k] <= 0.01` = sharp greedy G7; higher values (e.g. 0.4 / 0.9) = medium / weak noisy G7.
    /// Zero GPU cost!
    fn step_g7(&mut self, py: Python<'_>, indices: Vec<usize>, temps: Vec<f32>) -> Vec<i32> {
        let n = indices.len();
        let mut chosen = vec![-1i32; n];
        if n == 0 {
            return chosen;
        }
        let base_seed: u64 = self.rng.gen();
        let states_ref = &self.states;
        let eval_one = |k: usize, gi: usize| -> i32 {
            let st = &states_ref[gi];
            if st.phase != GamePhase::Playing {
                return -1;
            }
            let (acts, scores) = crate::teacher::score_legal_actions_zero_cheating(st, None);
            if acts.is_empty() {
                return -1;
            }
            let temp = temps.get(k).copied().unwrap_or(0.0);
            let act_u16 = if temp <= 0.01 || acts.len() == 1 {
                let mut best = 0usize;
                for i in 1..scores.len() {
                    if scores[i] > scores[best] {
                        best = i;
                    }
                }
                acts[best]
            } else {
                let probs = crate::teacher::scores_to_probs(&scores, temp);
                let mut local_rng = Xoshiro256PlusPlus::seed_from_u64(
                    base_seed ^ (gi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (k as u64),
                );
                let r: f32 = local_rng.gen();
                let mut acc = 0.0f32;
                let mut pick = acts.len() - 1;
                for (i, &p) in probs.iter().enumerate() {
                    acc += p;
                    if acc >= r {
                        pick = i;
                        break;
                    }
                }
                acts[pick]
            };
            act_u16 as i32
        };

        py.allow_threads(|| {
            if n < 8 {
                for (k, &gi) in indices.iter().enumerate() {
                    chosen[k] = eval_one(k, gi);
                }
            } else {
                let avail = std::thread::available_parallelism()
                    .map(|p| p.get())
                    .unwrap_or(4);
                let n_threads = avail.min(12).min((n + 3) / 4).max(1);
                let chunk_sz = (n + n_threads - 1) / n_threads;
                std::thread::scope(|s| {
                    for (t_idx, out_chunk) in chosen.chunks_mut(chunk_sz).enumerate() {
                        let start = t_idx * chunk_sz;
                        let idx_chunk = &indices[start..start + out_chunk.len()];
                        s.spawn(move || {
                            for (off, &gi) in idx_chunk.iter().enumerate() {
                                out_chunk[off] = eval_one(start + off, gi);
                            }
                        });
                    }
                });
            }
        });

        for (k, &gi) in indices.iter().enumerate() {
            let a = chosen[k];
            if a >= 0 {
                self.states[gi].apply_action(a as u16);
            }
        }
        chosen
    }

    /// Return per-game terminal summary tuples:
    /// `(phase, win_cause, draw_cause, total_steps, adj_val_p0, adj_val_p1)`.
    fn game_summaries(&self) -> Vec<(u8, u8, u8, u16, f32, f32)> {
        self.states
            .iter()
            .map(|st| {
                (
                    st.phase as u8,
                    st.win_cause as u8,
                    st.draw_cause as u8,
                    st.total_steps,
                    st.adjudicated_value(0),
                    st.adjudicated_value(1),
                )
            })
            .collect()
    }

    /// Detect finished slots, return their terminal summaries, and IMMEDIATELY reset them in-place
    /// with fresh sampled-rule games so the GPU rollout batch stays 100% full forever (zero tail waste!).
    /// Returns `Vec<(slot_idx, phase, win_cause, draw_cause, total_steps, adj_val_p0, adj_val_p1)>`.
    fn harvest_and_reset(
        &mut self,
        next_seed_base: u64,
        max_total_steps: u16,
    ) -> Vec<(usize, u8, u8, u8, u16, f32, f32)> {
        let mut finished = Vec::new();
        let use_v4 = self.mutual_draw;
        for i in 0..self.states.len() {
            if self.states[i].phase == GamePhase::Playing {
                continue;
            }
            let st = &self.states[i];
            finished.push((
                i,
                st.phase as u8,
                st.win_cause as u8,
                st.draw_cause as u8,
                st.total_steps,
                st.adjudicated_value(0),
                st.adjudicated_value(1),
            ));
            let mut r = Xoshiro256PlusPlus::seed_from_u64(
                next_seed_base
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(i as u64)
                    .wrapping_add(finished.len() as u64 * 10007),
            );
            let rules = if use_v4 {
                RulesConfig::sample_for_training_v4(&mut r, max_total_steps)
            } else {
                RulesConfig::sample_for_training(&mut r, max_total_steps)
            };
            self.states[i] = GameState::new_random(rules, &mut r);
        }
        finished
    }

    /// Return `(active_indices, active_turns)` in one single call to cut Python/Rust roundtrips.
    fn active_indices_and_turns(&self) -> (Vec<usize>, Vec<u8>) {
        let mut idx = Vec::with_capacity(self.states.len());
        let mut turns = Vec::with_capacity(self.states.len());
        for (i, st) in self.states.iter().enumerate() {
            if st.phase == GamePhase::Playing {
                idx.push(i);
                turns.push(st.current_turn);
            }
        }
        (idx, turns)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ROWS", ROWS)?;
    m.add("COLS", COLS)?;
    m.add("NODE_COUNT", NODE_COUNT)?;
    m.add("ACTION_SPACE", ACTION_SPACE)?;
    m.add("ACTION_OFFER_DRAW", ACTION_OFFER_DRAW)?;
    m.add("ACTION_ACCEPT_DRAW", ACTION_ACCEPT_DRAW)?;
    m.add("ACTION_DECLINE_DRAW", ACTION_DECLINE_DRAW)?;
    m.add("ACTION_SPACE_V4", ACTION_SPACE_V4)?;
    m.add("SPATIAL_CHANNELS", SPATIAL_CHANNELS)?;
    m.add("GLOBAL_FEATURES", GLOBAL_FEATURES)?;
    m.add("GLOBAL_FEATURES_V4", GLOBAL_FEATURES_V4)?;
    m.add_class::<PyRulesConfig>()?;
    m.add_class::<PyGameEngine>()?;
    m.add_class::<PyPgEnvBatch>()?;
    m.add_class::<PyBatchedIsmcts>()?;
    m.add_function(wrap_pyfunction!(generate_teacher_games, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use crate::engine::{DrawCause, Piece, Side, WinCause, RANK_ENGINEER, RANK_FLAG, RANK_LANDMINE};
    use crate::graph::BoardGraph;

    #[test]
    fn mutual_draw_offer_accept_decline_flow() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1234);
        let r = RulesConfig {
            mine_is_smallest: true,
            flag_is_smallest: true,
            hq_allow_attack: false,
            draw_70_enabled: true,
            max_total_steps: 400,
            max_no_capture_steps: 0,
            mutual_draw_enabled: true,
        };
        let mut st = GameState::new_random(r, &mut rng);
        for _ in 0..20 {
            let acts = st.legal_actions();
            assert!(!acts.contains(&ACTION_OFFER_DRAW));
            st.apply_action(acts[0]);
        }
        assert!(st.can_offer_draw());
        assert!(st.legal_actions().contains(&ACTION_OFFER_DRAW));
        let offerer = st.current_turn;
        let steps_before = st.total_steps;
        assert!(st.apply_action(ACTION_OFFER_DRAW));
        assert_eq!(st.total_steps, steps_before);
        assert_eq!(st.current_turn, 1 - offerer);
        assert_eq!(st.legal_actions(), vec![ACTION_ACCEPT_DRAW, ACTION_DECLINE_DRAW]);

        let mut accepted = st.clone();
        assert!(accepted.apply_action(ACTION_ACCEPT_DRAW));
        assert_eq!(accepted.phase, GamePhase::Draw);
        assert_eq!(accepted.draw_cause, DrawCause::MutualAgreement);
        assert_eq!(accepted.adjudicated_value(0), 0.0);
        assert_eq!(accepted.adjudicated_value(1), 0.0);

        assert!(st.apply_action(ACTION_DECLINE_DRAW));
        assert_eq!(st.phase, GamePhase::Playing);
        assert_eq!(st.current_turn, offerer);
        assert!(!st.can_offer_draw());
        assert_eq!(st.draw_cooldown, 16);
        assert!(!st.legal_actions().contains(&ACTION_OFFER_DRAW));
        assert_eq!(GameState::sym_action(ACTION_OFFER_DRAW, 3), ACTION_OFFER_DRAW);
    }

    #[test]
    fn random_setup_has_50_unrevealed_and_10_empty_camps() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let st = GameState::new_random(RulesConfig::default(), &mut rng);
        let g = BoardGraph::global();
        let mut count = 0;
        for i in 0..NODE_COUNT {
            if let Some(p) = st.board[i] {
                assert!(!p.is_revealed);
                assert_ne!(g.node_types[i], crate::graph::NodeType::Camp);
                count += 1;
            }
        }
        assert_eq!(count, 50);
    }

    #[test]
    fn determinize_fair_preserves_revealed_and_exact_deck_totals() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(99);
        let mut st = GameState::new_random(RulesConfig::default(), &mut rng);
        // Flip 6 pieces
        for n in [0u16, 1, 5, 10, 55, 59] {
            let _ = st.apply_action(n * 60 + n);
        }
        let det = st.determinize_fair(&mut rng);
        let mut counts = [[0u8; 12]; 2];
        for i in 0..NODE_COUNT {
            match (st.board[i], det.board[i]) {
                (Some(a), Some(b)) => {
                    assert_eq!(a.is_revealed, b.is_revealed);
                    if a.is_revealed {
                        assert_eq!(a, b);
                    }
                    counts[GameState::side_index(b.side)][b.rank as usize] += 1;
                }
                (None, None) => {}
                _ => panic!("occupancy mismatch after determinization"),
            }
        }
        for s in 0..2 {
            for r in 0..12 {
                assert_eq!(counts[s][r] + st.dead_counts[s][r], crate::engine::STANDARD_COUNTS[r]);
            }
        }
    }

    #[test]
    fn observation_is_zero_cheating_across_hidden_permutations() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(777);
        let mut st = GameState::new_random(RulesConfig::default(), &mut rng);
        for n in [0u16, 5, 55, 59] {
            let _ = st.apply_action(n * 60 + n);
        }
        let det = st.determinize_fair(&mut rng);
        let mut sp1 = vec![0.0; SPATIAL_CHANNELS * NODE_COUNT];
        let mut gl1 = vec![0.0; GLOBAL_FEATURES];
        let mut sp2 = vec![0.0; SPATIAL_CHANNELS * NODE_COUNT];
        let mut gl2 = vec![0.0; GLOBAL_FEATURES];
        st.encode_observation(0, &mut sp1, &mut gl1);
        det.encode_observation(0, &mut sp2, &mut gl2);
        assert_eq!(sp1, sp2);
        assert_eq!(gl1, gl2);
    }

    #[test]
    fn full_random_game_completes_legally() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026);
        let rules = RulesConfig {
            draw_70_enabled: true,
            max_total_steps: 400,
            ..RulesConfig::default()
        };
        let mut st = GameState::new_random(rules, &mut rng);
        let mut steps = 0;
        while st.phase == GamePhase::Playing && steps < 450 {
            let acts = st.legal_actions();
            assert!(!acts.is_empty());
            let pick = acts[rng.gen_range(0..acts.len())];
            assert!(st.apply_action(pick));
            steps += 1;
        }
        assert_ne!(st.phase, GamePhase::Playing);
        let _ = (Piece { side: Side::Red, rank: RANK_ENGINEER, is_revealed: true }, RANK_FLAG, RANK_LANDMINE);
    }

    #[test]
    fn mcts_flag_capture_has_positive_value_and_highest_visits() {
        // Regression test for CRITICAL Bug #1: Flag capture MUST back up +1.0 (NOT -1.0!)
        let mut st = GameState {
            rules: RulesConfig::default(),
            board: [None; NODE_COUNT],
            occupied_mask: 0,
            current_turn: 0,
            player0_side: Side::Red,
            player1_side: Side::Blue,
            phase: GamePhase::Playing,
            win_cause: WinCause::None,
            draw_cause: DrawCause::None,
            draw_initiator: 255,
            total_steps: 20,
            steps_since_capture: 0,
            last_to_node: None,
            dead_counts: [crate::engine::STANDARD_COUNTS; 2],
            recent_hashes: Vec::new(),
            pending_draw_from: None,
            draw_cooldown: 0,
        };
        // Mark all pieces dead except Red Engineer at (11,0)=55, Blue Flag at (11,1)=56, Blue Platoon at (0,0)=0
        st.dead_counts[0][RANK_ENGINEER as usize] -= 1;
        st.dead_counts[1][RANK_FLAG as usize] -= 1;
        st.dead_counts[1][4] -= 1; // Blue Platoon alive so game is active

        let eng_node = BoardGraph::to_index(11, 0);
        let flag_node = BoardGraph::to_index(11, 1);
        let blu_node = BoardGraph::to_index(0, 0);
        st.board[eng_node] = Some(Piece { side: Side::Red, rank: RANK_ENGINEER, is_revealed: true });
        st.board[flag_node] = Some(Piece { side: Side::Blue, rank: RANK_FLAG, is_revealed: true });
        st.board[blu_node] = Some(Piece { side: Side::Blue, rank: 4, is_revealed: true });
        st.occupied_mask = (1u64 << eng_node) | (1u64 << flag_node) | (1u64 << blu_node);

        // Verify flag capture sets WinCause::FlagCaptured
        let mut st_win = st.clone();
        let eng_node = BoardGraph::to_index(11, 0);
        let flag_node = BoardGraph::to_index(11, 1);
        let flag_act = (eng_node * NODE_COUNT + flag_node) as u16;
        assert!(st_win.apply_action(flag_act));
        assert_eq!(st_win.phase, GamePhase::Player0Win);
        assert_eq!(st_win.win_cause, WinCause::FlagCaptured);

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(123);
        let mut mcts = BatchedIsmcts::new(&[st], 1, 1.5, &mut rng);
        let zero_logits = vec![0.0f32; ACTION_SPACE];
        let zero_vals = vec![0.0f32; 1];

        for _ in 0..25 {
            let (n, _, _) = mcts.select_batch();
            if n > 0 {
                mcts.apply_eval_batch(&zero_logits[..n * ACTION_SPACE], &zero_vals[..n], false, 0.0, &mut rng);
            }
        }
        let pols = mcts.collect_policies();
        let (acts, probs, root_v) = &pols[0];
        let flag_idx = acts.iter().position(|&a| a == flag_act).expect("flag capture must be legal");
        let max_prob = probs.iter().cloned().fold(0.0f32, f32::max);
        assert_eq!(probs[flag_idx], max_prob, "MCTS must strongly prefer winning Flag capture!");
        assert!(probs[flag_idx] > 0.5, "Flag capture prob should dominate: {}", probs[flag_idx]);
        assert!(*root_v > 0.5, "Root mean value must be strongly positive: {}", root_v);
    }

    #[test]
    fn mcts_avoids_suiciding_last_movable_piece() {
        let mut st = GameState {
            rules: RulesConfig::default(),
            board: [None; NODE_COUNT],
            occupied_mask: 0,
            current_turn: 0,
            player0_side: Side::Red,
            player1_side: Side::Blue,
            phase: GamePhase::Playing,
            win_cause: WinCause::None,
            draw_cause: DrawCause::None,
            draw_initiator: 255,
            total_steps: 20,
            steps_since_capture: 0,
            last_to_node: None,
            dead_counts: [crate::engine::STANDARD_COUNTS; 2],
            recent_hashes: Vec::new(),
            pending_draw_from: None,
            draw_cooldown: 0,
        };
        st.dead_counts[0][4] -= 1; // Red Platoon (last movable!)
        st.dead_counts[0][RANK_FLAG as usize] -= 1;
        st.dead_counts[1][11] -= 1; // Blue Commander
        st.dead_counts[1][RANK_FLAG as usize] -= 1;

        let p_node = BoardGraph::to_index(5, 0);
        let c_node = BoardGraph::to_index(5, 1);
        let rf = BoardGraph::to_index(0, 1);
        let bf = BoardGraph::to_index(11, 1);
        st.board[p_node] = Some(Piece { side: Side::Red, rank: 4, is_revealed: true });
        st.board[c_node] = Some(Piece { side: Side::Blue, rank: 11, is_revealed: true });
        st.board[rf] = Some(Piece { side: Side::Red, rank: RANK_FLAG, is_revealed: true });
        st.board[bf] = Some(Piece { side: Side::Blue, rank: RANK_FLAG, is_revealed: true });
        st.occupied_mask = (1u64 << p_node) | (1u64 << c_node) | (1u64 << rf) | (1u64 << bf);

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(456);
        let mut mcts = BatchedIsmcts::new(&[st], 1, 1.5, &mut rng);
        let zero_logits = vec![0.0f32; ACTION_SPACE];
        let zero_vals = vec![0.0f32; 1];

        for _ in 0..30 {
            let (n, _, _) = mcts.select_batch();
            if n > 0 {
                mcts.apply_eval_batch(&zero_logits[..n * ACTION_SPACE], &zero_vals[..n], false, 0.0, &mut rng);
            }
        }
        let pols = mcts.collect_policies();
        let (acts, probs, _) = &pols[0];
        let suicide_act = (p_node * NODE_COUNT + c_node) as u16;
        let s_idx = acts.iter().position(|&a| a == suicide_act).unwrap();
        let max_prob = probs.iter().cloned().fold(0.0f32, f32::max);
        assert!(probs[s_idx] < max_prob, "MCTS must avoid suiciding last movable piece!");
    }

    #[test]
    fn adjudicated_value_breaks_draw_collapse_with_material_and_mine_signal() {
        let mut st = GameState {
            rules: RulesConfig::default(),
            board: [None; NODE_COUNT],
            occupied_mask: 0,
            current_turn: 0,
            player0_side: Side::Red,
            player1_side: Side::Blue,
            phase: GamePhase::Draw,
            win_cause: WinCause::None,
            draw_cause: DrawCause::MaxTotalSteps,
            draw_initiator: 255,
            total_steps: 200,
            steps_since_capture: 90,
            last_to_node: None,
            dead_counts: [[0; 12]; 2],
            recent_hashes: Vec::new(),
            pending_draw_from: None,
            draw_cooldown: 0,
        };
        // Even draw has slight draw contempt (-0.08) for both sides
        assert!(st.adjudicated_value(0) < 0.0);
        assert!(st.adjudicated_value(1) < 0.0);

        // Blue loses Commander(11), Corps(10), and 2 Landmines -> Red strongly positive on MaxTotalSteps!
        st.dead_counts[1][11] = 1;
        st.dead_counts[1][10] = 1;
        st.dead_counts[1][RANK_LANDMINE as usize] = 2;
        let v_red = st.adjudicated_value(0);
        let v_blue = st.adjudicated_value(1);
        assert!(v_red > 0.30 && v_red < 0.60, "Red advantage should be strong soft positive: {}", v_red);
        assert!(v_blue < -0.45 && v_blue > -0.75, "Blue disadvantage should be strong soft negative: {}", v_blue);

        // CRITICAL Regression: 3-fold Repetition MUST NEVER pay positive cash-out even when massively ahead!
        st.draw_cause = DrawCause::Repetition;
        st.draw_initiator = 0;
        assert!(st.adjudicated_value(0) <= -0.30, "Repetition initiator must be heavily penalized!");
        assert!(st.adjudicated_value(1) < 0.0, "Repetition non-initiator must still be negative!");

        // No-capture passive stall MUST NEVER pay positive cash-out!
        st.draw_cause = DrawCause::NoCaptureLimit;
        assert!(st.adjudicated_value(0) <= -0.05, "No-capture stall must never yield positive reward!");
    }

    #[test]
    fn teacher_is_strictly_zero_cheating_and_decisive() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(31415);
        let mut st = GameState::new_random(RulesConfig::default(), &mut rng);
        for n in [0u16, 5, 10, 55, 59] {
            let _ = st.apply_action(n * 60 + n);
        }
        let det = st.determinize_fair(&mut rng);
        let (a1, s1) = crate::teacher::score_legal_actions_zero_cheating(&st, None);
        let (a2, s2) = crate::teacher::score_legal_actions_zero_cheating(&det, None);
        assert_eq!(a1, a2);
        assert_eq!(s1, s2, "Teacher scores MUST be bitwise invariant to hidden piece permutations!");

        // Verify teacher plays decisive games cleanly
        let ds = generate_teacher_dataset(12, 360, &mut rng);
        assert!(ds.num_positions > 200);
        assert!(
            ds.decisive_games >= 6,
            "Teacher should play strongly decisive games: {}/12 decisive, avg_steps={:.1}",
            ds.decisive_games,
            ds.avg_steps
        );
    }
}
