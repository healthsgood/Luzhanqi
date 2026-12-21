use rand::Rng;

use crate::engine::{GamePhase, GameState, ACTION_SPACE, GLOBAL_FEATURES, SPATIAL_CHANNELS};
use crate::graph::NODE_COUNT;

/// A single MCTS search tree over one determinized world.
/// Designed for batched neural-network leaf evaluation across hundreds of parallel trees on MPS/CUDA!
pub struct MctsTree {
    nodes: Vec<MctsNode>,
    root_state: GameState,
    /// (node_idx, edge_idx, actor_turn) — storing actor_turn makes backup sign bugs mathematically impossible!
    pending_path: Vec<(usize, usize, u8)>,
    pending_state: Option<GameState>,
    c_puct: f32,
}

struct MctsNode {
    actions: Vec<u16>,
    priors: Vec<f32>,
    visits: Vec<u32>,
    value_sums: Vec<f32>,
    children: Vec<Option<usize>>,
    total_visits: u32,
    raw_value: f32,
    expanded: bool,
}

impl MctsNode {
    fn new() -> Self {
        Self {
            actions: Vec::new(),
            priors: Vec::new(),
            visits: Vec::new(),
            value_sums: Vec::new(),
            children: Vec::new(),
            total_visits: 0,
            raw_value: 0.0,
            expanded: false,
        }
    }
}

pub enum StepResult {
    /// Needs neural network evaluation on the leaf written into the caller's buffers.
    NeedsEval,
    /// Hit a terminal node directly and backed up without needing NN inference.
    TerminalBackedUp,
}

impl MctsTree {
    pub fn new(root_state: GameState, c_puct: f32) -> Self {
        Self {
            nodes: vec![MctsNode::new()],
            root_state,
            pending_path: Vec::with_capacity(32),
            pending_state: None,
            c_puct,
        }
    }

    /// Traverse from root using PUCT until reaching an unexpanded leaf or terminal state.
    pub fn select_leaf(&mut self, spatial_out: &mut [f32], global_out: &mut [f32]) -> StepResult {
        self.pending_path.clear();
        let mut state = self.root_state.clone();
        let mut node_idx = 0usize;

        loop {
            if state.phase != GamePhase::Playing {
                self.backup_terminal(&state);
                return StepResult::TerminalBackedUp;
            }

            let node = &self.nodes[node_idx];
            if !node.expanded {
                state.encode_observation(0, spatial_out, global_out);
                self.pending_state = Some(state);
                return StepResult::NeedsEval;
            }

            if node.actions.is_empty() {
                self.backup_leaf_value(-1.0, state.current_turn);
                return StepResult::TerminalBackedUp;
            }

            let sqrt_n = ((node.total_visits as f32) + 1.0).sqrt();
            // KataGo Dynamic FPU: relative to node.raw_value (prevents exploration freeze when V > 0!)
            let fpu_reduction = if node_idx == 0 { 0.10 } else { 0.25 };
            let fpu = (node.raw_value - fpu_reduction).clamp(-1.0, 1.0);
            let mut best_edge = 0usize;
            let mut best_score = f32::NEG_INFINITY;

            for i in 0..node.actions.len() {
                let n = node.visits[i] as f32;
                let q = if n > 0.0 { node.value_sums[i] / n } else { fpu };
                let u = self.c_puct * node.priors[i] * sqrt_n / (1.0 + n);
                let score = q + u;
                if score > best_score {
                    best_score = score;
                    best_edge = i;
                }
            }

            let act = node.actions[best_edge];
            let actor_turn = state.current_turn;
            self.pending_path.push((node_idx, best_edge, actor_turn));

            let child_opt = self.nodes[node_idx].children[best_edge];
            let next_node_idx = match child_opt {
                Some(c) => c,
                None => {
                    let new_idx = self.nodes.len();
                    self.nodes.push(MctsNode::new());
                    self.nodes[node_idx].children[best_edge] = Some(new_idx);
                    new_idx
                }
            };

            let ok = state.apply_action(act);
            if !ok {
                self.backup_leaf_value(-1.0, actor_turn);
                return StepResult::TerminalBackedUp;
            }
            node_idx = next_node_idx;
        }
    }

    /// Expand the pending leaf using neural network logits (3600) and scalar value [-1, 1], then back up.
    pub fn expand_and_backup<R: Rng>(
        &mut self,
        policy_logits: &[f32],
        value: f32,
        add_dirichlet_at_root: bool,
        dirichlet_eps: f32,
        rng: &mut R,
    ) {
        let Some(state) = self.pending_state.take() else {
            return;
        };

        let leaf_idx = match self.pending_path.last() {
            None => 0usize,
            Some(&(p_idx, e_idx, _)) => self.nodes[p_idx].children[e_idx].unwrap_or(0),
        };

        let legal = state.legal_actions();
        if legal.is_empty() {
            self.nodes[leaf_idx].expanded = true;
            self.backup_leaf_value(-1.0, state.current_turn);
            return;
        }

        // Masked softmax strictly over legal actions!
        let mut max_logit = f32::NEG_INFINITY;
        for &a in &legal {
            let l = policy_logits[a as usize];
            if l > max_logit {
                max_logit = l;
            }
        }
        let mut priors = Vec::with_capacity(legal.len());
        let mut sum = 0.0f32;
        for &a in &legal {
            let e = (policy_logits[a as usize] - max_logit).exp();
            priors.push(e);
            sum += e;
        }
        if sum > 0.0 && sum.is_finite() {
            for p in &mut priors {
                *p /= sum;
            }
        } else {
            let u = 1.0 / (legal.len() as f32);
            for p in &mut priors {
                *p = u;
            }
        }

        // Spiky AlphaZero-style Dirichlet(alpha ~ 0.3) noise at root so exploration focuses on a few alternatives
        if add_dirichlet_at_root && leaf_idx == 0 && priors.len() > 1 {
            let mut noise = Vec::with_capacity(priors.len());
            let mut nsum = 0.0f32;
            for _ in 0..priors.len() {
                // Sample Gamma(0.3, 1) cleanly via Johnk/power transform: (-ln(u)) * v^(1/0.3)
                let u: f32 = rng.gen::<f32>().clamp(1e-6, 1.0 - 1e-6);
                let v: f32 = rng.gen::<f32>().clamp(1e-6, 1.0 - 1e-6);
                let g = (-u.ln()) * v.powf(1.0 / 0.3);
                noise.push(g);
                nsum += g;
            }
            if nsum > 0.0 {
                for (p, n) in priors.iter_mut().zip(noise.iter()) {
                    *p = (1.0 - dirichlet_eps) * (*p) + dirichlet_eps * (*n / nsum);
                }
            }
        }

        let clamped_v = value.clamp(-1.0, 1.0);
        let len = legal.len();
        let node = &mut self.nodes[leaf_idx];
        node.actions = legal;
        node.priors = priors;
        node.visits = vec![0; len];
        node.value_sums = vec![0.0; len];
        node.children = vec![None; len];
        node.raw_value = clamped_v;
        node.expanded = true;

        self.backup_leaf_value(clamped_v, state.current_turn);
    }

    /// Backpropagate terminal/adjudicated outcome directly for every edge's `actor_turn` (100% sign-safe!).
    /// Uses `adjudicated_value` so draws/cutoffs carry material & draw-contempt gradients instead of blind 0.0!
    fn backup_terminal(&mut self, terminal_state: &GameState) {
        for &(node_idx, edge_idx, actor_turn) in self.pending_path.iter().rev() {
            let v = terminal_state.adjudicated_value(actor_turn);
            let node = &mut self.nodes[node_idx];
            node.total_visits += 1;
            node.visits[edge_idx] += 1;
            node.value_sums[edge_idx] += v;
        }
    }

    /// Backpropagate NN leaf value (evaluated from `leaf_turn`'s perspective) to every edge's `actor_turn`.
    fn backup_leaf_value(&mut self, leaf_value: f32, leaf_turn: u8) {
        for &(node_idx, edge_idx, actor_turn) in self.pending_path.iter().rev() {
            let v = if actor_turn == leaf_turn { leaf_value } else { -leaf_value };
            let node = &mut self.nodes[node_idx];
            node.total_visits += 1;
            node.visits[edge_idx] += 1;
            node.value_sums[edge_idx] += v;
        }
    }

    pub fn root_visit_counts(&self) -> (&[u16], &[u32]) {
        let root = &self.nodes[0];
        (&root.actions, &root.visits)
    }

    pub fn root_mean_value(&self) -> f32 {
        let root = &self.nodes[0];
        if root.total_visits == 0 {
            return 0.0;
        }
        let sum: f32 = root.value_sums.iter().sum();
        sum / (root.total_visits as f32)
    }
}

/// Batched Root-Determinized ISMCTS Manager for `N` concurrent games × `D` fair determinizations each!
/// Evaluates all leaves in a single dense contiguous float buffer for PyTorch MPS/CUDA GPU inference.
pub struct BatchedIsmcts {
    trees: Vec<MctsTree>,
    num_games: usize,
    determinizations: usize,
    needs_eval_indices: Vec<usize>,
}

impl BatchedIsmcts {
    pub fn new<R: Rng>(
        states: &[GameState],
        determinizations: usize,
        c_puct: f32,
        rng: &mut R,
    ) -> Self {
        let num_games = states.len();
        let mut trees = Vec::with_capacity(num_games * determinizations);
        for st in states {
            for _ in 0..determinizations {
                let det = st.determinize_fair(rng);
                trees.push(MctsTree::new(det, c_puct));
            }
        }
        Self {
            trees,
            num_games,
            determinizations,
            needs_eval_indices: Vec::with_capacity(num_games * determinizations),
        }
    }

    /// Run one selection wave across all trees. Returns `(batch_size, flat_spatial, flat_global)`.
    pub fn select_batch(&mut self) -> (usize, Vec<f32>, Vec<f32>) {
        self.needs_eval_indices.clear();
        let total = self.trees.len();
        let sp_stride = SPATIAL_CHANNELS * NODE_COUNT;
        let mut spatial = Vec::with_capacity(total * sp_stride);
        let mut global = Vec::with_capacity(total * GLOBAL_FEATURES);

        let mut sp_tmp = vec![0.0f32; sp_stride];
        let mut gl_tmp = vec![0.0f32; GLOBAL_FEATURES];

        for idx in 0..total {
            match self.trees[idx].select_leaf(&mut sp_tmp, &mut gl_tmp) {
                StepResult::NeedsEval => {
                    self.needs_eval_indices.push(idx);
                    spatial.extend_from_slice(&sp_tmp);
                    global.extend_from_slice(&gl_tmp);
                }
                StepResult::TerminalBackedUp => {}
            }
        }

        (self.needs_eval_indices.len(), spatial, global)
    }

    /// Feed back batched NN outputs (`batch * 3600` logits, `batch` values) to expand and back up all pending leaves.
    pub fn apply_eval_batch<R: Rng>(
        &mut self,
        policy_logits_flat: &[f32],
        values: &[f32],
        add_dirichlet: bool,
        dirichlet_eps: f32,
        rng: &mut R,
    ) {
        for (b, &tree_idx) in self.needs_eval_indices.iter().enumerate() {
            let start = b * ACTION_SPACE;
            let end = start + ACTION_SPACE;
            self.trees[tree_idx].expand_and_backup(
                &policy_logits_flat[start..end],
                values[b],
                add_dirichlet,
                dirichlet_eps,
                rng,
            );
        }
        self.needs_eval_indices.clear();
    }

    /// Aggregate visit counts across all `D` fair determinizations for each game `g in 0..num_games`.
    /// Returns per-game `(actions, normalized_policy_probs, mean_root_value)`.
    pub fn collect_policies(&self) -> Vec<(Vec<u16>, Vec<f32>, f32)> {
        let mut out = Vec::with_capacity(self.num_games);
        for g in 0..self.num_games {
            let base = g * self.determinizations;
            let (base_actions, _) = self.trees[base].root_visit_counts();
            if base_actions.is_empty() {
                out.push((Vec::new(), Vec::new(), 0.0));
                continue;
            }
            let mut merged_visits = vec![0u32; base_actions.len()];
            let mut val_sum = 0.0f32;
            for d in 0..self.determinizations {
                let t = &self.trees[base + d];
                val_sum += t.root_mean_value();
                let (acts, vis) = t.root_visit_counts();
                if acts.len() == base_actions.len() {
                    for i in 0..acts.len() {
                        merged_visits[i] += vis[i];
                    }
                }
            }
            let total_v: u32 = merged_visits.iter().sum();
            let probs: Vec<f32> = if total_v > 0 {
                merged_visits.iter().map(|&v| (v as f32) / (total_v as f32)).collect()
            } else {
                vec![1.0 / (base_actions.len() as f32); base_actions.len()]
            };
            out.push((
                base_actions.to_vec(),
                probs,
                val_sum / (self.determinizations as f32),
            ));
        }
        out
    }
}
