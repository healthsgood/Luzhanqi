//! Strictly Zero-Cheating, 16-Rule-Aware Tactical Teacher in Rust for Fast SFT Cold-Start.
//!
//! Generates thousands of high-quality, decisive Junqi games in seconds on Apple Silicon
//! so the Transformer starts AlphaZero RL with crisp tactical fundamentals (free captures,
//! recapture awareness, Bomb trades, mine clearing, Flag pursuit, anti-oscillation)
//! before pure self-play RL takes over with zero human ceiling!

use rand::Rng;

use crate::engine::{
    is_movable_rank, CombatOutcome, GamePhase, GameState, Piece, RulesConfig, Side,
    GLOBAL_FEATURES, RANK_BOMB, RANK_ENGINEER, RANK_FLAG, RANK_LANDMINE, SPATIAL_CHANNELS,
};
use crate::graph::{BoardGraph, NodeType, COLS, NODE_COUNT};

#[inline]
fn manhattan(a: usize, b: usize) -> i32 {
    let (ar, ac) = ((a / COLS) as i32, (a % COLS) as i32);
    let (br, bc) = ((b / COLS) as i32, (b % COLS) as i32);
    (ar - br).abs() + (ac - bc).abs()
}

/// Precomputed public threat map for a given board state (STRICTLY reads only revealed pieces!).
struct PublicThreatMap {
    /// Highest rank among revealed enemy pieces that can reach `node` (0 if none)
    enemy_max_rank: [u8; NODE_COUNT],
    /// Whether any revealed enemy Bomb can reach `node`
    enemy_bomb_threat: [bool; NODE_COUNT],
    /// Revealed enemy Landmine locations
    enemy_mines: Vec<usize>,
    /// Revealed enemy Flag location (if revealed)
    enemy_flag: Option<usize>,
    /// Revealed enemy movable piece locations + ranks
    enemy_movables: Vec<(usize, u8)>,
    unrevealed_count: usize,
    my_mine_clearers_revealed: usize,
}

impl PublicThreatMap {
    fn build(state: &GameState, my_side: Side) -> Self {
        let graph = BoardGraph::global();
        let enemy_side = my_side.opposite();
        let mut enemy_max_rank = [0u8; NODE_COUNT];
        let mut enemy_bomb_threat = [false; NODE_COUNT];
        let mut enemy_mines = Vec::with_capacity(3);
        let mut enemy_flag = None;
        let mut enemy_movables = Vec::with_capacity(20);
        let mut unrevealed_count = 0usize;
        let mut my_mine_clearers_revealed = 0usize;

        for idx in 0..NODE_COUNT {
            let Some(p) = state.board[idx] else {
                continue;
            };
            if !p.is_revealed {
                unrevealed_count += 1;
                continue;
            }
            if p.side == my_side {
                if state.can_piece_capture_special(p, state.rules.mine_is_smallest) {
                    my_mine_clearers_revealed += 1;
                }
                continue;
            }
            if p.side != enemy_side {
                continue;
            }
            if p.rank == RANK_LANDMINE {
                enemy_mines.push(idx);
                continue;
            }
            if p.rank == RANK_FLAG {
                enemy_flag = Some(idx);
                continue;
            }
            if !is_movable_rank(p.rank) {
                continue;
            }
            enemy_movables.push((idx, p.rank));

            let reach = graph.reachable_mask(idx, p.rank == RANK_ENGINEER, state.occupied_mask, |t| {
                // Can threaten empty squares or non-camp squares
                match state.board[t] {
                    None => true,
                    Some(occ) => occ.is_revealed && occ.side == my_side && graph.node_types[t] != NodeType::Camp,
                }
            });
            let mut m = reach;
            while m != 0 {
                let to = m.trailing_zeros() as usize;
                m &= m - 1;
                if p.rank == RANK_BOMB {
                    enemy_bomb_threat[to] = true;
                } else if p.rank > enemy_max_rank[to] {
                    enemy_max_rank[to] = p.rank;
                }
            }
        }

        Self {
            enemy_max_rank,
            enemy_bomb_threat,
            enemy_mines,
            enemy_flag,
            enemy_movables,
            unrevealed_count,
            my_mine_clearers_revealed,
        }
    }

    /// Check if `attacker` standing at `node` (after moving from `from`) is immediately endangered
    /// by any revealed enemy piece (excluding `ignore_enemy_at`, e.g., a piece we just captured).
    fn is_endangered_after_move(
        &self,
        state: &GameState,
        attacker: Piece,
        from: usize,
        to: usize,
        ignore_enemy_at: Option<usize>,
    ) -> bool {
        let graph = BoardGraph::global();
        let nt = graph.node_types[to];
        if nt == NodeType::Camp {
            return false;
        }
        if nt == NodeType::Headquarters
            && !state.rules.hq_allow_attack
            && attacker.rank != RANK_LANDMINE
            && attacker.rank != RANK_FLAG
        {
            return false;
        }
        let next_occ = (state.occupied_mask & !(1u64 << from)) | (1u64 << to);
        for &(en_idx, en_rank) in &self.enemy_movables {
            if Some(en_idx) == ignore_enemy_at {
                continue;
            }
            // Does this enemy piece threaten to kill/destroy `attacker`?
            let dangerous = en_rank == RANK_BOMB || en_rank >= attacker.rank;
            if !dangerous {
                continue;
            }
            let reach = graph.reachable_mask(en_idx, en_rank == RANK_ENGINEER, next_occ, |t| t == to);
            if (reach & (1u64 << to)) != 0 {
                return true;
            }
        }
        false
    }
}

/// Strictly zero-cheating tactical evaluation of all legal actions for `state.current_turn`.
/// Returns `(actions, raw_scores)` — NEVER inspects unrevealed piece identities!
pub fn score_legal_actions_zero_cheating(
    state: &GameState,
    prev_move_for_turn: Option<u16>,
) -> (Vec<u16>, Vec<f32>) {
    let legal = state.legal_actions();
    if legal.is_empty() {
        return (legal, Vec::new());
    }

    let graph = BoardGraph::global();
    let my_side = state.current_side();
    let enemy_side = my_side.opposite();
    let enemy_mines_left = state.remaining_mines(enemy_side);
    let tm = PublicThreatMap::build(state, my_side);

    // Count how many revealed + unrevealed movable pieces I have left (to avoid last-piece suicide)
    let my_total_movables: usize = if my_side == Side::None {
        21
    } else {
        let si = GameState::side_index(my_side);
        (2usize..12usize)
            .map(|r| crate::engine::STANDARD_COUNTS[r].saturating_sub(state.dead_counts[si][r]) as usize)
            .sum()
    };

    let mut scores = Vec::with_capacity(legal.len());

    for &act in &legal {
        let from = (act as usize) / NODE_COUNT;
        let to = (act as usize) % NODE_COUNT;

        // --- Case 1: FLIP ---
        if from == to {
            let mut sc = if tm.unrevealed_count > 30 {
                48.0
            } else if tm.unrevealed_count > 16 {
                34.0
            } else {
                20.0
            };
            if graph.is_railway_node[from] {
                sc += 6.0;
            }
            // Slight caution flipping right next to enemy big piece, bonus near friendly pieces
            if tm.enemy_max_rank[from] >= 8 {
                sc -= 10.0;
            } else if tm.enemy_max_rank[from] > 0 {
                sc -= 4.0;
            }
            if my_side != Side::None {
                for edge in &graph.edges[from] {
                    if let Some(np) = state.board[edge.to as usize] {
                        if np.is_revealed && np.side == my_side && is_movable_rank(np.rank) {
                            sc += 4.5;
                            break;
                        }
                    }
                }
            }
            scores.push(sc);
            continue;
        }

        // --- Case 2 / 3: MOVE or CAPTURE ---
        let Some(attacker) = state.board[from] else {
            scores.push(-500.0);
            continue;
        };
        let atk_w = GameState::piece_weight(attacker.rank);
        let is_mine_clearer = state.can_piece_capture_special(attacker, state.rules.mine_is_smallest);
        let is_flag_taker = attacker.rank != RANK_BOMB
            && state.can_piece_capture_special(attacker, state.rules.flag_is_smallest);
        let is_last_mine_clearer = is_mine_clearer && enemy_mines_left > 0 && tm.my_mine_clearers_revealed <= 1;

        let mut sc = 0.0f32;

        if let Some(defender) = state.board[to] {
            // CAPTURE!
            if defender.rank == RANK_FLAG {
                scores.push(6000.0);
                continue;
            }
            let def_w = GameState::piece_weight(defender.rank);
            match state.resolve_combat(attacker, defender) {
                CombatOutcome::AttackerWins => {
                    if defender.rank == RANK_LANDMINE {
                        // Clearing enemy mines is essential to win!
                        sc += 310.0 + (3 - enemy_mines_left) as f32 * 60.0;
                    } else {
                        sc += 125.0 + def_w * 1.65;
                    }
                    // Recapture lookahead: deduct if enemy immediately kills our attacker on `to`
                    if tm.is_endangered_after_move(state, attacker, from, to, Some(to)) {
                        sc -= atk_w * 0.92;
                        if is_last_mine_clearer {
                            sc -= 90.0;
                        }
                    }
                }
                CombatOutcome::BothDestroyed => {
                    if attacker.rank == RANK_BOMB {
                        if defender.rank == RANK_LANDMINE {
                            sc += if tm.my_mine_clearers_revealed == 0 { 220.0 } else { 115.0 };
                        } else if defender.rank >= 9 {
                            // Bomb vs Division(9), Corps(10), Commander(11): great trade!
                            sc += 155.0 + (def_w - atk_w) * 1.9;
                        } else if defender.rank >= 7 {
                            sc += 30.0;
                        } else {
                            sc -= 130.0;
                        }
                    } else {
                        // Equal-rank trade
                        sc += 32.0 + def_w * 0.35;
                        if is_last_mine_clearer {
                            sc -= 140.0;
                        }
                        if my_total_movables <= 1 {
                            sc -= 1200.0;
                        }
                    }
                }
                CombatOutcome::DefenderWins => {
                    sc -= 420.0 + atk_w * 2.2;
                    if my_total_movables <= 1 {
                        sc -= 2000.0;
                    }
                }
                _ => sc -= 600.0,
            }
            scores.push(sc);
            continue;
        }

        // QUIET MOVE (to empty square)
        let from_in_camp = graph.node_types[from] == NodeType::Camp;
        let to_in_camp = graph.node_types[to] == NodeType::Camp;
        let from_threatened = !from_in_camp
            && (tm.enemy_max_rank[from] > attacker.rank
                || (tm.enemy_bomb_threat[from] && attacker.rank >= 8)
                || (tm.enemy_max_rank[from] == attacker.rank && is_last_mine_clearer));
        let to_endangered = tm.is_endangered_after_move(state, attacker, from, to, None);

        if from_threatened && !to_endangered {
            sc += 95.0 + atk_w * 0.95;
            if is_last_mine_clearer {
                sc += 65.0;
            }
        } else if to_endangered {
            sc -= 115.0 + atk_w * 0.90;
            if is_last_mine_clearer {
                sc -= 100.0;
            }
        }

        if to_in_camp && !from_in_camp && (attacker.rank >= 7 || is_last_mine_clearer) {
            sc += 24.0;
        }
        if graph.is_railway_node[to] && !graph.is_railway_node[from] && !to_endangered {
            sc += 10.0;
        }

        // Next-ply offensive threat created from `to`
        let next_occ = (state.occupied_mask & !(1u64 << from)) | (1u64 << to);
        let next_reach = graph.reachable_mask(to, attacker.rank == RANK_ENGINEER, next_occ, |t| {
            match state.board[t] {
                Some(def) if def.is_revealed && def.side == enemy_side => {
                    let nt = graph.node_types[t];
                    if nt == NodeType::Camp {
                        return false;
                    }
                    if nt == NodeType::Headquarters
                        && !state.rules.hq_allow_attack
                        && def.rank != RANK_LANDMINE
                        && def.rank != RANK_FLAG
                    {
                        return false;
                    }
                    true
                }
                _ => false,
            }
        });
        let mut best_threat_bonus = 0.0f32;
        let mut m = next_reach;
        while m != 0 {
            let tgt = m.trailing_zeros() as usize;
            m &= m - 1;
            if let Some(def) = state.board[tgt] {
                let bonus = if def.rank == RANK_FLAG && enemy_mines_left == 0 && is_flag_taker {
                    150.0
                } else if def.rank == RANK_LANDMINE && is_mine_clearer {
                    95.0
                } else if attacker.rank == RANK_BOMB && def.rank >= 9 {
                    65.0
                } else if attacker.rank > def.rank && def.rank >= RANK_ENGINEER {
                    35.0 + GameState::piece_weight(def.rank) * 0.45
                } else {
                    0.0
                };
                if bonus > best_threat_bonus {
                    best_threat_bonus = bonus;
                }
            }
        }
        sc += best_threat_bonus;

        // Endgame pursuit: guide mine-clearers toward revealed mines, flag-takers toward flag, big pieces toward smaller prey
        if is_flag_taker && enemy_mines_left == 0 {
            if let Some(flag_idx) = tm.enemy_flag {
                let d_now = manhattan(from, flag_idx);
                let d_nxt = manhattan(to, flag_idx);
                sc += (d_now - d_nxt) as f32 * 55.0;
            }
        } else if is_mine_clearer && !tm.enemy_mines.is_empty() {
            let d_now = tm.enemy_mines.iter().map(|&mi| manhattan(from, mi)).min().unwrap_or(0);
            let d_nxt = tm.enemy_mines.iter().map(|&mi| manhattan(to, mi)).min().unwrap_or(0);
            sc += (d_now - d_nxt) as f32 * 30.0;
        } else if attacker.rank >= 5 && !to_endangered {
            let prey_dist = |pos: usize| -> Option<i32> {
                tm.enemy_movables
                    .iter()
                    .filter(|&&(idx, r)| {
                        graph.node_types[idx] != NodeType::Camp
                            && r >= RANK_ENGINEER
                            && r < attacker.rank
                    })
                    .map(|&(idx, _)| manhattan(pos, idx))
                    .min()
            };
            if let (Some(d_now), Some(d_nxt)) = (prey_dist(from), prey_dist(to)) {
                sc += (d_now - d_nxt) as f32 * 12.0;
            }
        }

        // Strict anti-oscillation & anti-repetition
        if let Some(prev) = prev_move_for_turn {
            let (pf, pt) = ((prev as usize) / NODE_COUNT, (prev as usize) % NODE_COUNT);
            if pf != pt && from == pt && to == pf {
                sc -= 170.0;
            }
        }
        if !state.recent_hashes.is_empty() {
            let mut probe = state.clone();
            if probe.apply_action(act) {
                let ph = probe.position_hash();
                if state.recent_hashes.contains(&ph) {
                    sc -= 260.0;
                }
            }
        }

        scores.push(sc);
    }

    (legal, scores)
}

/// Convert raw teacher tactical scores into a clean softmax probability distribution.
pub fn scores_to_probs(scores: &[f32], temperature: f32) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0 / temperature.max(1e-3);
    let max_s = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = Vec::with_capacity(scores.len());
    let mut sum = 0.0f32;
    for &s in scores {
        // Clamp exponent argument for numerical safety
        let e = ((s - max_s) * inv_t).max(-40.0).exp();
        probs.push(e);
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        for p in &mut probs {
            *p /= sum;
        }
    } else {
        let u = 1.0 / (scores.len() as f32);
        probs.fill(u);
    }
    probs
}

pub struct TeacherDataset {
    pub num_positions: usize,
    pub decisive_games: usize,
    pub avg_steps: f32,
    /// `[num_positions * 34 * 60]` uint8 binary spatial planes
    pub spatial_u8: Vec<u8>,
    /// `[num_positions * 32]` f32 global features
    pub global_f32: Vec<f32>,
    /// `[num_positions]` f32 blended value target (0.65 * z_final + 0.35 * instant_public_adv)
    pub values_f32: Vec<f32>,
    /// CSR offsets `[num_positions + 1]` into `pol_actions_u16` & `pol_probs_f32`
    pub pol_offsets_u32: Vec<u32>,
    pub pol_actions_u16: Vec<u16>,
    pub pol_probs_f32: Vec<f32>,
}

/// Play `num_games` full zero-cheating tactical teacher games across all 16 rule combos in pure Rust!
pub fn generate_teacher_dataset<R: Rng>(
    num_games: usize,
    max_total_steps: u16,
    rng: &mut R,
) -> TeacherDataset {
    let sp_stride = SPATIAL_CHANNELS * NODE_COUNT;
    let est_pos = num_games * 160;
    let mut spatial_u8 = Vec::with_capacity(est_pos * sp_stride);
    let mut global_f32 = Vec::with_capacity(est_pos * GLOBAL_FEATURES);
    let mut values_f32 = Vec::with_capacity(est_pos);
    let mut pol_offsets_u32 = Vec::with_capacity(est_pos + 1);
    pol_offsets_u32.push(0);
    let mut pol_actions_u16 = Vec::with_capacity(est_pos * 32);
    let mut pol_probs_f32 = Vec::with_capacity(est_pos * 32);

    let mut sp_tmp = vec![0.0f32; sp_stride];
    let mut gl_tmp = vec![0.0f32; GLOBAL_FEATURES];
    let mut decisive_games = 0usize;
    let mut total_steps_sum = 0usize;

    for _ in 0..num_games {
        let rules = RulesConfig::sample_for_training(rng, max_total_steps);
        let mut st = GameState::new_random(rules, rng);
        let mut prev_moves: [Option<u16>; 2] = [None, None];

        // Store per-game trajectory before labeling with game outcome
        struct StepRec {
            turn: u8,
            inst_adv: f32,
            sp_start: usize,
        }
        let mut traj: Vec<StepRec> = Vec::with_capacity(240);

        while st.phase == GamePhase::Playing {
            let turn = st.current_turn;
            let (acts, scores) = score_legal_actions_zero_cheating(&st, prev_moves[turn as usize]);
            if acts.is_empty() {
                break;
            }

            // Sharp target distribution (T=22 points) preserves crisp top move + runner-up nuance
            let target_probs = scores_to_probs(&scores, 22.0);
            // Slightly warmer playout sampling early on for broad board/opening diversity
            let sample_temp = if st.total_steps < 40 { 38.0 } else { 20.0 };
            let sample_probs = scores_to_probs(&scores, sample_temp);

            // Random 4x exact board symmetry augmentation
            let sym = rng.gen_range(0u8..4u8);
            st.encode_observation(sym, &mut sp_tmp, &mut gl_tmp);

            let sp_start = spatial_u8.len();
            spatial_u8.extend(sp_tmp.iter().map(|&v| if v > 0.5 { 1u8 } else { 0u8 }));
            global_f32.extend_from_slice(&gl_tmp);
            for (&a, &p) in acts.iter().zip(target_probs.iter()) {
                pol_actions_u16.push(GameState::sym_action(a, sym));
                pol_probs_f32.push(p);
            }
            pol_offsets_u32.push(pol_actions_u16.len() as u32);
            traj.push(StepRec {
                turn,
                inst_adv: st.public_advantage_tanh(turn),
                sp_start,
            });

            // Sample action
            let r: f32 = rng.gen();
            let mut acc = 0.0f32;
            let mut chosen = acts[acts.len() - 1];
            for (&a, &p) in acts.iter().zip(sample_probs.iter()) {
                acc += p;
                if r <= acc {
                    chosen = a;
                    break;
                }
            }
            prev_moves[turn as usize] = Some(chosen);
            if !st.apply_action(chosen) {
                break;
            }
        }

        if st.phase == GamePhase::Player0Win || st.phase == GamePhase::Player1Win {
            decisive_games += 1;
        }
        total_steps_sum += st.total_steps as usize;

        for rec in &traj {
            let _ = rec.sp_start;
            let z_final = st.adjudicated_value(rec.turn);
            // Blend final outcome (65%) + instant public material/mine advantage (35%)
            // so Value Head learns immediate capture sensitivity from step 1!
            let v_target = (0.65 * z_final + 0.35 * rec.inst_adv).clamp(-1.0, 1.0);
            values_f32.push(v_target);
        }
    }

    let num_positions = values_f32.len();
    TeacherDataset {
        num_positions,
        decisive_games,
        avg_steps: (total_steps_sum as f32) / (num_games.max(1) as f32),
        spatial_u8,
        global_f32,
        values_f32,
        pol_offsets_u32,
        pol_actions_u16,
        pol_probs_f32,
    }
}
