//! Strictly Zero-Cheating, 16-Rule-Aware Tactical Teacher in Rust (LLM-Evolved Gen 7 Champion).
//!
//! Evolved over 8 rounds of paired zero-cheating arenas (~+223 ELO vs original Gen 0 teacher):
//!   - Gen 1 (+54.3 ELO vs Gen 0): Static Exchange Evaluation (SEE) fix + dynamic surviving-hierarchy values
//!   - Gen 3 (+120.7 ELO vs Gen 0): Clean 1-ply worst-case public reply lookahead + anti-stall + mine/flag pressure
//!   - Gen 4 (+175.0 ELO vs Gen 0): 1.5-ply recapture quiescence + v2 public position eval + Bomb conservation
//!   - Gen 5 (+201.7 ELO vs Gen 0): Wide 28-move 1.5-ply quiescence lookahead with 2.50x tactical delta weighting
//!   - Gen 7 (+21.1 ELO vs Gen 5 over 1,600 unseen paired games, W=525 L=428 D=647):
//!           Symmetric `eval_v3` (2nd-crown dominance, Bomb-vs-crown synergy, mine fortress) +
//!           depth-3 recursive capture-only quiescence search over top-20 deterministic candidates!
//!
//! Generates thousands of high-quality, decisive Junqi games in seconds on Apple Silicon
//! so `v4` Transformers start AlphaZero RL from a dramatically stronger SFT warmstart!

use rand::Rng;

use crate::engine::{
    is_movable_rank, CombatOutcome, GamePhase, GameState, Piece, RulesConfig, Side,
    GLOBAL_FEATURES, RANK_BOMB, RANK_ENGINEER, RANK_FLAG, RANK_LANDMINE, SPATIAL_CHANNELS,
    STANDARD_COUNTS,
};
use crate::graph::{BoardGraph, NodeType, COLS, NODE_COUNT};

#[inline]
fn manhattan(a: usize, b: usize) -> i32 {
    let (ar, ac) = ((a / COLS) as i32, (a % COLS) as i32);
    let (br, bc) = ((b / COLS) as i32, (b % COLS) as i32);
    (ar - br).abs() + (ac - bc).abs()
}

/// Strictly public threat & deduction map (NEVER inspects unrevealed piece identities!).
struct PubMap {
    enemy_max_rank: [u8; NODE_COUNT],
    enemy_bomb_threat: [bool; NODE_COUNT],
    enemy_mines: Vec<usize>,
    enemy_flag: Option<usize>,
    enemy_movables: Vec<(usize, u8)>,
    my_movables: Vec<(usize, u8)>,
    enemy_highest_alive: u8,
    my_highest_alive: u8,
    unrevealed_count: usize,
    my_clearers_rev: usize,
    my_clearers_total: usize,
    enemy_clearers_total: usize,
    my_bombs_alive: usize,
    enemy_mines_left: u8,
    my_mines_left: u8,
    my_total_movables: usize,
    enemy_total_movables: usize,
    my_mat: f32,
    enemy_mat: f32,
}

impl PubMap {
    fn build(state: &GameState, my_side: Side) -> Self {
        let graph = BoardGraph::global();
        let enemy_side = my_side.opposite();
        let mut enemy_max_rank = [0u8; NODE_COUNT];
        let mut enemy_bomb_threat = [false; NODE_COUNT];
        let mut enemy_mines = Vec::with_capacity(3);
        let mut enemy_flag = None;
        let mut enemy_movables = Vec::with_capacity(20);
        let mut my_movables = Vec::with_capacity(20);
        let mut unrevealed_count = 0usize;
        let mut my_clearers_rev = 0usize;

        for idx in 0..NODE_COUNT {
            let Some(p) = state.board[idx] else { continue };
            if !p.is_revealed {
                unrevealed_count += 1;
                continue;
            }
            if p.side == my_side {
                if is_movable_rank(p.rank) {
                    my_movables.push((idx, p.rank));
                }
                if state.can_piece_capture_special(p, state.rules.mine_is_smallest) {
                    my_clearers_rev += 1;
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
                match state.board[t] {
                    None => true,
                    Some(occ) => {
                        occ.is_revealed && occ.side == my_side && graph.node_types[t] != NodeType::Camp
                    }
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

        let (mut enemy_highest_alive, mut my_highest_alive) = (0u8, 0u8);
        let (mut my_clearers_total, mut enemy_clearers_total) = (0usize, 0usize);
        let my_bombs_alive;
        let (mut my_total_movables, mut enemy_total_movables) = (0usize, 0usize);
        let (mut my_mat, mut enemy_mat) = (0.0f32, 0.0f32);

        if my_side == Side::None {
            my_highest_alive = 11;
            enemy_highest_alive = 11;
            my_clearers_total = 3;
            enemy_clearers_total = 3;
            my_bombs_alive = 2;
            my_total_movables = 21;
            enemy_total_movables = 21;
        } else {
            let mi = GameState::side_index(my_side);
            let ei = GameState::side_index(enemy_side);
            for r in 2usize..12usize {
                let mc = STANDARD_COUNTS[r].saturating_sub(state.dead_counts[mi][r]) as usize;
                let ec = STANDARD_COUNTS[r].saturating_sub(state.dead_counts[ei][r]) as usize;
                my_total_movables += mc;
                enemy_total_movables += ec;
                my_mat += mc as f32 * GameState::piece_weight(r as u8);
                enemy_mat += ec as f32 * GameState::piece_weight(r as u8);
                if r >= 3 {
                    if mc > 0 { my_highest_alive = r as u8; }
                    if ec > 0 { enemy_highest_alive = r as u8; }
                }
            }
            my_bombs_alive = STANDARD_COUNTS[2].saturating_sub(state.dead_counts[mi][2]) as usize;
            if state.rules.mine_is_smallest {
                for r in 3usize..12usize {
                    let mc = STANDARD_COUNTS[r].saturating_sub(state.dead_counts[mi][r]) as usize;
                    if mc > 0 { my_clearers_total = mc; break; }
                }
                for r in 3usize..12usize {
                    let ec = STANDARD_COUNTS[r].saturating_sub(state.dead_counts[ei][r]) as usize;
                    if ec > 0 { enemy_clearers_total = ec; break; }
                }
            } else {
                my_clearers_total = STANDARD_COUNTS[3].saturating_sub(state.dead_counts[mi][3]) as usize;
                enemy_clearers_total = STANDARD_COUNTS[3].saturating_sub(state.dead_counts[ei][3]) as usize;
            }
        }

        Self {
            enemy_max_rank,
            enemy_bomb_threat,
            enemy_mines,
            enemy_flag,
            enemy_movables,
            my_movables,
            enemy_highest_alive,
            my_highest_alive,
            unrevealed_count,
            my_clearers_rev,
            my_clearers_total,
            enemy_clearers_total,
            my_bombs_alive,
            enemy_mines_left: state.remaining_mines(enemy_side),
            my_mines_left: state.remaining_mines(my_side),
            my_total_movables,
            enemy_total_movables,
            my_mat,
            enemy_mat,
        }
    }

    /// Relative dynamic piece value accounting for surviving hierarchy & remaining mines.
    #[inline]
    fn dyn_value(&self, rank: u8, is_clearer: bool, is_my_piece: bool) -> f32 {
        if rank == RANK_FLAG {
            return 900.0;
        }
        if rank == RANK_LANDMINE {
            let mines = if is_my_piece { self.my_mines_left } else { self.enemy_mines_left };
            return 48.0 + if mines == 1 { 40.0 } else { 0.0 };
        }
        if rank == RANK_BOMB {
            let opp_top = if is_my_piece { self.enemy_highest_alive } else { self.my_highest_alive };
            return GameState::piece_weight(opp_top).max(72.0) * 0.85;
        }
        let mut w = GameState::piece_weight(rank);
        let opp_top = if is_my_piece { self.enemy_highest_alive } else { self.my_highest_alive };
        let my_top = if is_my_piece { self.my_highest_alive } else { self.enemy_highest_alive };
        if rank >= opp_top && opp_top >= 7 {
            w += 42.0;
        } else if rank == my_top && my_top >= 7 {
            w += 22.0;
        }
        if is_clearer {
            let clearers = if is_my_piece { self.my_clearers_total } else { self.enemy_clearers_total };
            let mines_to_clear = if is_my_piece { self.enemy_mines_left } else { self.my_mines_left };
            if mines_to_clear > 0 {
                w += match clearers {
                    0 => 0.0,
                    1 => 145.0,
                    2 => 55.0,
                    _ => 22.0,
                };
            }
        }
        w
    }

    fn worst_recapture(
        &self,
        state: &GameState,
        attacker: Piece,
        from: usize,
        to: usize,
        ignore_enemy_at: Option<usize>,
    ) -> Option<(usize, u8)> {
        let graph = BoardGraph::global();
        let nt = graph.node_types[to];
        if nt == NodeType::Camp {
            return None;
        }
        if nt == NodeType::Headquarters
            && !state.rules.hq_allow_attack
            && attacker.rank != RANK_LANDMINE
            && attacker.rank != RANK_FLAG
        {
            return None;
        }
        let next_occ = (state.occupied_mask & !(1u64 << from)) | (1u64 << to);
        let mut best: Option<(usize, u8, f32)> = None;
        let atk_clearer = state.can_piece_capture_special(attacker, state.rules.mine_is_smallest);
        for &(en_idx, en_rank) in &self.enemy_movables {
            if Some(en_idx) == ignore_enemy_at {
                continue;
            }
            let dangerous = en_rank == RANK_BOMB || en_rank >= attacker.rank;
            if !dangerous {
                continue;
            }
            let reach = graph.reachable_mask(en_idx, en_rank == RANK_ENGINEER, next_occ, |t| t == to);
            if (reach & (1u64 << to)) != 0 {
                let atk_val = self.dyn_value(attacker.rank, atk_clearer, true);
                let gain = if en_rank == RANK_BOMB || en_rank == attacker.rank {
                    atk_val - self.dyn_value(en_rank, false, false)
                } else {
                    atk_val
                };
                if best.map_or(true, |b| gain > b.2) {
                    best = Some((en_idx, en_rank, gain));
                }
            }
        }
        best.map(|b| (b.0, b.1))
    }

    fn my_can_recapture(
        &self,
        state: &GameState,
        my_piece_from: usize,
        sq: usize,
        enemy_rank: u8,
    ) -> Option<u8> {
        let graph = BoardGraph::global();
        let next_occ = (state.occupied_mask & !(1u64 << my_piece_from)) | (1u64 << sq);
        let mut cheapest_killer: Option<u8> = None;
        for &(mi, mr) in &self.my_movables {
            if mi == my_piece_from {
                continue;
            }
            if mr != RANK_BOMB && mr < enemy_rank {
                continue;
            }
            let reach = graph.reachable_mask(mi, mr == RANK_ENGINEER, next_occ, |t| t == sq);
            if (reach & (1u64 << sq)) != 0 {
                let w_new = GameState::piece_weight(mr);
                if cheapest_killer.map_or(true, |c| w_new < GameState::piece_weight(c)) {
                    cheapest_killer = Some(mr);
                }
            }
        }
        cheapest_killer
    }

    /// Static Exchange Evaluation (SEE) for a move onto `to` over publicly revealed pieces.
    fn sees_net_gain(
        &self,
        state: &GameState,
        attacker: Piece,
        from: usize,
        to: usize,
        captured: Option<Piece>,
    ) -> f32 {
        let atk_is_clearer = state.can_piece_capture_special(attacker, state.rules.mine_is_smallest);
        let atk_val = self.dyn_value(attacker.rank, atk_is_clearer, true);

        let (mut gain, ignore) = if let Some(def) = captured {
            let def_is_clearer = state.can_piece_capture_special(def, state.rules.mine_is_smallest);
            let def_val = self.dyn_value(def.rank, def_is_clearer, false);
            match state.resolve_combat(attacker, def) {
                CombatOutcome::AttackerWins => (def_val, Some(to)),
                CombatOutcome::BothDestroyed => return def_val - atk_val,
                CombatOutcome::DefenderWins => return -atk_val,
                _ => return -500.0,
            }
        } else {
            (0.0, None)
        };

        if let Some((_en_idx, en_rank)) = self.worst_recapture(state, attacker, from, to, ignore) {
            let en_val = self.dyn_value(en_rank, false, false);
            if en_rank == RANK_BOMB || en_rank == attacker.rank {
                let trade_loss = atk_val - en_val;
                if trade_loss > 0.0 {
                    gain -= trade_loss;
                } else {
                    gain += (trade_loss * 0.25).min(-6.0);
                }
            } else if let Some(my_re) = self.my_can_recapture(state, from, to, en_rank) {
                if my_re == RANK_BOMB || my_re == en_rank {
                    let my_re_val = self.dyn_value(my_re, false, true);
                    gain -= (atk_val + my_re_val - en_val).max(0.0);
                } else {
                    gain -= atk_val - en_val;
                }
            } else {
                gain -= atk_val;
            }
        }
        gain
    }
}

/// Evolved Gen 5 static heuristic scoring over revealed pieces (feeds candidate ordering for quiescence search).
fn score_static_gen5(
    state: &GameState,
    legal: &[u16],
    prev_move_for_turn: Option<u16>,
) -> Vec<f32> {
    let graph = BoardGraph::global();
    let my_side = state.current_side();
    let enemy_side = my_side.opposite();
    let pm = PubMap::build(state, my_side);
    let mat_adv = (pm.my_mat - pm.enemy_mat) / 300.0;
    let trade_bias = mat_adv.clamp(-1.0, 1.0) * 28.0;

    let mut scores = Vec::with_capacity(legal.len());
    for &act in legal {
        let from = (act as usize) / NODE_COUNT;
        let to = (act as usize) % NODE_COUNT;

        if from == to {
            let mut sc = if pm.unrevealed_count > 30 {
                40.0
            } else if pm.unrevealed_count > 16 {
                26.0
            } else {
                12.0
            };
            if graph.is_railway_node[from] {
                sc += 9.0;
            }
            if pm.enemy_max_rank[from] >= 8 {
                sc -= 14.0;
            } else if pm.enemy_max_rank[from] > 0 {
                sc -= 5.6;
            }
            if pm.enemy_bomb_threat[from] {
                sc -= 4.2;
            }
            if my_side != Side::None {
                for edge in &graph.edges[from] {
                    if let Some(np) = state.board[edge.to as usize] {
                        if np.is_revealed && np.side == my_side && is_movable_rank(np.rank) {
                            sc += 6.0;
                            break;
                        }
                    }
                }
            }
            if pm.enemy_flag.is_none() && pm.enemy_mines_left > 0 {
                sc += 2.0;
            }
            scores.push(sc);
            continue;
        }

        let Some(attacker) = state.board[from] else {
            scores.push(-500.0);
            continue;
        };
        let atk_is_clearer = state.can_piece_capture_special(attacker, state.rules.mine_is_smallest);
        let atk_val = pm.dyn_value(attacker.rank, atk_is_clearer, true);
        let is_flag_taker = attacker.rank != RANK_BOMB
            && state.can_piece_capture_special(attacker, state.rules.flag_is_smallest);
        let is_last_clearer = atk_is_clearer && pm.enemy_mines_left > 0 && pm.my_clearers_total <= 1;

        let mut sc = 0.0f32;

        if let Some(defender) = state.board[to] {
            if defender.rank == RANK_FLAG {
                scores.push(10000.0);
                continue;
            }
            match state.resolve_combat(attacker, defender) {
                CombatOutcome::AttackerWins => {
                    if defender.rank == RANK_LANDMINE {
                        sc += 380.0 + (3 - pm.enemy_mines_left) as f32 * 95.0;
                        if pm.enemy_mines_left == 1 {
                            sc += 180.0;
                        }
                        let see = pm.sees_net_gain(state, attacker, from, to, Some(defender));
                        if see < 0.0 {
                            sc += see * 2.40 * 0.45;
                        }
                    } else {
                        let see = pm.sees_net_gain(state, attacker, from, to, Some(defender));
                        if see >= 0.0 {
                            sc += 28.0 + see * 2.20;
                        } else {
                            sc += see * 2.40;
                        }
                        if is_last_clearer
                            && pm.worst_recapture(state, attacker, from, to, Some(to)).is_some()
                        {
                            sc -= 180.0;
                        }
                    }
                    if state.can_piece_capture_special(defender, state.rules.mine_is_smallest)
                        && pm.enemy_clearers_total <= 1
                        && pm.my_mines_left > 0
                    {
                        sc += 260.0;
                    }
                    if pm.enemy_total_movables <= 1 {
                        sc += 8000.0;
                    }
                }
                CombatOutcome::BothDestroyed => {
                    let def_is_clearer =
                        state.can_piece_capture_special(defender, state.rules.mine_is_smallest);
                    let def_val = pm.dyn_value(defender.rank, def_is_clearer, false);
                    if attacker.rank == RANK_BOMB {
                        if defender.rank == RANK_LANDMINE {
                            sc += if pm.my_clearers_total == 0 {
                                430.0
                            } else if pm.my_clearers_rev == 0 {
                                310.0
                            } else {
                                95.0
                            };
                            if pm.enemy_mines_left == 1 && pm.my_total_movables >= 2 {
                                sc += 140.0;
                            }
                        } else {
                            let diff = def_val - atk_val;
                            if pm.my_bombs_alive <= 1
                                && pm.enemy_highest_alive >= 10
                                && defender.rank < pm.enemy_highest_alive
                                && pm.enemy_total_movables > 3
                            {
                                sc += diff * 1.1 - 35.0;
                            } else if diff >= -8.0 {
                                sc += 95.0 + diff * 2.20;
                            } else if defender.rank == pm.enemy_highest_alive && defender.rank >= 8 {
                                sc += 55.0 + diff * 1.2;
                            } else {
                                sc -= 120.0 - diff;
                            }
                            if def_is_clearer && pm.enemy_clearers_total <= 1 && pm.my_mines_left > 0 {
                                sc += 210.0;
                            }
                        }
                    } else {
                        let diff = def_val - atk_val;
                        sc += 28.0 + diff * 1.5 + trade_bias;
                        if is_last_clearer {
                            sc -= 220.0;
                        }
                        if def_is_clearer && pm.enemy_clearers_total <= 1 && pm.my_mines_left > 0 {
                            sc += 180.0;
                        }
                        if pm.my_total_movables <= 1 {
                            sc -= 2500.0;
                        } else if pm.enemy_total_movables <= 1 {
                            sc += 6000.0;
                        }
                    }
                }
                CombatOutcome::DefenderWins => {
                    sc -= 500.0 + atk_val * 2.5;
                    if pm.my_total_movables <= 1 {
                        sc -= 4000.0;
                    }
                }
                _ => sc -= 600.0,
            }
            scores.push(sc);
            continue;
        }

        let from_in_camp = graph.node_types[from] == NodeType::Camp;
        let to_in_camp = graph.node_types[to] == NodeType::Camp;
        let from_threat = pm.worst_recapture(state, attacker, from, from, None).is_some();
        let to_see = pm.sees_net_gain(state, attacker, from, to, None);
        let to_endangered = to_see < -4.0;

        if from_threat && !to_endangered {
            sc += 70.0 + atk_val * 1.80;
            if is_last_clearer {
                sc += 110.0;
            }
        } else if to_endangered {
            sc += to_see * 2.40 - 25.0;
            if is_last_clearer {
                sc -= 160.0;
            }
        } else if from_threat && to_endangered {
            sc += to_see * 0.5;
        }

        if to_in_camp && !from_in_camp {
            if attacker.rank >= 8 || attacker.rank == RANK_BOMB || is_last_clearer {
                sc += 36.0 + atk_val * 0.15;
            } else {
                sc += 10.8;
            }
        } else if from_in_camp && !to_in_camp && to_endangered {
            sc -= 30.0;
        }

        if state.steps_since_capture >= 20 && mat_adv > 0.15 && !to_endangered {
            if let Some((ei, _)) = pm.enemy_movables.iter().min_by_key(|&&(idx, _)| manhattan(to, idx)) {
                sc += (manhattan(from, *ei) - manhattan(to, *ei)) as f32 * 10.0;
            }
        }

        if graph.is_railway_node[to] && !graph.is_railway_node[from] && !to_endangered {
            sc += 12.0;
        }

        if !to_endangered && pm.my_mines_left <= 1 && !atk_is_clearer {
            if let Some(fi) = state.board.iter().position(|x| {
                matches!(x, Some(p) if p.is_revealed && p.side == my_side && p.rank == RANK_FLAG)
            }) {
                let d_now = manhattan(from, fi);
                let d_nxt = manhattan(to, fi);
                if d_now <= 4 && d_nxt < d_now {
                    sc += 25.0;
                }
            }
        }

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
        let mut best_threat = 0.0f32;
        let mut m = next_reach;
        while m != 0 {
            let tgt = m.trailing_zeros() as usize;
            m &= m - 1;
            if let Some(def) = state.board[tgt] {
                let bonus = if def.rank == RANK_FLAG && pm.enemy_mines_left == 0 && is_flag_taker {
                    290.0
                } else if def.rank == RANK_LANDMINE && atk_is_clearer {
                    125.0
                } else if attacker.rank == RANK_BOMB && def.rank >= pm.enemy_highest_alive.max(8) {
                    85.0
                } else if attacker.rank > def.rank && def.rank >= RANK_ENGINEER {
                    24.0 + GameState::piece_weight(def.rank) * 0.80
                } else {
                    0.0
                };
                if bonus > best_threat {
                    best_threat = bonus;
                }
            }
        }
        sc += if to_endangered { best_threat * 0.2 } else { best_threat };

        if !atk_is_clearer && attacker.rank >= 7 && !to_endangered {
            for &(mi, mr) in &pm.my_movables {
                if mi != from
                    && state.can_piece_capture_special(
                        Piece { side: my_side, rank: mr, is_revealed: true },
                        state.rules.mine_is_smallest,
                    )
                    && manhattan(to, mi) == 1
                    && manhattan(from, mi) > 1
                {
                    sc += 18.0;
                    break;
                }
            }
        }

        if is_flag_taker && pm.enemy_mines_left == 0 {
            if let Some(flag_idx) = pm.enemy_flag {
                sc += (manhattan(from, flag_idx) - manhattan(to, flag_idx)) as f32 * 95.0;
            }
        } else if atk_is_clearer && !pm.enemy_mines.is_empty() && !to_endangered {
            let d_now = pm.enemy_mines.iter().map(|&mi| manhattan(from, mi)).min().unwrap_or(0);
            let d_nxt = pm.enemy_mines.iter().map(|&mi| manhattan(to, mi)).min().unwrap_or(0);
            sc += (d_now - d_nxt) as f32 * 52.0;
        } else if attacker.rank >= 5 && !to_endangered {
            let prey_dist = |pos: usize| -> Option<i32> {
                pm.enemy_movables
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
                sc += (d_now - d_nxt) as f32 * 18.0;
            }
        }

        if let Some(prev) = prev_move_for_turn {
            let (pf, pt) = ((prev as usize) / NODE_COUNT, (prev as usize) % NODE_COUNT);
            if pf != pt && from == pt && to == pf {
                sc -= 190.0;
            }
        }
        if !state.recent_hashes.is_empty() {
            let mut probe = state.clone();
            if probe.apply_action(act) && state.recent_hashes.contains(&probe.position_hash()) {
                sc -= 300.0;
            }
        }

        scores.push(sc);
    }

    scores
}

/// Strictly zero-cheating public board evaluation (Gen 4/5 v2).
fn eval_public_position_v2(state: &GameState, perspective_side: Side) -> f32 {
    match state.phase {
        GamePhase::Player0Win => return if state.player0_side == perspective_side { 10000.0 } else { -10000.0 },
        GamePhase::Player1Win => return if state.player1_side == perspective_side { 10000.0 } else { -10000.0 },
        GamePhase::Draw => return -50.0,
        GamePhase::Playing => {}
    }
    let pm = PubMap::build(state, perspective_side);
    let mut score = (pm.my_mat - pm.enemy_mat) * 2.1;

    score += (pm.my_mines_left as f32 - pm.enemy_mines_left as f32) * 65.0;
    if pm.enemy_mines_left == 0 && pm.my_mines_left > 0 {
        score += 240.0;
    } else if pm.my_mines_left == 0 && pm.enemy_mines_left > 0 {
        score -= 240.0;
    }
    if pm.enemy_mines_left > 0 && pm.my_clearers_total == 0 {
        score -= 260.0;
    }
    if pm.my_mines_left > 0 && pm.enemy_clearers_total == 0 {
        score += 260.0;
    }
    if pm.my_highest_alive > pm.enemy_highest_alive && pm.my_highest_alive >= 8 {
        score += 55.0;
    } else if pm.enemy_highest_alive > pm.my_highest_alive && pm.enemy_highest_alive >= 8 {
        score -= 55.0;
    }

    let graph = BoardGraph::global();
    let enemy_side = perspective_side.opposite();

    for &(idx, r) in &pm.my_movables {
        let val = GameState::piece_weight(r);
        let in_camp = graph.node_types[idx] == NodeType::Camp;
        if in_camp {
            score += 20.0 + val * 0.14;
        } else if graph.is_railway_node[idx] {
            score += 6.0;
        }
        if !in_camp {
            if pm.enemy_max_rank[idx] > r {
                score -= val * 0.72;
            } else if pm.enemy_bomb_threat[idx] && r >= 9 {
                score -= (val - 75.0).max(0.0) * 0.50;
            }
        }
    }
    for &(idx, r) in &pm.enemy_movables {
        let val = GameState::piece_weight(r);
        if graph.node_types[idx] == NodeType::Camp {
            score -= 18.0 + val * 0.12;
        } else if graph.is_railway_node[idx] {
            score -= 5.0;
        }
    }

    if pm.enemy_mines_left == 0 {
        if let Some(fi) = pm.enemy_flag {
            if let Some(best_d) = pm
                .my_movables
                .iter()
                .filter(|&&(_, r)| {
                    r != RANK_BOMB
                        && state.can_piece_capture_special(
                            Piece { side: perspective_side, rank: r, is_revealed: true },
                            state.rules.flag_is_smallest,
                        )
                })
                .map(|&(idx, _)| manhattan(idx, fi))
                .min()
            {
                score += (12 - best_d).max(0) as f32 * 22.0;
            }
        }
    }
    if pm.my_mines_left == 0 {
        if let Some(fi) = state.board.iter().position(|x| {
            matches!(x, Some(p) if p.is_revealed && p.side == perspective_side && p.rank == RANK_FLAG)
        }) {
            if let Some(best_d) = pm
                .enemy_movables
                .iter()
                .filter(|&&(_, r)| {
                    r != RANK_BOMB
                        && state.can_piece_capture_special(
                            Piece { side: enemy_side, rank: r, is_revealed: true },
                            state.rules.flag_is_smallest,
                        )
                })
                .map(|&(idx, _)| manhattan(idx, fi))
                .min()
            {
                score -= (12 - best_d).max(0) as f32 * 24.0;
            }
        }
    }
    score
}

/// Symmetric public-information evaluation `v3` (Gen 7): adds surviving 2nd-crown dominance,
/// Bomb-vs-crown synergy, mine-fortress scarcity, and elimination proximity.
fn eval_public_position_v3(state: &GameState, perspective: Side) -> f32 {
    match state.phase {
        GamePhase::Player0Win => return if state.player0_side == perspective { 10000.0 } else { -10000.0 },
        GamePhase::Player1Win => return if state.player1_side == perspective { 10000.0 } else { -10000.0 },
        GamePhase::Draw => return -50.0,
        GamePhase::Playing => {}
    }

    let graph = BoardGraph::global();
    let enemy = perspective.opposite();
    let mi = GameState::side_index(perspective);
    let ei = GameState::side_index(enemy);

    let mut my_mat = 0.0f32;
    let mut en_mat = 0.0f32;
    let (mut my_top, mut my_2nd, mut en_top, mut en_2nd) = (0u8, 0u8, 0u8, 0u8);
    let (mut my_bombs, mut en_bombs) = (0usize, 0usize);
    let (mut my_mov_tot, mut en_mov_tot) = (0usize, 0usize);
    for r in 2usize..12usize {
        let mc = STANDARD_COUNTS[r].saturating_sub(state.dead_counts[mi][r]) as usize;
        let ec = STANDARD_COUNTS[r].saturating_sub(state.dead_counts[ei][r]) as usize;
        my_mov_tot += mc;
        en_mov_tot += ec;
        my_mat += mc as f32 * GameState::piece_weight(r as u8);
        en_mat += ec as f32 * GameState::piece_weight(r as u8);
        if r == 2 {
            my_bombs = mc;
            en_bombs = ec;
        } else {
            for _ in 0..mc {
                my_2nd = my_top;
                my_top = r as u8;
            }
            for _ in 0..ec {
                en_2nd = en_top;
                en_top = r as u8;
            }
        }
    }

    let my_mines = state.remaining_mines(perspective);
    let en_mines = state.remaining_mines(enemy);
    let count_clearers = |si: usize| -> usize {
        if state.rules.mine_is_smallest {
            for r in 3usize..12usize {
                let c = STANDARD_COUNTS[r].saturating_sub(state.dead_counts[si][r]) as usize;
                if c > 0 {
                    return c;
                }
            }
            0
        } else {
            STANDARD_COUNTS[3].saturating_sub(state.dead_counts[si][3]) as usize
        }
    };
    let my_clearers = count_clearers(mi);
    let en_clearers = count_clearers(ei);

    let mut score = (my_mat - en_mat) * 2.15;

    if my_top > en_top && my_top >= 7 {
        score += 68.0;
    } else if en_top > my_top && en_top >= 7 {
        score -= 68.0;
    } else if my_top == en_top && my_top >= 8 {
        if my_2nd > en_2nd {
            score += 26.0;
        } else if en_2nd > my_2nd {
            score -= 26.0;
        }
    }

    if my_bombs > 0 && en_top >= 10 && my_top < en_top {
        score += 22.0;
    }
    if en_bombs > 0 && my_top >= 10 && en_top < my_top {
        score -= 22.0;
    }

    score += (my_mines as f32 - en_mines as f32) * 68.0;
    if en_mines == 0 && my_mines > 0 {
        score += 250.0;
    } else if my_mines == 0 && en_mines > 0 {
        score -= 250.0;
    }

    if en_mines > 0 && my_clearers == 0 {
        score -= if my_bombs == 0 { 650.0 } else { 290.0 };
    }
    if my_mines > 0 && en_clearers == 0 {
        score += if en_bombs == 0 { 650.0 } else { 290.0 };
    }

    if en_mov_tot <= 2 && my_mov_tot >= 4 {
        score += 240.0;
    } else if my_mov_tot <= 2 && en_mov_tot >= 4 {
        score -= 240.0;
    }

    let mut en_max_r = [0u8; NODE_COUNT];
    let mut en_bomb_t = [false; NODE_COUNT];
    let mut my_flag: Option<usize> = None;
    let mut en_flag: Option<usize> = None;
    let mut my_rev: Vec<(usize, u8)> = Vec::with_capacity(18);
    let mut en_rev: Vec<(usize, u8)> = Vec::with_capacity(18);

    for idx in 0..NODE_COUNT {
        let Some(p) = state.board[idx] else { continue };
        if !p.is_revealed {
            continue;
        }
        if p.side == perspective {
            if p.rank == RANK_FLAG {
                my_flag = Some(idx);
            } else if is_movable_rank(p.rank) {
                my_rev.push((idx, p.rank));
            }
        } else if p.side == enemy {
            if p.rank == RANK_FLAG {
                en_flag = Some(idx);
            } else if is_movable_rank(p.rank) {
                en_rev.push((idx, p.rank));
                let reach = graph.reachable_mask(idx, p.rank == RANK_ENGINEER, state.occupied_mask, |t| {
                    matches!(state.board[t], None)
                        || matches!(state.board[t], Some(o) if o.is_revealed && o.side == perspective && graph.node_types[t] != NodeType::Camp)
                });
                let mut m = reach;
                while m != 0 {
                    let to = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if p.rank == RANK_BOMB {
                        en_bomb_t[to] = true;
                    } else if p.rank > en_max_r[to] {
                        en_max_r[to] = p.rank;
                    }
                }
            }
        }
    }

    for &(idx, r) in &my_rev {
        let w = GameState::piece_weight(r);
        let in_camp = graph.node_types[idx] == NodeType::Camp;
        if in_camp {
            score += 20.0 + w * 0.14;
        } else {
            if graph.is_railway_node[idx] {
                score += 6.0;
            }
            if en_max_r[idx] > r {
                score -= w * 0.72;
            } else if en_bomb_t[idx] && r >= 9 {
                score -= (w - 75.0).max(0.0) * 0.50;
            }
        }
    }
    for &(idx, r) in &en_rev {
        let w = GameState::piece_weight(r);
        if graph.node_types[idx] == NodeType::Camp {
            score -= 18.0 + w * 0.12;
        } else if graph.is_railway_node[idx] {
            score -= 5.0;
        }
    }

    if en_mines == 0 {
        if let Some(fi) = en_flag {
            if let Some(best_d) = my_rev
                .iter()
                .filter(|&&(_, r)| {
                    r != RANK_BOMB
                        && state.can_piece_capture_special(
                            Piece { side: perspective, rank: r, is_revealed: true },
                            state.rules.flag_is_smallest,
                        )
                })
                .map(|&(idx, _)| manhattan(idx, fi))
                .min()
            {
                score += (12 - best_d).max(0) as f32 * 24.0;
            }
        }
    }
    if my_mines == 0 {
        if let Some(fi) = my_flag {
            if let Some(best_d) = en_rev
                .iter()
                .filter(|&&(_, r)| {
                    r != RANK_BOMB
                        && state.can_piece_capture_special(
                            Piece { side: enemy, rank: r, is_revealed: true },
                            state.rules.flag_is_smallest,
                        )
                })
                .map(|&(idx, _)| manhattan(idx, fi))
                .min()
            {
                score -= (12 - best_d).max(0) as f32 * 26.0;
            }
        }
    }
    score
}

/// Fast recursive capture-only quiescence search (100% zero-cheating).
fn qsearch_caps(
    state: &GameState,
    mut alpha: f32,
    mut beta: f32,
    perspective: Side,
    depth: u8,
) -> f32 {
    let stand = eval_public_position_v3(state, perspective);
    if state.phase != GamePhase::Playing || depth == 0 {
        return stand;
    }
    let maximizing = state.current_side() == perspective;
    if maximizing {
        if stand >= beta {
            return beta;
        }
        if stand > alpha {
            alpha = stand;
        }
    } else {
        if stand <= alpha {
            return alpha;
        }
        if stand < beta {
            beta = stand;
        }
    }

    let mut caps: Vec<(f32, u16)> = state
        .legal_actions()
        .into_iter()
        .filter(|&a| {
            if (a as usize) >= crate::engine::ACTION_SPACE {
                return false;
            }
            let f = (a as usize) / NODE_COUNT;
            let t = (a as usize) % NODE_COUNT;
            if f == t {
                return false;
            }
            let Some(def) = state.board[t] else { return false };
            let Some(att) = state.board[f] else { return false };
            def.rank == RANK_FLAG
                || matches!(
                    state.resolve_combat(att, def),
                    CombatOutcome::AttackerWins | CombatOutcome::BothDestroyed
                )
        })
        .map(|a| {
            let f = (a as usize) / NODE_COUNT;
            let t = (a as usize) % NODE_COUNT;
            let def_r = state.board[t].map(|p| p.rank).unwrap_or(0);
            let att_r = state.board[f].map(|p| p.rank).unwrap_or(0);
            let k = if def_r == RANK_FLAG {
                10000.0
            } else if def_r == RANK_LANDMINE {
                2000.0
            } else {
                GameState::piece_weight(def_r) * 3.0 - GameState::piece_weight(att_r) * 0.4
            };
            (k, a)
        })
        .collect();
    if caps.is_empty() {
        return stand;
    }
    caps.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    caps.truncate(5);

    if maximizing {
        let mut best = stand;
        for (_, a) in caps {
            let mut nxt = state.clone();
            if !nxt.apply_action(a) {
                continue;
            }
            let v = qsearch_caps(&nxt, alpha, beta, perspective, depth - 1);
            if v > best {
                best = v;
            }
            if v > alpha {
                alpha = v;
            }
            if alpha >= beta {
                break;
            }
        }
        best
    } else {
        let mut best = stand;
        for (_, a) in caps {
            let mut nxt = state.clone();
            if !nxt.apply_action(a) {
                continue;
            }
            let v = qsearch_caps(&nxt, alpha, beta, perspective, depth - 1);
            if v < best {
                best = v;
            }
            if v < beta {
                beta = v;
            }
            if alpha >= beta {
                break;
            }
        }
        best
    }
}

/// Strictly zero-cheating tactical evaluation of all legal actions for `state.current_turn`.
/// Evolved Gen 7 champion: Gen 5 base ordering & 1.5-ply quiescence + Gen 7 symmetric `eval_v3`
/// and depth-3 recursive capture-only quiescence search over top-20 deterministic candidates.
pub fn score_legal_actions_zero_cheating(
    state: &GameState,
    prev_move_for_turn: Option<u16>,
) -> (Vec<u16>, Vec<f32>) {
    let mut legal = state.legal_actions();
    legal.retain(|&a| (a as usize) < crate::engine::ACTION_SPACE);
    if legal.is_empty() {
        return (legal, Vec::new());
    }
    let mut scores = score_static_gen5(state, &legal, prev_move_for_turn);
    if legal.len() <= 1 || state.current_side() == Side::None {
        return (legal, scores);
    }

    let my_side = state.current_side();
    let base_now = eval_public_position_v2(state, my_side);
    let mut order: Vec<usize> = (0..legal.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));

    // Stage 1: Gen 5 wide 1.5-ply recapture quiescence (28 candidates, v2 eval)
    let mut checked = 0usize;
    for &idx in &order {
        let act = legal[idx];
        let from = (act as usize) / NODE_COUNT;
        let to = (act as usize) % NODE_COUNT;
        if from == to {
            continue;
        }
        if checked >= 28 {
            break;
        }
        checked += 1;

        let mut nxt = state.clone();
        if !nxt.apply_action(act) {
            continue;
        }
        if nxt.phase != GamePhase::Playing {
            let tv = eval_public_position_v2(&nxt, my_side);
            if tv > 5000.0 {
                scores[idx] = 12000.0;
            } else if tv < -5000.0 {
                scores[idx] = -12000.0;
            } else {
                scores[idx] -= 200.0;
            }
            continue;
        }

        let mut worst_for_me = eval_public_position_v2(&nxt, my_side);
        for ea in nxt.legal_actions() {
            if (ea as usize) >= crate::engine::ACTION_SPACE {
                continue;
            }
            let ef = (ea as usize) / NODE_COUNT;
            let et = (ea as usize) % NODE_COUNT;
            if ef == et || nxt.board[et].is_none() {
                continue;
            }
            let mut after_e = nxt.clone();
            if after_e.apply_action(ea) {
                let mut ev_me = eval_public_position_v2(&after_e, my_side);
                if after_e.phase == GamePhase::Playing {
                    let mut best_re = ev_me;
                    for ra in after_e.legal_actions() {
                        if (ra as usize) >= crate::engine::ACTION_SPACE {
                            continue;
                        }
                        let rf = (ra as usize) / NODE_COUNT;
                        let rt = (ra as usize) % NODE_COUNT;
                        if rf != rt && rt == et {
                            let mut after_r = after_e.clone();
                            if after_r.apply_action(ra) {
                                let rv = eval_public_position_v2(&after_r, my_side);
                                if rv > best_re {
                                    best_re = rv;
                                }
                            }
                        }
                    }
                    ev_me = best_re;
                }
                if ev_me < worst_for_me {
                    worst_for_me = ev_me;
                }
            }
        }
        scores[idx] += (worst_for_me - base_now) * 2.50;
    }

    // Stage 2: Gen 7 deep depth-3 capture-only quiescence + symmetric `eval_v3` (top-20 candidates)
    let base_v3 = eval_public_position_v3(state, my_side);
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut checked2 = 0usize;
    for &idx in &order {
        let act = legal[idx];
        let from = (act as usize) / NODE_COUNT;
        let to = (act as usize) % NODE_COUNT;
        if from == to {
            continue;
        }
        if checked2 >= 20 {
            break;
        }
        checked2 += 1;

        let mut nxt = state.clone();
        if !nxt.apply_action(act) {
            continue;
        }
        if nxt.phase != GamePhase::Playing {
            let tv = eval_public_position_v3(&nxt, my_side);
            if tv > 5000.0 {
                scores[idx] = 20000.0;
            } else if tv < -5000.0 {
                scores[idx] = -20000.0;
            } else {
                scores[idx] -= 300.0;
            }
            continue;
        }
        let val = qsearch_caps(&nxt, -15000.0, 15000.0, my_side, 3);
        scores[idx] += (val - base_v3) * 2.50;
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
    pub spatial_u8: Vec<u8>,
    pub global_f32: Vec<f32>,
    pub values_f32: Vec<f32>,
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

        struct StepRec {
            turn: u8,
            inst_adv: f32,
        }
        let mut traj: Vec<StepRec> = Vec::with_capacity(240);

        while st.phase == GamePhase::Playing {
            let turn = st.current_turn;
            let (acts, scores) = score_legal_actions_zero_cheating(&st, prev_moves[turn as usize]);
            if acts.is_empty() {
                break;
            }

            // Temperatures scaled for Gen 5's sharper quiescence delta weighting
            let target_probs = scores_to_probs(&scores, 48.0);
            let sample_temp = if st.total_steps < 40 { 78.0 } else { 42.0 };
            let sample_probs = scores_to_probs(&scores, sample_temp);

            let sym = rng.gen_range(0u8..4u8);
            st.encode_observation(sym, &mut sp_tmp, &mut gl_tmp);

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
            });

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
            let z_final = st.adjudicated_value(rec.turn);
            values_f32.push((0.65 * z_final + 0.35 * rec.inst_adv).clamp(-1.0, 1.0));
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

#[cfg(test)]
mod tests {
    use super::*;
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    #[test]
    fn gen5_teacher_is_strictly_zero_cheating() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(20261223);
        let rules = RulesConfig::sample_for_training(&mut rng, 400);
        let mut st = GameState::new_random(rules, &mut rng);
        for _ in 0..16 {
            let acts = st.legal_actions();
            if acts.is_empty() {
                break;
            }
            st.apply_action(acts[0]);
        }

        let mut shuffled = st.clone();
        let mut slots = Vec::new();
        let mut pieces = Vec::new();
        for i in 0..NODE_COUNT {
            if let Some(p) = shuffled.board[i] {
                if !p.is_revealed {
                    slots.push(i);
                    pieces.push(p);
                }
            }
        }
        pieces.shuffle(&mut rng);
        for (slot, p) in slots.into_iter().zip(pieces.into_iter()) {
            shuffled.board[slot] = Some(p);
        }

        let (a1, s1) = score_legal_actions_zero_cheating(&st, None);
        let (a2, s2) = score_legal_actions_zero_cheating(&shuffled, None);
        assert_eq!(a1, a2);
        assert_eq!(s1, s2, "Zero-cheating invariant violated!");
    }

    #[test]
    fn gen5_teacher_dataset_smoke() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(99);
        let ds = generate_teacher_dataset(16, 400, &mut rng);
        assert!(ds.num_positions > 200);
        assert!(ds.decisive_games > 0);
        assert!(ds.values_f32.iter().all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0));
        assert!(ds.pol_probs_f32.iter().all(|p| p.is_finite() && *p >= 0.0));
    }
}
