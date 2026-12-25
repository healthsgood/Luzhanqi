use rand::seq::SliceRandom;
use rand::Rng;

use crate::graph::{BoardGraph, NodeType, COLS, NODE_COUNT, ROWS};

pub const ACTION_SPACE: usize = NODE_COUNT * NODE_COUNT; // 3600 (from * 60 + to; from == to => Flip)
pub const ACTION_OFFER_DRAW: u16 = ACTION_SPACE as u16; // 3600
pub const ACTION_ACCEPT_DRAW: u16 = (ACTION_SPACE + 1) as u16; // 3601
pub const ACTION_DECLINE_DRAW: u16 = (ACTION_SPACE + 2) as u16; // 3602
pub const ACTION_SPACE_V4: usize = ACTION_SPACE + 3; // 3603
pub const SPATIAL_CHANNELS: usize = 34;
pub const GLOBAL_FEATURES: usize = 32;
pub const GLOBAL_FEATURES_V4: usize = 35;
pub const DRAW_OFFER_MIN_STEPS: u16 = 20;
pub const DRAW_COOLDOWN_STEPS: u8 = 16;

pub const STANDARD_COUNTS: [u8; 12] = [
    1, // Flag = 0
    3, // Landmine = 1
    2, // Bomb = 2
    3, // Engineer = 3
    3, // Platoon = 4
    3, // Company = 5
    2, // Battalion = 6
    2, // Regiment = 7
    2, // Brigade = 8
    2, // Division = 9
    1, // Corps = 10
    1, // Commander = 11
];

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Side {
    None = 0,
    Red = 1,
    Blue = 2,
}

impl Side {
    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            Side::Red => Side::Blue,
            Side::Blue => Side::Red,
            Side::None => Side::None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GamePhase {
    Playing = 0,
    Player0Win = 1,
    Player1Win = 2,
    Draw = 3,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DrawCause {
    None = 0,
    Repetition = 1,
    NoCaptureLimit = 2,
    MaxTotalSteps = 3,
    MutualElimination = 4,
    MutualAgreement = 5,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WinCause {
    None = 0,
    FlagCaptured = 1,
    AllMovableEliminated = 2,
    StalemateNoMoves = 3,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CombatOutcome {
    None = 0,
    AttackerWins = 1,
    DefenderWins = 2,
    BothDestroyed = 3,
    Illegal = 4,
}

pub const RANK_FLAG: u8 = 0;
pub const RANK_LANDMINE: u8 = 1;
pub const RANK_BOMB: u8 = 2;
pub const RANK_ENGINEER: u8 = 3;

#[inline]
pub const fn is_movable_rank(rank: u8) -> bool {
    rank != RANK_FLAG && rank != RANK_LANDMINE
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    pub side: Side,
    pub rank: u8,
    pub is_revealed: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RulesConfig {
    /// false = EngineerOnly, true = SmallestMovable
    pub mine_is_smallest: bool,
    /// false = EngineerOnly, true = SmallestMovable
    pub flag_is_smallest: bool,
    /// false = ProtectedExceptMineAndFlag, true = AllowAttack
    pub hq_allow_attack: bool,
    /// false = Unlimited (uses max_total_steps), true = 70-step no-capture draw
    pub draw_70_enabled: bool,
    pub max_total_steps: u16,
    /// Optional training cutoff for consecutive non-capture steps (0 = disabled; e.g. 90 in training prevents 360-step idle loops)
    pub max_no_capture_steps: u16,
    /// Enable true native bidirectional mutual draw actions (3600=Offer, 3601=Accept, 3602=Decline).
    /// Defaults to false so legacy v3 checkpoints stay 100% bit-identical.
    pub mutual_draw_enabled: bool,
}

impl Default for RulesConfig {
    fn default() -> Self {
        Self {
            mine_is_smallest: true,
            flag_is_smallest: true,
            hq_allow_attack: false,
            draw_70_enabled: false,
            max_total_steps: 400,
            max_no_capture_steps: 0,
            mutual_draw_enabled: false,
        }
    }
}

impl RulesConfig {
    /// Sample weighted rules for multi-rule training:
    /// 45% default main rules, 55% uniform coverage across all 16 combinations.
    pub fn sample_for_training<R: Rng>(rng: &mut R, max_total_steps: u16) -> Self {
        if rng.gen_bool(0.45) {
            Self {
                mine_is_smallest: true,
                flag_is_smallest: true,
                hq_allow_attack: false,
                draw_70_enabled: false,
                max_total_steps,
                max_no_capture_steps: 90,
                mutual_draw_enabled: false,
            }
        } else {
            let draw_70 = rng.gen_bool(0.5);
            Self {
                mine_is_smallest: rng.gen_bool(0.5),
                flag_is_smallest: rng.gen_bool(0.5),
                hq_allow_attack: rng.gen_bool(0.5),
                draw_70_enabled: draw_70,
                max_total_steps,
                max_no_capture_steps: if draw_70 { 70 } else { 90 },
                mutual_draw_enabled: false,
            }
        }
    }

    pub fn sample_for_training_v4<R: Rng>(rng: &mut R, max_total_steps: u16) -> Self {
        let mut r = Self::sample_for_training(rng, max_total_steps);
        r.mutual_draw_enabled = true;
        r
    }
}

#[derive(Clone, Debug)]
pub struct GameState {
    pub rules: RulesConfig,
    pub board: [Option<Piece>; NODE_COUNT],
    pub occupied_mask: u64,
    /// Current turn player slot: 0 or 1
    pub current_turn: u8,
    pub player0_side: Side,
    pub player1_side: Side,
    pub phase: GamePhase,
    pub win_cause: WinCause,
    pub draw_cause: DrawCause,
    /// Player slot (0 or 1) who played the move that triggered a repetition draw (255 = N/A)
    pub draw_initiator: u8,
    pub total_steps: u16,
    pub steps_since_capture: u16,
    pub last_to_node: Option<u8>,
    /// Publicly observable dead piece counts: [side_idx (0=Red, 1=Blue)][rank 0..12]
    pub dead_counts: [[u8; 12]; 2],
    /// Recent quiet-position hashes since last capture/flip for fast 3-fold repetition detection
    pub recent_hashes: Vec<u64>,
    /// Player slot (0 or 1) with an active unanswered draw offer, if any.
    pub pending_draw_from: Option<u8>,
    /// Board plies remaining before another draw offer is allowed after a decline.
    pub draw_cooldown: u8,
}

impl GameState {
    pub fn new_random<R: Rng>(rules: RulesConfig, rng: &mut R) -> Self {
        let graph = BoardGraph::global();
        let mut pieces = Vec::with_capacity(50);
        for side in [Side::Red, Side::Blue] {
            for (rank, &count) in STANDARD_COUNTS.iter().enumerate() {
                for _ in 0..count {
                    pieces.push(Piece {
                        side,
                        rank: rank as u8,
                        is_revealed: false,
                    });
                }
            }
        }

        let mut slots = Vec::with_capacity(50);
        for idx in 0..NODE_COUNT {
            if graph.node_types[idx] != NodeType::Camp {
                slots.push(idx);
            }
        }
        slots.shuffle(rng);

        let mut board = [None; NODE_COUNT];
        let mut occupied_mask = 0u64;
        for (i, p) in pieces.into_iter().enumerate() {
            let slot = slots[i];
            board[slot] = Some(p);
            occupied_mask |= 1u64 << slot;
        }

        Self {
            rules,
            board,
            occupied_mask,
            current_turn: 0,
            player0_side: Side::None,
            player1_side: Side::None,
            phase: GamePhase::Playing,
            win_cause: WinCause::None,
            draw_cause: DrawCause::None,
            draw_initiator: 255,
            total_steps: 0,
            steps_since_capture: 0,
            last_to_node: None,
            dead_counts: [[0; 12]; 2],
            recent_hashes: Vec::with_capacity(32),
            pending_draw_from: None,
            draw_cooldown: 0,
        }
    }

    #[inline]
    pub fn can_offer_draw(&self) -> bool {
        self.rules.mutual_draw_enabled
            && self.phase == GamePhase::Playing
            && self.pending_draw_from.is_none()
            && self.total_steps >= DRAW_OFFER_MIN_STEPS
            && self.draw_cooldown == 0
    }

    /// Fast deterministic hash of the public board state + current turn (for 3-fold repetition detection).
    #[inline]
    pub fn position_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325 ^ (self.current_turn as u64);
        for idx in 0..NODE_COUNT {
            let code: u64 = match self.board[idx] {
                None => 0,
                Some(p) if !p.is_revealed => 1,
                Some(p) => 2 + ((Self::side_index(p.side) as u64) << 4) + (p.rank as u64),
            };
            h ^= code.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(idx as u64);
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    #[inline]
    pub fn current_side(&self) -> Side {
        if self.current_turn == 0 {
            self.player0_side
        } else {
            self.player1_side
        }
    }

    #[inline]
    pub fn side_index(side: Side) -> usize {
        match side {
            Side::Red => 0,
            Side::Blue => 1,
            Side::None => 0,
        }
    }

    /// Count remaining alive mines for `side` (publicly deducible: 3 - dead_mines).
    #[inline]
    pub fn remaining_mines(&self, side: Side) -> u8 {
        if side == Side::None {
            return 0;
        }
        let s = Self::side_index(side);
        STANDARD_COUNTS[RANK_LANDMINE as usize].saturating_sub(self.dead_counts[s][RANK_LANDMINE as usize])
    }

    /// Smallest alive soldier rank (Engineer..Commander, excluding Bomb) for `side`.
    #[allow(dead_code)]
    pub fn smallest_alive_soldier_rank(&self, side: Side) -> Option<u8> {
        if side == Side::None {
            return None;
        }
        let s = Self::side_index(side);
        for rank in RANK_ENGINEER..12u8 {
            if STANDARD_COUNTS[rank as usize].saturating_sub(self.dead_counts[s][rank as usize]) > 0 {
                return Some(rank);
            }
        }
        None
    }

    #[inline]
    pub fn can_piece_capture_special(&self, p: Piece, is_smallest_rule: bool) -> bool {
        if !is_movable_rank(p.rank) || p.rank == RANK_BOMB {
            return false;
        }
        if !is_smallest_rule {
            return p.rank == RANK_ENGINEER;
        }
        self.smallest_alive_soldier_rank(p.side) == Some(p.rank)
    }

    #[inline]
    pub fn has_any_alive_movable(&self, side: Side) -> bool {
        if side == Side::None {
            return false;
        }
        let s = Self::side_index(side);
        for rank in 2u8..12u8 {
            if STANDARD_COUNTS[rank as usize].saturating_sub(self.dead_counts[s][rank as usize]) > 0 {
                return true;
            }
        }
        false
    }

    /// Strictly zero-cheating determinization of the PUBLIC board state:
    /// Computes the remaining hidden pool solely from `STANDARD_COUNTS - dead_counts - revealed_on_board`
    /// and randomly shuffles them into the unrevealed squares!
    /// NEVER reads the hidden piece identities in `self.board`!
    pub fn determinize_fair<R: Rng>(&self, rng: &mut R) -> Self {
        let mut revealed_counts = [[0u8; 12]; 2];
        let mut unrevealed_slots = Vec::with_capacity(50);

        for idx in 0..NODE_COUNT {
            if let Some(p) = self.board[idx] {
                if p.is_revealed {
                    revealed_counts[Self::side_index(p.side)][p.rank as usize] += 1;
                } else {
                    unrevealed_slots.push(idx);
                }
            }
        }

        let mut hidden_pool = Vec::with_capacity(unrevealed_slots.len());
        for (s_idx, side) in [(0usize, Side::Red), (1usize, Side::Blue)] {
            for (rank, &std_cnt) in STANDARD_COUNTS.iter().enumerate() {
                let known = self.dead_counts[s_idx][rank] + revealed_counts[s_idx][rank];
                let rem = std_cnt.saturating_sub(known);
                for _ in 0..rem {
                    hidden_pool.push(Piece {
                        side,
                        rank: rank as u8,
                        is_revealed: false,
                    });
                }
            }
        }
        hidden_pool.shuffle(rng);

        let mut cloned = self.clone();
        for (slot, piece) in unrevealed_slots.into_iter().zip(hidden_pool.into_iter()) {
            cloned.board[slot] = Some(piece);
        }
        cloned
    }

    pub fn resolve_combat(&self, attacker: Piece, defender: Piece) -> CombatOutcome {
        if !attacker.is_revealed || !defender.is_revealed || attacker.side == defender.side {
            return CombatOutcome::Illegal;
        }
        if !is_movable_rank(attacker.rank) {
            return CombatOutcome::Illegal;
        }
        if defender.rank == RANK_FLAG {
            if self.remaining_mines(defender.side) > 0 {
                return CombatOutcome::Illegal;
            }
            if attacker.rank == RANK_BOMB {
                return CombatOutcome::Illegal;
            }
            return if self.can_piece_capture_special(attacker, self.rules.flag_is_smallest) {
                CombatOutcome::AttackerWins
            } else {
                CombatOutcome::Illegal
            };
        }
        if attacker.rank == RANK_BOMB || defender.rank == RANK_BOMB {
            return CombatOutcome::BothDestroyed;
        }
        if defender.rank == RANK_LANDMINE {
            return if self.can_piece_capture_special(attacker, self.rules.mine_is_smallest) {
                CombatOutcome::AttackerWins
            } else {
                CombatOutcome::DefenderWins
            };
        }
        if attacker.rank > defender.rank {
            CombatOutcome::AttackerWins
        } else if attacker.rank < defender.rank {
            CombatOutcome::DefenderWins
        } else {
            CombatOutcome::BothDestroyed
        }
    }

    #[inline]
    fn can_attack_target(&self, attacker: Piece, target_idx: usize) -> bool {
        let graph = BoardGraph::global();
        match self.board[target_idx] {
            None => true,
            Some(defender) => {
                if !defender.is_revealed || defender.side == attacker.side {
                    return false;
                }
                let nt = graph.node_types[target_idx];
                if nt == NodeType::Camp {
                    return false;
                }
                if nt == NodeType::Headquarters
                    && !self.rules.hq_allow_attack
                    && defender.rank != RANK_LANDMINE
                    && defender.rank != RANK_FLAG
                {
                    return false;
                }
                if defender.rank == RANK_FLAG {
                    if self.remaining_mines(defender.side) > 0 {
                        return false;
                    }
                    if attacker.rank == RANK_BOMB {
                        return false;
                    }
                    if !self.can_piece_capture_special(attacker, self.rules.flag_is_smallest) {
                        return false;
                    }
                }
                true
            }
        }
    }

    pub fn legal_actions(&self) -> Vec<u16> {
        let mut actions = Vec::with_capacity(64);
        if self.phase != GamePhase::Playing {
            return actions;
        }
        if self.pending_draw_from.is_some() {
            actions.push(ACTION_ACCEPT_DRAW);
            actions.push(ACTION_DECLINE_DRAW);
            return actions;
        }
        let graph = BoardGraph::global();
        let actor_side = self.current_side();

        for from in 0..NODE_COUNT {
            let Some(p) = self.board[from] else {
                continue;
            };
            if !p.is_revealed {
                actions.push((from * NODE_COUNT + from) as u16);
                continue;
            }
            if actor_side == Side::None || p.side != actor_side || !is_movable_rank(p.rank) {
                continue;
            }
            let mask = graph.reachable_mask(
                from,
                p.rank == RANK_ENGINEER,
                self.occupied_mask,
                |to| self.can_attack_target(p, to),
            );
            let mut m = mask;
            while m != 0 {
                let to = m.trailing_zeros() as usize;
                m &= m - 1;
                actions.push((from * NODE_COUNT + to) as u16);
            }
        }
        if !actions.is_empty() && self.can_offer_draw() {
            actions.push(ACTION_OFFER_DRAW);
        }
        actions
    }

    /// Execute a legal action ID (`0..3599` board move/flip, or `3600..3602` mutual draw action).
    pub fn apply_action(&mut self, action_id: u16) -> bool {
        if self.phase != GamePhase::Playing {
            return false;
        }
        // Handle pending draw response turn (meta-action: does NOT advance step/cooldown counters).
        if let Some(offerer) = self.pending_draw_from {
            match action_id {
                ACTION_ACCEPT_DRAW => {
                    self.pending_draw_from = None;
                    self.phase = GamePhase::Draw;
                    self.draw_cause = DrawCause::MutualAgreement;
                    self.draw_initiator = offerer;
                    return true;
                }
                ACTION_DECLINE_DRAW => {
                    self.pending_draw_from = None;
                    self.draw_cooldown = DRAW_COOLDOWN_STEPS;
                    // Return control to the offerer so they make their actual board move.
                    self.current_turn = offerer;
                    return true;
                }
                _ => return false,
            }
        }
        if action_id == ACTION_OFFER_DRAW {
            if !self.can_offer_draw() {
                return false;
            }
            self.pending_draw_from = Some(self.current_turn);
            self.current_turn = 1 - self.current_turn;
            return true;
        }
        if (action_id as usize) >= ACTION_SPACE {
            return false;
        }
        let from = (action_id as usize) / NODE_COUNT;
        let to = (action_id as usize) % NODE_COUNT;

        if from == to {
            // Flip action
            let Some(mut p) = self.board[from] else {
                return false;
            };
            if p.is_revealed {
                return false;
            }
            p.is_revealed = true;
            self.board[from] = Some(p);

            if self.player0_side == Side::None {
                if self.current_turn == 0 {
                    self.player0_side = p.side;
                    self.player1_side = p.side.opposite();
                } else {
                    self.player1_side = p.side;
                    self.player0_side = p.side.opposite();
                }
            }
            self.total_steps += 1;
            self.steps_since_capture += 1;
            self.last_to_node = Some(from as u8);
            // Irreversible flip resets repetition history
            self.recent_hashes.clear();
        } else {
            // Move / capture action
            let actor_side = self.current_side();
            if actor_side == Side::None {
                return false;
            }
            let Some(attacker) = self.board[from] else {
                return false;
            };
            if !attacker.is_revealed || attacker.side != actor_side || !is_movable_rank(attacker.rank) {
                return false;
            }
            if !self.can_attack_target(attacker, to) {
                return false;
            }
            let graph = BoardGraph::global();
            let reach = graph.reachable_mask(
                from,
                attacker.rank == RANK_ENGINEER,
                self.occupied_mask,
                |t| t == to,
            );
            if (reach & (1u64 << to)) == 0 {
                return false;
            }

            match self.board[to] {
                None => {
                    self.total_steps += 1;
                    self.last_to_node = Some(to as u8);
                    self.board[from] = None;
                    self.board[to] = Some(attacker);
                    self.occupied_mask &= !(1u64 << from);
                    self.occupied_mask |= 1u64 << to;
                    self.steps_since_capture += 1;
                }
                Some(defender) => {
                    let outcome = self.resolve_combat(attacker, defender);
                    if outcome == CombatOutcome::Illegal {
                        return false;
                    }
                    self.total_steps += 1;
                    self.last_to_node = Some(to as u8);
                    self.steps_since_capture = 0;
                    // Irreversible capture resets repetition history
                    self.recent_hashes.clear();
                    match outcome {
                        CombatOutcome::AttackerWins => {
                            self.dead_counts[Self::side_index(defender.side)][defender.rank as usize] += 1;
                            self.board[from] = None;
                            self.board[to] = Some(attacker);
                            self.occupied_mask &= !(1u64 << from);
                            if defender.rank == RANK_FLAG {
                                self.phase = if self.current_turn == 0 {
                                    GamePhase::Player0Win
                                } else {
                                    GamePhase::Player1Win
                                };
                                self.win_cause = WinCause::FlagCaptured;
                            }
                        }
                        CombatOutcome::DefenderWins => {
                            self.dead_counts[Self::side_index(attacker.side)][attacker.rank as usize] += 1;
                            self.board[from] = None;
                            self.occupied_mask &= !(1u64 << from);
                        }
                        CombatOutcome::BothDestroyed => {
                            self.dead_counts[Self::side_index(attacker.side)][attacker.rank as usize] += 1;
                            self.dead_counts[Self::side_index(defender.side)][defender.rank as usize] += 1;
                            self.board[from] = None;
                            self.board[to] = None;
                            self.occupied_mask &= !(1u64 << from);
                            self.occupied_mask &= !(1u64 << to);
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }

        if self.draw_cooldown > 0 {
            self.draw_cooldown -= 1;
        }
        self.current_turn = 1 - self.current_turn;
        if self.phase == GamePhase::Playing {
            self.evaluate_end_conditions();
        }
        true
    }

    fn evaluate_end_conditions(&mut self) {
        let last_actor = 1 - self.current_turn;
        if self.player0_side != Side::None {
            let p0_has = self.has_any_alive_movable(self.player0_side);
            let p1_has = self.has_any_alive_movable(self.player1_side);
            if !p0_has && !p1_has {
                self.phase = GamePhase::Draw;
                self.draw_cause = DrawCause::MutualElimination;
                return;
            }
            if !p0_has {
                self.phase = GamePhase::Player1Win;
                self.win_cause = WinCause::AllMovableEliminated;
                return;
            }
            if !p1_has {
                self.phase = GamePhase::Player0Win;
                self.win_cause = WinCause::AllMovableEliminated;
                return;
            }
        }

        if self.legal_actions().is_empty() {
            self.phase = if self.current_turn == 0 {
                GamePhase::Player1Win
            } else {
                GamePhase::Player0Win
            };
            self.win_cause = WinCause::StalemateNoMoves;
            return;
        }

        if self.total_steps >= self.rules.max_total_steps {
            self.phase = GamePhase::Draw;
            self.draw_cause = DrawCause::MaxTotalSteps;
            return;
        }

        if self.rules.draw_70_enabled && self.steps_since_capture >= 70 {
            self.phase = GamePhase::Draw;
            self.draw_cause = DrawCause::NoCaptureLimit;
            return;
        }

        if self.rules.max_no_capture_steps > 0 && self.steps_since_capture >= self.rules.max_no_capture_steps {
            self.phase = GamePhase::Draw;
            self.draw_cause = DrawCause::NoCaptureLimit;
            return;
        }

        // 3-fold repetition detection on quiet moves -> stops infinite Camp/Road loops in 6 plies!
        let pos_h = self.position_hash();
        let seen = self.recent_hashes.iter().filter(|&&x| x == pos_h).count();
        self.recent_hashes.push(pos_h);
        if seen >= 2 {
            self.phase = GamePhase::Draw;
            self.draw_cause = DrawCause::Repetition;
            self.draw_initiator = last_actor;
        }
    }

    /// Strict terminal outcome (+1 win, -1 loss, 0 draw).
    #[inline]
    pub fn terminal_value(&self, perspective_slot: u8) -> f32 {
        match self.phase {
            GamePhase::Player0Win => if perspective_slot == 0 { 1.0 } else { -1.0 },
            GamePhase::Player1Win => if perspective_slot == 1 { 1.0 } else { -1.0 },
            GamePhase::Draw | GamePhase::Playing => 0.0,
        }
    }

    #[inline]
    pub const fn piece_weight(rank: u8) -> f32 {
        match rank {
            0 => 0.0,   // Flag
            1 => 52.0,  // Landmine
            2 => 84.0,  // Bomb
            3 => 68.0,  // Engineer
            4 => 20.0,  // Platoon
            5 => 28.0,  // Company
            6 => 38.0,  // Battalion
            7 => 50.0,  // Regiment
            8 => 64.0,  // Brigade
            9 => 82.0,  // Division
            10 => 100.0, // Corps
            11 => 122.0, // Commander
            _ => 0.0,
        }
    }

    /// Publicly deducible alive material score for `side` (ZERO cheating: uses only STANDARD_COUNTS - dead_counts).
    pub fn public_material_score(&self, side: Side) -> f32 {
        if side == Side::None {
            return 0.0;
        }
        let si = Self::side_index(side);
        let mut total = 0.0f32;
        for r in 0..12 {
            let alive = STANDARD_COUNTS[r].saturating_sub(self.dead_counts[si][r]) as f32;
            total += alive * Self::piece_weight(r as u8);
        }
        total
    }

    /// Publicly deducible instant material + mine-clearing advantage in [-1, +1] for `perspective_slot`.
    pub fn public_advantage_tanh(&self, perspective_slot: u8) -> f32 {
        let my_side = if perspective_slot == 0 { self.player0_side } else { self.player1_side };
        if my_side == Side::None {
            return 0.0;
        }
        let enemy_side = my_side.opposite();
        let mat_diff = self.public_material_score(my_side) - self.public_material_score(enemy_side);
        let my_dead_mines = self.dead_counts[Self::side_index(my_side)][RANK_LANDMINE as usize] as f32;
        let en_dead_mines = self.dead_counts[Self::side_index(enemy_side)][RANK_LANDMINE as usize] as f32;
        let mine_bonus = (en_dead_mines - my_dead_mines) * 40.0;
        ((mat_diff + mine_bonus) / 220.0).tanh()
    }

    /// Anti-Reward-Hacking training & MCTS adjudication value:
    /// - True decisive wins/losses (Flag capture, elimination, stalemate) -> exact +1.0 / -1.0.
    /// - 3-fold repetition draw -> STRICT penalty (initiator -0.35, opponent -0.08), ZERO material cash-out!
    ///   (Eliminates the "get ahead +1 piece then loop A<->B to cash out" reward-hacking exploit!)
    /// - Passive no-capture limit draw -> NEVER positive (<= -0.05), mild negative gradient if behind.
    /// - Hard-fought MaxTotalSteps truncation -> soft material + mine-clearing adjudication in [-0.68, +0.52].
    pub fn adjudicated_value(&self, perspective_slot: u8) -> f32 {
        match self.phase {
            GamePhase::Player0Win => if perspective_slot == 0 { 1.0 } else { -1.0 },
            GamePhase::Player1Win => if perspective_slot == 1 { 1.0 } else { -1.0 },
            GamePhase::Playing => 0.0,
            GamePhase::Draw => match self.draw_cause {
                DrawCause::Repetition => {
                    if self.draw_initiator == perspective_slot {
                        -0.35
                    } else {
                        -0.08
                    }
                }
                DrawCause::NoCaptureLimit => {
                    let adv = self.public_advantage_tanh(perspective_slot);
                    // Leading side gets -0.05 (still worse than fighting to win!), losing side gets down to -0.45
                    (0.20 * adv - 0.12).clamp(-0.45, -0.05)
                }
                DrawCause::MutualElimination | DrawCause::MutualAgreement => 0.0,
                DrawCause::MaxTotalSteps | DrawCause::None => {
                    let adv = self.public_advantage_tanh(perspective_slot);
                    (0.60 * adv - 0.08).clamp(-0.68, 0.52)
                }
            },
        }
    }

    /// Encode canonical zero-cheating neural network observation (spatial + global) with symmetry `sym` (0..4).
    /// Spatial: `[SPATIAL_CHANNELS * ROWS * COLS]` = 2040 f32
    /// Global:  `[GLOBAL_FEATURES]` = 32 f32
    pub fn encode_observation(&self, sym: u8, spatial_out: &mut [f32], global_out: &mut [f32]) {
        spatial_out.fill(0.0);
        global_out.fill(0.0);

        let graph = BoardGraph::global();
        let my_side = self.current_side();
        let enemy_side = my_side.opposite();

        let mut revealed_counts = [[0u8; 12]; 2];
        let mut unrevealed_count = 0u8;

        for idx in 0..NODE_COUNT {
            let s_idx = BoardGraph::sym_node(idx, sym);
            let nt = graph.node_types[idx];
            if nt == NodeType::Camp {
                spatial_out[26 * NODE_COUNT + s_idx] = 1.0;
            } else if nt == NodeType::Headquarters {
                spatial_out[27 * NODE_COUNT + s_idx] = 1.0;
            }
            if graph.is_railway_node[idx] {
                spatial_out[28 * NODE_COUNT + s_idx] = 1.0;
            }

            match self.board[idx] {
                None => {
                    spatial_out[25 * NODE_COUNT + s_idx] = 1.0;
                }
                Some(p) if !p.is_revealed => {
                    unrevealed_count += 1;
                    spatial_out[24 * NODE_COUNT + s_idx] = 1.0;
                }
                Some(p) => {
                    revealed_counts[Self::side_index(p.side)][p.rank as usize] += 1;
                    if p.side == my_side {
                        spatial_out[(p.rank as usize) * NODE_COUNT + s_idx] = 1.0;
                        if self.can_piece_capture_special(p, self.rules.mine_is_smallest) {
                            spatial_out[29 * NODE_COUNT + s_idx] = 1.0;
                        }
                        if p.rank != RANK_BOMB && self.can_piece_capture_special(p, self.rules.flag_is_smallest) {
                            spatial_out[30 * NODE_COUNT + s_idx] = 1.0;
                        }
                    } else if p.side == enemy_side {
                        spatial_out[(12 + p.rank as usize) * NODE_COUNT + s_idx] = 1.0;
                        if self.can_piece_capture_special(p, self.rules.mine_is_smallest) {
                            spatial_out[31 * NODE_COUNT + s_idx] = 1.0;
                        }
                        if p.rank != RANK_BOMB && self.can_piece_capture_special(p, self.rules.flag_is_smallest) {
                            spatial_out[32 * NODE_COUNT + s_idx] = 1.0;
                        }
                    }
                }
            }
        }

        if let Some(last_to) = self.last_to_node {
            let s_idx = BoardGraph::sym_node(last_to as usize, sym);
            spatial_out[33 * NODE_COUNT + s_idx] = 1.0;
        }

        // Global features (rule conditioning + fair card-counting hidden pool ratios)
        global_out[0] = if my_side != Side::None { 1.0 } else { 0.0 };
        global_out[1] = if self.rules.mine_is_smallest { 1.0 } else { 0.0 };
        global_out[2] = if self.rules.flag_is_smallest { 1.0 } else { 0.0 };
        global_out[3] = if self.rules.hq_allow_attack { 1.0 } else { 0.0 };
        global_out[4] = if self.rules.draw_70_enabled { 1.0 } else { 0.0 };
        let no_cap_denom = if self.rules.draw_70_enabled { 70.0 } else { 300.0 };
        global_out[5] = (self.steps_since_capture as f32 / no_cap_denom).min(1.0);
        // Fixed 400-step scale prevents train (max=360) vs production (max=1000) feature distribution shift
        global_out[6] = (self.total_steps as f32 / 400.0).min(1.0);
        global_out[7] = unrevealed_count as f32 / 50.0;

        if my_side != Side::None {
            let my_si = Self::side_index(my_side);
            let en_si = Self::side_index(enemy_side);
            for r in 0..12 {
                let std_c = STANDARD_COUNTS[r] as f32;
                let my_hidden = STANDARD_COUNTS[r]
                    .saturating_sub(self.dead_counts[my_si][r] + revealed_counts[my_si][r]);
                let en_hidden = STANDARD_COUNTS[r]
                    .saturating_sub(self.dead_counts[en_si][r] + revealed_counts[en_si][r]);
                global_out[8 + r] = my_hidden as f32 / std_c;
                global_out[20 + r] = en_hidden as f32 / std_c;
            }
        } else {
            // Pre-color-assignment: full symmetric deck hidden
            for r in 0..12 {
                global_out[8 + r] = 1.0;
                global_out[20 + r] = 1.0;
            }
        }

        let _ = (ROWS, COLS);
    }

    /// v4 observation encoding with 3 extra mutual-draw control features (`global[32..35]`).
    pub fn encode_observation_v4(&self, sym: u8, spatial_out: &mut [f32], global_out: &mut [f32]) {
        self.encode_observation(sym, spatial_out, &mut global_out[..GLOBAL_FEATURES]);
        global_out[32] = if self.pending_draw_from.is_some() { 1.0 } else { 0.0 };
        global_out[33] = if self.can_offer_draw() { 1.0 } else { 0.0 };
        global_out[34] = (self.draw_cooldown as f32 / DRAW_COOLDOWN_STEPS as f32).min(1.0);
    }

    #[inline]
    pub fn sym_action(action_id: u16, sym: u8) -> u16 {
        if (action_id as usize) >= ACTION_SPACE {
            return action_id;
        }
        let from = (action_id as usize) / NODE_COUNT;
        let to = (action_id as usize) % NODE_COUNT;
        let sf = BoardGraph::sym_node(from, sym);
        let st = BoardGraph::sym_node(to, sym);
        (sf * NODE_COUNT + st) as u16
    }
}
