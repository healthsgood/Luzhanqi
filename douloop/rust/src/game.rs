//! 3P DouDizhu engine + exact teacher encoders (PerfectDouCPP & DouZero-ADP)
//! + unified DouLoop Dual-Stream encoder (pre-wired for 4P 108-card & 腾讯欢乐).

use crate::cards::{rank_value, shuffled_deck_3p, CardSet, Rng, NORMAL_RANKS, RANKS};
use crate::moves::{detect_move, is_bomb_like, legal_moves, MoveInfo, MoveType, MIN_PAIR_CHAIN, MIN_PLANE, MIN_STRAIGHT};
use crate::oracle::min_steps;

pub const SEAT_LANDLORD: usize = 0;
pub const SEAT_DOWN: usize = 1;
pub const SEAT_UP: usize = 2;

// Exact PerfectDouCPP constants
pub const PDC_CARD_MAT: usize = 12 * RANKS; // 180
pub const PDC_HIST_LEN: usize = 30;
pub const PDC_STATIC_MATS: usize = 9;
pub const PDC_IMP_SCALARS: usize = 20 + 20 + 15 + 1; // 56
pub const PDC_NODE_SIZE: usize = PDC_STATIC_MATS * PDC_CARD_MAT + PDC_IMP_SCALARS; // 1676
pub const PDC_LSTM_STEPS: usize = 10;
pub const PDC_LSTM_IN: usize = 540;
pub const PDC_EXTRA_SIZE: usize = 2 * PDC_CARD_MAT + 2; // 362
pub const PDC_ACTION_SIZE: usize = PDC_CARD_MAT + 6; // 186

// Exact DouZero-ADP constants
pub const DZ_CARD_ARR: usize = 54;
pub const DZ_Z_STEPS: usize = 5;
pub const DZ_Z_IN: usize = 162;

// Unified DouLoop constants (future-ready for 4P 108-card, 4 relative seats, 15x9 counts)
// Static: 7x15 raw counts + 16 scalars + 4x15 own-hand shape flags (pair/trio/bomb/in_straight) + 1 own min_steps = 182
pub const DL_STATIC_FEATS: usize = 7 * RANKS + 16 + 4 * RANKS + 1; // 182
pub const DL_MAX_HIST: usize = 120;
pub const DL_HIST_DIM: usize = 4 + 1 + RANKS + 4; // 24 per event
pub const DL_ACT_DIM: usize = RANKS + 17; // 32 per candidate action
pub const DL_RULE_DIM: usize = 12;
// Privileged CTDE God Critic static state (TRAINING ONLY - never passed to Actor!)
// Layout: [self(15), next(15), prev(15), played(15), bottom(15), role(3), total(3), min_steps(3),
//          bombs(3), rocket(3), max_rank(3), danger(3), last_rel(3), global_bombs(1), spring(2),
//          open(2), active_4p(1), reserved(7)] = 112
pub const DL_GOD_STATIC_DIM: usize = 112;

#[derive(Clone, Debug)]
pub struct RulesConfig {
    pub num_players_4p: bool,
    pub deal_no_shuffle: bool,
    pub allow_open_cards: bool,
    pub mode_bidding: bool,
    pub allow_bomb_double: bool,
    pub allow_spring_double: bool,
    pub allow_redouble: bool,
    pub multiplier_cap: u32,
    pub scoring_ev_mode: bool,
    pub enable_timing_mode: bool,
}

impl Default for RulesConfig {
    fn default() -> Self {
        // 3P Standard Play-only (matches PerfectDouCPP & DouZero-ADP exactly)
        Self {
            num_players_4p: false,
            deal_no_shuffle: false,
            allow_open_cards: false,
            mode_bidding: false,
            allow_bomb_double: true,
            allow_spring_double: false,
            allow_redouble: false,
            multiplier_cap: 0, // uncapped
            scoring_ev_mode: true,
            enable_timing_mode: false,
        }
    }
}

impl RulesConfig {
    pub fn to_vec(&self) -> [f32; DL_RULE_DIM] {
        [
            if self.num_players_4p { 1.0 } else { 0.0 },
            if self.deal_no_shuffle { 1.0 } else { 0.0 },
            if self.allow_open_cards { 1.0 } else { 0.0 },
            if self.mode_bidding { 1.0 } else { 0.0 },
            if self.allow_bomb_double { 1.0 } else { 0.0 },
            if self.allow_spring_double { 1.0 } else { 0.0 },
            if self.allow_redouble { 1.0 } else { 0.0 },
            if self.multiplier_cap == 0 {
                1.0
            } else {
                (self.multiplier_cap as f32 / 64.0).min(1.0)
            },
            if self.scoring_ev_mode { 1.0 } else { 0.0 },
            if self.enable_timing_mode { 1.0 } else { 0.0 },
            0.0, // tournament_ctx slot 0
            0.0, // tournament_ctx slot 1
        ]
    }
}

#[derive(Clone, Debug)]
pub struct Game {
    pub rules: RulesConfig,
    pub hand: [CardSet; 3],
    pub played: [CardSet; 3],
    pub last_move: [CardSet; 3],
    pub bottom: CardSet,
    pub open_mask: [bool; 3],
    pub seq: Vec<CardSet>,
    pub seq_seat: Vec<u8>,
    pub turn: usize,
    pub last_player: usize,
    pub bomb_count: usize,
    pub moves_by_seat: [usize; 3],
    pub over: bool,
    pub winner: i32, // 0 = landlord, 1 = peasants
}

impl Game {
    pub fn new(rules: RulesConfig) -> Self {
        Self {
            rules,
            hand: [CardSet::empty(); 3],
            played: [CardSet::empty(); 3],
            last_move: [CardSet::empty(); 3],
            bottom: CardSet::empty(),
            open_mask: [false; 3],
            seq: Vec::with_capacity(64),
            seq_seat: Vec::with_capacity(64),
            turn: SEAT_LANDLORD,
            last_player: SEAT_LANDLORD,
            bomb_count: 0,
            moves_by_seat: [0; 3],
            over: false,
            winner: -1,
        }
    }

    pub fn deal_with_seed(&mut self, seed: u64, seat_rot: usize) {
        let mut rng = Rng::new(seed);
        let deck = shuffled_deck_3p(&mut rng);
        let mut raw_hands = [CardSet::empty(); 3];
        for &c in &deck[0..17] {
            raw_hands[0].add(c, 1);
        }
        for &c in &deck[17..34] {
            raw_hands[1].add(c, 1);
        }
        for &c in &deck[34..51] {
            raw_hands[2].add(c, 1);
        }
        let rot = seat_rot % 3;
        self.hand = [
            raw_hands[rot],
            raw_hands[(rot + 1) % 3],
            raw_hands[(rot + 2) % 3],
        ];
        self.bottom = CardSet::empty();
        for &c in &deck[51..54] {
            self.bottom.add(c, 1);
            self.hand[SEAT_LANDLORD].add(c, 1);
        }
        self.played = [CardSet::empty(); 3];
        self.last_move = [CardSet::empty(); 3];
        self.open_mask = [false; 3];
        self.seq.clear();
        self.seq_seat.clear();
        self.turn = SEAT_LANDLORD;
        self.last_player = SEAT_LANDLORD;
        self.bomb_count = 0;
        self.moves_by_seat = [0; 3];
        self.over = false;
        self.winner = -1;
    }

    #[inline]
    pub fn prev_seat(&self) -> usize {
        (self.turn + 2) % 3
    }

    #[inline]
    pub fn next_seat(&self) -> usize {
        (self.turn + 1) % 3
    }

    pub fn to_beat(&self) -> CardSet {
        if self.last_player == self.turn {
            CardSet::empty()
        } else {
            self.last_move[self.last_player]
        }
    }

    pub fn legal(&self) -> Vec<CardSet> {
        if self.over {
            return vec![];
        }
        legal_moves(&self.hand[self.turn], &self.to_beat())
    }

    pub fn step(&mut self, mv: &CardSet) {
        if self.over {
            return;
        }
        let seat = self.turn;
        self.seq.push(*mv);
        self.seq_seat.push(seat as u8);
        if mv.is_empty() {
            self.last_move[seat] = CardSet::empty();
        } else {
            self.hand[seat].sub(mv);
            self.played[seat] = self.played[seat].add_set(mv);
            self.last_move[seat] = *mv;
            self.last_player = seat;
            self.moves_by_seat[seat] += 1;
            if is_bomb_like(mv) {
                self.bomb_count += 1;
            }
            if self.hand[seat].is_empty() {
                self.over = true;
                self.winner = if seat == SEAT_LANDLORD { 0 } else { 1 };
                return;
            }
        }
        self.turn = (seat + 1) % 3;
    }

    pub fn is_spring(&self) -> bool {
        if !self.over {
            return false;
        }
        if self.winner == 0 {
            self.moves_by_seat[SEAT_DOWN] == 0 && self.moves_by_seat[SEAT_UP] == 0
        } else {
            self.moves_by_seat[SEAT_LANDLORD] <= 1
        }
    }

    /// Standard ADP payoff (DouZero / PerfectDouCPP compatible; spring optional via rules).
    pub fn payoff(&self, seat: usize) -> f32 {
        if !self.over {
            return 0.0;
        }
        let mut mult = if self.rules.allow_bomb_double {
            2f32.powi(self.bomb_count as i32)
        } else {
            1.0
        };
        if self.rules.allow_spring_double && self.is_spring() {
            mult *= 2.0;
        }
        if self.rules.multiplier_cap > 0 {
            mult = mult.min(self.rules.multiplier_cap as f32);
        }
        let landlord_won = self.winner == 0;
        if seat == SEAT_LANDLORD {
            if landlord_won { 2.0 * mult } else { -2.0 * mult }
        } else if landlord_won {
            -mult
        } else {
            mult
        }
    }

    pub fn win_prob_target(&self, seat: usize) -> f32 {
        if !self.over {
            return 0.5;
        }
        let is_l = seat == SEAT_LANDLORD;
        if (is_l && self.winner == 0) || (!is_l && self.winner == 1) {
            1.0
        } else {
            0.0
        }
    }
}

// --- PerfectDouCPP Exact Feature Encoder (1:1 port) ---

fn in_chain(cnt: &[u8; RANKS], r: usize, min_len: usize, need: u8) -> bool {
    let mut lo = r;
    let mut hi = r;
    while lo > 0 && cnt[lo - 1] >= need && rank_value(lo) - rank_value(lo - 1) == 1 {
        lo -= 1;
    }
    while hi + 1 < NORMAL_RANKS && cnt[hi + 1] >= need && rank_value(hi + 1) - rank_value(hi) == 1 {
        hi += 1;
    }
    hi - lo + 1 >= min_len
}

pub fn pdc_card_matrix(cs: &CardSet, out: &mut [f32]) {
    out.fill(0.0);
    for r in 0..RANKS {
        let cnt = cs.c[r] as usize;
        for k in 0..cnt.min(4) {
            out[k * RANKS + r] = 1.0;
        }
        if cnt >= 1 {
            out[4 * RANKS + r] = 1.0;
        }
        if cnt >= 2 {
            out[5 * RANKS + r] = 1.0;
        }
        if cnt >= 3 {
            out[6 * RANKS + r] = 1.0;
        }
        if r < NORMAL_RANKS && cnt == 4 {
            out[7 * RANKS + r] = 1.0;
        }
    }
    if cs.c[13] > 0 && cs.c[14] > 0 {
        out[8 * RANKS + 13] = 1.0;
        out[8 * RANKS + 14] = 1.0;
    }
    for r in 0..NORMAL_RANKS {
        if in_chain(&cs.c, r, MIN_STRAIGHT, 1) {
            out[9 * RANKS + r] = 1.0;
        }
        if in_chain(&cs.c, r, MIN_PAIR_CHAIN, 2) {
            out[10 * RANKS + r] = 1.0;
        }
        if in_chain(&cs.c, r, MIN_PLANE, 3) {
            out[11 * RANKS + r] = 1.0;
        }
    }
}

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

pub fn encode_pdc_state(g: &Game) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let seat = g.turn;
    let prev = g.prev_seat();
    let nxt = g.next_seat();

    let mut x_imp = vec![0.0f32; PDC_NODE_SIZE];
    let others = g.hand[prev].add_set(&g.hand[nxt]);
    let mats = [
        &g.hand[seat],
        &others,
        &g.played[seat],
        &g.played[prev],
        &g.played[nxt],
        &g.bottom,
        &g.last_move[seat],
        &g.last_move[prev],
        &g.last_move[nxt],
    ];
    for (slot, cs) in mats.iter().enumerate() {
        pdc_card_matrix(cs, &mut x_imp[slot * PDC_CARD_MAT..(slot + 1) * PDC_CARD_MAT]);
    }
    let sc = &mut x_imp[PDC_STATIC_MATS * PDC_CARD_MAT..];
    let prev_n = g.hand[prev].total();
    let nxt_n = g.hand[nxt].total();
    if prev_n >= 1 && prev_n <= 20 {
        sc[prev_n - 1] = 1.0;
    }
    if nxt_n >= 1 && nxt_n <= 20 {
        sc[20 + nxt_n - 1] = 1.0;
    }
    sc[40 + g.bomb_count.min(14)] = 1.0;
    sc[55] = if g.last_player == seat { 1.0 } else { 0.0 };

    // seq: [10, 540] = last 30 moves front-padded
    let mut seq = vec![0.0f32; PDC_LSTM_STEPS * PDC_LSTM_IN];
    let hlen = g.seq.len().min(PDC_HIST_LEN);
    for i in 0..hlen {
        let mv = &g.seq[g.seq.len() - hlen + i];
        let slot = PDC_HIST_LEN - hlen + i;
        pdc_card_matrix(mv, &mut seq[slot * PDC_CARD_MAT..(slot + 1) * PDC_CARD_MAT]);
    }

    // critic extra: [362]
    let mut extra = vec![0.0f32; PDC_EXTRA_SIZE];
    pdc_card_matrix(&g.hand[prev], &mut extra[0..PDC_CARD_MAT]);
    pdc_card_matrix(&g.hand[nxt], &mut extra[PDC_CARD_MAT..2 * PDC_CARD_MAT]);
    extra[2 * PDC_CARD_MAT] = (min_steps(&g.hand[prev]) as f32) / 20.0;
    extra[2 * PDC_CARD_MAT + 1] = (min_steps(&g.hand[nxt]) as f32) / 20.0;

    (x_imp, seq, extra)
}

pub fn encode_pdc_actions(g: &Game, legal: &[CardSet]) -> Vec<f32> {
    let seat = g.turn;
    let prev = g.prev_seat();
    let nxt = g.next_seat();
    let nxt_n = g.hand[nxt].total();
    let prev_n = g.hand[prev].total();
    let mut out = vec![0.0f32; legal.len() * PDC_ACTION_SIZE];
    for (i, mv) in legal.iter().enumerate() {
        let info = detect_move(mv);
        let base = i * PDC_ACTION_SIZE;
        pdc_card_matrix(mv, &mut out[base..base + PDC_CARD_MAT]);
        let sz = mv.total();
        let ex = &mut out[base + PDC_CARD_MAT..base + PDC_ACTION_SIZE];
        ex[0] = if info.kind == MoveType::Bomb || info.kind == MoveType::Rocket { 1.0 } else { 0.0 };
        ex[1] = if is_largest(&info) { 1.0 } else { 0.0 };
        ex[2] = if sz > 0 && sz == nxt_n { 1.0 } else { 0.0 };
        ex[3] = if sz > 0 && sz == prev_n { 1.0 } else { 0.0 };
        let mut after = g.hand[seat];
        after.sub(mv);
        ex[4] = (min_steps(&after) as f32) / 20.0;
        ex[5] = 1.0;
    }
    out
}

// --- DouZero-ADP Exact Feature Encoder (1:1 port of env.py) ---

fn dz_cards_array(cs: &CardSet, out: &mut [f32]) {
    out.fill(0.0);
    // Column-major (4x13) matching matrix.flatten('F'): rank*4 + k
    for r in 0..NORMAL_RANKS {
        let cnt = (cs.c[r] as usize).min(4);
        for k in 0..cnt {
            out[r * 4 + k] = 1.0;
        }
    }
    if cs.c[13] > 0 {
        out[52] = 1.0;
    }
    if cs.c[14] > 0 {
        out[53] = 1.0;
    }
}

fn dz_one_hot_left(count: usize, size: usize, out: &mut [f32]) {
    out.fill(0.0);
    if count >= 1 && count <= size {
        out[count - 1] = 1.0;
    }
}

/// Returns `(z[5, 162], x_batch[M, 373 or 484])` matching DouZero-ADP checkpoints.
pub fn encode_douzero_obs(g: &Game, legal: &[CardSet]) -> (Vec<f32>, Vec<f32>) {
    let seat = g.turn;
    let m = legal.len();
    let others = g.hand[g.prev_seat()].add_set(&g.hand[g.next_seat()]);
    let last_act = g.to_beat();

    // z: [5, 162] from last 15 moves front-padded
    let mut z = vec![0.0f32; DZ_Z_STEPS * DZ_Z_IN];
    let hlen = g.seq.len().min(15);
    for i in 0..hlen {
        let mv = &g.seq[g.seq.len() - hlen + i];
        let slot = 15 - hlen + i;
        dz_cards_array(mv, &mut z[slot * DZ_CARD_ARR..(slot + 1) * DZ_CARD_ARR]);
    }

    let x_dim = if seat == SEAT_LANDLORD { 373 } else { 484 };
    let mut prefix = vec![0.0f32; x_dim - DZ_CARD_ARR];
    let mut off = 0;

    let push_cards = |buf: &mut [f32], o: &mut usize, cs: &CardSet| {
        dz_cards_array(cs, &mut buf[*o..*o + DZ_CARD_ARR]);
        *o += DZ_CARD_ARR;
    };

    push_cards(&mut prefix, &mut off, &g.hand[seat]);
    push_cards(&mut prefix, &mut off, &others);

    if seat == SEAT_LANDLORD {
        push_cards(&mut prefix, &mut off, &last_act);
        push_cards(&mut prefix, &mut off, &g.played[SEAT_UP]);
        push_cards(&mut prefix, &mut off, &g.played[SEAT_DOWN]);
        dz_one_hot_left(g.hand[SEAT_UP].total(), 17, &mut prefix[off..off + 17]);
        off += 17;
        dz_one_hot_left(g.hand[SEAT_DOWN].total(), 17, &mut prefix[off..off + 17]);
        off += 17;
    } else {
        let teammate = if seat == SEAT_UP { SEAT_DOWN } else { SEAT_UP };
        push_cards(&mut prefix, &mut off, &g.played[SEAT_LANDLORD]);
        push_cards(&mut prefix, &mut off, &g.played[teammate]);
        push_cards(&mut prefix, &mut off, &last_act);
        push_cards(&mut prefix, &mut off, &g.last_move[SEAT_LANDLORD]);
        push_cards(&mut prefix, &mut off, &g.last_move[teammate]);
        dz_one_hot_left(g.hand[SEAT_LANDLORD].total(), 20, &mut prefix[off..off + 20]);
        off += 20;
        dz_one_hot_left(g.hand[teammate].total(), 17, &mut prefix[off..off + 17]);
        off += 17;
    }
    prefix[off + g.bomb_count.min(14)] = 1.0;

    let mut x_batch = vec![0.0f32; m * x_dim];
    let p_len = x_dim - DZ_CARD_ARR;
    for (i, mv) in legal.iter().enumerate() {
        let row = &mut x_batch[i * x_dim..(i + 1) * x_dim];
        row[..p_len].copy_from_slice(&prefix);
        dz_cards_array(mv, &mut row[p_len..]);
    }
    (z, x_batch)
}

// --- Unified DouLoop Encoder (strictly zero-cheating; 4-seat & 15x9 ready) ---

pub fn encode_douloop_obs(
    g: &Game,
    legal: &[CardSet],
    max_hist: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let seat = g.turn;
    let nxt = g.next_seat();
    let prev = g.prev_seat();
    // 4-slot order: [self, next, across(masked in 3P), prev]
    let mut s_vec = vec![0.0f32; DL_STATIC_FEATS];
    let others = g.hand[prev].add_set(&g.hand[nxt]);
    let played_all = g.played[0].add_set(&g.played[1]).add_set(&g.played[2]);
    let write_norm = |dst: &mut [f32], off: usize, cs: &CardSet, denom: f32| {
        for r in 0..RANKS {
            dst[off + r] = (cs.c[r] as f32) / denom;
        }
    };
    write_norm(&mut s_vec, 0, &g.hand[seat], 8.0);
    write_norm(&mut s_vec, RANKS, &others, 8.0);
    write_norm(&mut s_vec, 2 * RANKS, &g.bottom, 8.0);
    // Open hands (strictly 0 when not revealed!)
    if g.open_mask[nxt] {
        write_norm(&mut s_vec, 3 * RANKS, &g.hand[nxt], 8.0);
    }
    // slot 4*RANKS = across (always 0 in 3P)
    if g.open_mask[prev] {
        write_norm(&mut s_vec, 5 * RANKS, &g.hand[prev], 8.0);
    }
    write_norm(&mut s_vec, 6 * RANKS, &played_all, 8.0);

    let sc = &mut s_vec[7 * RANKS..];
    sc[0] = (g.hand[seat].total() as f32) / 20.0;
    sc[1] = (g.hand[nxt].total() as f32) / 20.0;
    sc[2] = 0.0; // across (3P inactive)
    sc[3] = (g.hand[prev].total() as f32) / 20.0;
    sc[4] = 1.0; // active self
    sc[5] = 1.0; // active next
    sc[6] = if g.rules.num_players_4p { 1.0 } else { 0.0 }; // active across
    sc[7] = 1.0; // active prev
    // role one-hot: [landlord, down, up]
    sc[8 + seat] = 1.0;
    sc[11] = if g.last_player == seat { 1.0 } else { 0.0 };
    sc[12] = (g.bomb_count as f32) / 6.0;
    sc[13] = if g.open_mask[nxt] { 1.0 } else { 0.0 };
    sc[14] = if g.open_mask[prev] { 1.0 } else { 0.0 };
    sc[15] = if g.hand[nxt].total() <= 2 || g.hand[prev].total() <= 2 { 1.0 } else { 0.0 };

    // Own-hand shape planes (4x15: pair, trio, bomb, in_straight) + own Oracle min_steps
    // Strictly zero-cheating: computed ONLY from `g.hand[seat]`.
    let own = &g.hand[seat];
    let shape_off = 7 * RANKS + 16;
    for r in 0..RANKS {
        let c = own.c[r];
        if c >= 2 {
            s_vec[shape_off + r] = 1.0;
        }
        if c >= 3 {
            s_vec[shape_off + RANKS + r] = 1.0;
        }
        if r < NORMAL_RANKS && c >= 4 {
            s_vec[shape_off + 2 * RANKS + r] = 1.0;
        }
        if r < NORMAL_RANKS && in_chain(&own.c, r, MIN_STRAIGHT, 1) {
            s_vec[shape_off + 3 * RANKS + r] = 1.0;
        }
    }
    let own_min_steps = min_steps(own);
    s_vec[shape_off + 4 * RANKS] = (own_min_steps as f32) / 20.0;

    // History events: [max_hist, DL_HIST_DIM] (newest-right padded)
    let h_cap = max_hist.min(DL_MAX_HIST);
    let mut h_vec = vec![0.0f32; h_cap * DL_HIST_DIM];
    let hlen = g.seq.len().min(h_cap);
    for i in 0..hlen {
        let idx = g.seq.len() - hlen + i;
        let mv = &g.seq[idx];
        let act_seat = g.seq_seat[idx] as usize;
        // Map acting seat into relative 4-slot [self, next, across, prev]
        let rel = if act_seat == seat {
            0
        } else if act_seat == nxt {
            1
        } else {
            3
        };
        let row = &mut h_vec[(h_cap - hlen + i) * DL_HIST_DIM..(h_cap - hlen + i + 1) * DL_HIST_DIM];
        row[rel] = 1.0;
        row[4] = 1.0; // phase: play
        for r in 0..RANKS {
            row[5 + r] = (mv.c[r] as f32) / 8.0;
        }
        let info = detect_move(mv);
        row[20] = (info.kind as u8 as f32) / 15.0;
        row[21] = if info.rank >= 0 { (info.rank as f32) / 14.0 } else { 0.0 };
        row[22] = (info.len as f32) / 12.0;
        row[23] = 1.0; // time_missing=1 (fair mode default)
    }

    // Candidate actions: [M, DL_ACT_DIM] (32 dims incl. exact Oracle min_steps & break flags)
    let own_total = (g.hand[seat].total().max(1)) as f32;
    let is_peasant = seat != SEAT_LANDLORD;
    let teammate = if seat == SEAT_UP { SEAT_DOWN } else { SEAT_UP };
    let overtaking_teammate = is_peasant && g.last_player == teammate;
    let mut a_vec = vec![0.0f32; legal.len() * DL_ACT_DIM];
    for (i, mv) in legal.iter().enumerate() {
        let info = detect_move(mv);
        let row = &mut a_vec[i * DL_ACT_DIM..(i + 1) * DL_ACT_DIM];
        for r in 0..RANKS {
            row[r] = (mv.c[r] as f32) / 8.0;
        }
        let is_bomb = info.kind == MoveType::Bomb || info.kind == MoveType::Rocket;
        row[15] = (info.kind as u8 as f32) / 15.0;
        row[16] = if info.rank >= 0 { (info.rank as f32) / 14.0 } else { 0.0 };
        row[17] = (info.len as f32) / 12.0;
        row[18] = (mv.total() as f32) / 20.0;
        row[19] = if info.kind == MoveType::Pass { 1.0 } else { 0.0 };
        row[20] = if is_bomb { 1.0 } else { 0.0 };
        row[21] = if is_largest(&info) { 1.0 } else { 0.0 };
        let mut after = g.hand[seat];
        after.sub(mv);
        row[22] = (after.total() as f32) / 20.0;
        row[23] = if after.is_empty() { 1.0 } else { 0.0 };

        // High-signal Oracle + structural break features (100% own-hand + public info!)
        let after_steps = min_steps(&after);
        row[24] = (after_steps as f32) / 20.0;
        row[25] = ((own_min_steps - after_steps) as f32) / 5.0;
        let mut breaks_bomb = false;
        let mut breaks_trio = false;
        let mut breaks_pair = false;
        if info.kind != MoveType::Pass && !is_bomb {
            for r in 0..RANKS {
                if mv.c[r] == 0 {
                    continue;
                }
                if (r < NORMAL_RANKS && own.c[r] >= 4 && mv.c[r] < 4)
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
        row[26] = if breaks_bomb { 1.0 } else { 0.0 };
        row[27] = if breaks_trio { 1.0 } else { 0.0 };
        row[28] = if breaks_pair { 1.0 } else { 0.0 };
        row[29] = if after_steps <= 1 && !after.is_empty() { 1.0 } else { 0.0 };
        row[30] = (mv.total() as f32) / own_total;
        row[31] = if overtaking_teammate && info.kind != MoveType::Pass { 1.0 } else { 0.0 };
    }

    let r_vec = g.rules.to_vec().to_vec();
    (s_vec, h_vec, a_vec, r_vec)
}

/// Zero-allocation slice writer for DouLoopEnvBatch (bitwise identical to `encode_douloop_obs`).
/// Writes right-aligned history into `h_out[h_cap * DL_HIST_DIM]`, `hv_out[h_cap]`,
/// and up to `m_cap` actions indexed by `cand_ids` into `a_out[m_cap * DL_ACT_DIM]`, `av_out[m_cap]`.
/// Returns `(actual_h_len, actual_m_len)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_douloop_obs_into(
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

    s_out[..DL_STATIC_FEATS].fill(0.0);
    let others = g.hand[prev].add_set(&g.hand[nxt]);
    let played_all = g.played[0].add_set(&g.played[1]).add_set(&g.played[2]);
    let write_norm = |dst: &mut [f32], off: usize, cs: &CardSet, denom: f32| {
        for r in 0..RANKS {
            dst[off + r] = (cs.c[r] as f32) / denom;
        }
    };
    write_norm(s_out, 0, &g.hand[seat], 8.0);
    write_norm(s_out, RANKS, &others, 8.0);
    write_norm(s_out, 2 * RANKS, &g.bottom, 8.0);
    if g.open_mask[nxt] {
        write_norm(s_out, 3 * RANKS, &g.hand[nxt], 8.0);
    }
    if g.open_mask[prev] {
        write_norm(s_out, 5 * RANKS, &g.hand[prev], 8.0);
    }
    write_norm(s_out, 6 * RANKS, &played_all, 8.0);

    {
        let sc = &mut s_out[7 * RANKS..];
        sc[0] = (g.hand[seat].total() as f32) / 20.0;
        sc[1] = (g.hand[nxt].total() as f32) / 20.0;
        sc[2] = 0.0;
        sc[3] = (g.hand[prev].total() as f32) / 20.0;
        sc[4] = 1.0;
        sc[5] = 1.0;
        sc[6] = if g.rules.num_players_4p { 1.0 } else { 0.0 };
        sc[7] = 1.0;
        sc[8 + seat] = 1.0;
        sc[11] = if g.last_player == seat { 1.0 } else { 0.0 };
        sc[12] = (g.bomb_count as f32) / 6.0;
        sc[13] = if g.open_mask[nxt] { 1.0 } else { 0.0 };
        sc[14] = if g.open_mask[prev] { 1.0 } else { 0.0 };
        sc[15] = if g.hand[nxt].total() <= 2 || g.hand[prev].total() <= 2 { 1.0 } else { 0.0 };
    }

    let own = &g.hand[seat];
    let shape_off = 7 * RANKS + 16;
    for r in 0..RANKS {
        let c = own.c[r];
        if c >= 2 {
            s_out[shape_off + r] = 1.0;
        }
        if c >= 3 {
            s_out[shape_off + RANKS + r] = 1.0;
        }
        if r < NORMAL_RANKS && c >= 4 {
            s_out[shape_off + 2 * RANKS + r] = 1.0;
        }
        if r < NORMAL_RANKS && in_chain(&own.c, r, MIN_STRAIGHT, 1) {
            s_out[shape_off + 3 * RANKS + r] = 1.0;
        }
    }
    let own_min_steps = min_steps(own);
    s_out[shape_off + 4 * RANKS] = (own_min_steps as f32) / 20.0;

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
            3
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

    let own_total = (g.hand[seat].total().max(1)) as f32;
    let is_peasant = seat != SEAT_LANDLORD;
    let teammate = if seat == SEAT_UP { SEAT_DOWN } else { SEAT_UP };
    let overtaking_teammate = is_peasant && g.last_player == teammate;
    let m = cand_ids.len().min(m_cap);
    a_out[..m_cap * DL_ACT_DIM].fill(0.0);
    av_out[..m_cap].fill(0);
    for (j, &li) in cand_ids[..m].iter().enumerate() {
        let mv = &legal[li];
        let info = detect_move(mv);
        av_out[j] = 1;
        let row = &mut a_out[j * DL_ACT_DIM..(j + 1) * DL_ACT_DIM];
        for r in 0..RANKS {
            row[r] = (mv.c[r] as f32) / 8.0;
        }
        let is_bomb = info.kind == MoveType::Bomb || info.kind == MoveType::Rocket;
        row[15] = (info.kind as u8 as f32) / 15.0;
        row[16] = if info.rank >= 0 { (info.rank as f32) / 14.0 } else { 0.0 };
        row[17] = (info.len as f32) / 12.0;
        row[18] = (mv.total() as f32) / 20.0;
        row[19] = if info.kind == MoveType::Pass { 1.0 } else { 0.0 };
        row[20] = if is_bomb { 1.0 } else { 0.0 };
        row[21] = if is_largest(&info) { 1.0 } else { 0.0 };
        let mut after = g.hand[seat];
        after.sub(mv);
        row[22] = (after.total() as f32) / 20.0;
        row[23] = if after.is_empty() { 1.0 } else { 0.0 };
        let after_steps = min_steps(&after);
        row[24] = (after_steps as f32) / 20.0;
        row[25] = ((own_min_steps - after_steps) as f32) / 5.0;
        let mut breaks_bomb = false;
        let mut breaks_trio = false;
        let mut breaks_pair = false;
        if info.kind != MoveType::Pass && !is_bomb {
            for r in 0..RANKS {
                if mv.c[r] == 0 {
                    continue;
                }
                if (r < NORMAL_RANKS && own.c[r] >= 4 && mv.c[r] < 4)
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
        row[26] = if breaks_bomb { 1.0 } else { 0.0 };
        row[27] = if breaks_trio { 1.0 } else { 0.0 };
        row[28] = if breaks_pair { 1.0 } else { 0.0 };
        row[29] = if after_steps <= 1 && !after.is_empty() { 1.0 } else { 0.0 };
        row[30] = (mv.total() as f32) / own_total;
        row[31] = if overtaking_teammate && info.kind != MoveType::Pass { 1.0 } else { 0.0 };
    }

    r_out[..DL_RULE_DIM].copy_from_slice(&g.rules.to_vec());
    (hlen, m)
}

/// Training-only auxiliary belief targets (NEVER fed into Actor inputs!):
/// `[next_has_joker, prev_has_joker, next_has_2, prev_has_2, next_has_bomb_or_rocket, prev_has_bomb_or_rocket]`.
pub fn encode_belief_targets_into(g: &Game, out: &mut [f32]) {
    let nxt = g.next_seat();
    let prev = g.prev_seat();
    let has_joker = |s: usize| if g.hand[s].c[13] > 0 || g.hand[s].c[14] > 0 { 1.0 } else { 0.0 };
    let has_2 = |s: usize| if g.hand[s].c[12] > 0 { 1.0 } else { 0.0 };
    let has_bomb = |s: usize| {
        if g.hand[s].c[13] > 0 && g.hand[s].c[14] > 0 {
            return 1.0;
        }
        for r in 0..NORMAL_RANKS {
            if g.hand[s].c[r] >= 4 {
                return 1.0;
            }
        }
        0.0
    };
    out[0] = has_joker(nxt);
    out[1] = has_joker(prev);
    out[2] = has_2(nxt);
    out[3] = has_2(prev);
    out[4] = has_bomb(nxt);
    out[5] = has_bomb(prev);
}

/// Privileged full-information state for the M2 CTDE God Critic (TRAINING ONLY — NEVER passed to Actor!).
pub fn encode_god_state(g: &Game) -> Vec<f32> {
    let seat = g.turn;
    let nxt = g.next_seat();
    let prev = g.prev_seat();
    let seats = [seat, nxt, prev];
    let mut out = vec![0.0f32; DL_GOD_STATIC_DIM];

    let write_norm = |dst: &mut [f32], off: usize, cs: &CardSet, denom: f32| {
        for r in 0..RANKS {
            dst[off + r] = (cs.c[r] as f32) / denom;
        }
    };
    let played_all = g.played[0].add_set(&g.played[1]).add_set(&g.played[2]);
    write_norm(&mut out, 0, &g.hand[seat], 8.0);
    write_norm(&mut out, RANKS, &g.hand[nxt], 8.0);
    write_norm(&mut out, 2 * RANKS, &g.hand[prev], 8.0);
    write_norm(&mut out, 3 * RANKS, &played_all, 8.0);
    write_norm(&mut out, 4 * RANKS, &g.bottom, 8.0);

    let mut off = 5 * RANKS; // 75
    // role one-hot [landlord, down, up]
    out[off + seat] = 1.0;
    off += 3; // 78
    // per-seat totals, exact min_steps, bombs, rocket, max_rank, danger(<=2 cards), last_player
    for (k, &s) in seats.iter().enumerate() {
        let h = &g.hand[s];
        out[off + k] = (h.total() as f32) / 20.0;
        out[off + 3 + k] = (min_steps(h) as f32) / 20.0;
        let mut bombs = 0.0f32;
        let mut max_r = 0.0f32;
        for r in 0..RANKS {
            if h.c[r] > 0 {
                max_r = (r as f32 + 1.0) / (RANKS as f32);
            }
            if r < NORMAL_RANKS && h.c[r] >= 4 {
                bombs += 1.0;
            }
        }
        out[off + 6 + k] = bombs / 4.0;
        out[off + 9 + k] = if h.c[13] > 0 && h.c[14] > 0 { 1.0 } else { 0.0 };
        out[off + 12 + k] = max_r;
        out[off + 15 + k] = if h.total() <= 2 { 1.0 } else { 0.0 };
        out[off + 18 + k] = if g.last_player == s { 1.0 } else { 0.0 };
    }
    off += 21; // 99
    out[off] = (g.bomb_count as f32) / 6.0; // 99
    // spring potential flags
    out[off + 1] = if g.played[SEAT_DOWN].is_empty() && g.played[SEAT_UP].is_empty() { 1.0 } else { 0.0 };
    out[off + 2] = if g.played[SEAT_LANDLORD].total() <= g.seq_seat.iter().filter(|&&x| x == 0).count() {
        1.0
    } else {
        0.0
    };
    out[off + 3] = if g.open_mask[nxt] { 1.0 } else { 0.0 };
    out[off + 4] = if g.open_mask[prev] { 1.0 } else { 0.0 };
    out[off + 5] = if g.rules.num_players_4p { 1.0 } else { 0.0 };
    // Remaining 7 slots reserved for 4P / bidding phase metadata (stay 0.0 in 3P)
    out
}
