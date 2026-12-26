//! Card primitives for DouDizhu (3P single-deck & future 4P double-deck compatible).
//!
//! Ranks are indexed 0..14:
//!   0=3 1=4 2=5 3=6 4=7 5=8 6=9 7=T 8=J 9=Q 10=K 11=A 12=2 13=B(black joker) 14=R(red joker)

pub const RANKS: usize = 15;
pub const NORMAL_RANKS: usize = 13;
pub const DECK_SIZE_3P: usize = 54;

pub const RANK_VALUES: [i32; RANKS] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 20, 30];
pub const RANK_CHARS: [char; RANKS] = [
    '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A', '2', 'B', 'R',
];

#[inline]
pub fn rank_value(rank: usize) -> i32 {
    RANK_VALUES[rank]
}

#[inline]
pub fn value_rank(val: i32) -> usize {
    match val {
        17 => 12,
        20 => 13,
        30 => 14,
        _ => (val - 3) as usize,
    }
}

#[inline]
pub fn char_rank(c: char) -> Option<usize> {
    RANK_CHARS.iter().position(|&ch| ch == c)
}

/// Multiset of card counts per rank (0..8 per rank; 3P uses 0..4).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct CardSet {
    pub c: [u8; RANKS],
}

impl CardSet {
    #[inline]
    pub fn empty() -> Self {
        Self { c: [0; RANKS] }
    }

    #[inline]
    pub fn total(&self) -> usize {
        self.c.iter().map(|&x| x as usize).sum()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.c.iter().all(|&x| x == 0)
    }

    #[inline]
    pub fn add(&mut self, rank: usize, n: u8) {
        self.c[rank] = self.c[rank].saturating_add(n);
    }

    #[inline]
    pub fn sub(&mut self, other: &CardSet) {
        for r in 0..RANKS {
            self.c[r] = self.c[r].saturating_sub(other.c[r]);
        }
    }

    #[inline]
    pub fn contains(&self, other: &CardSet) -> bool {
        for r in 0..RANKS {
            if self.c[r] < other.c[r] {
                return false;
            }
        }
        true
    }

    #[inline]
    pub fn add_set(&self, other: &CardSet) -> CardSet {
        let mut out = *self;
        for r in 0..RANKS {
            out.c[r] = out.c[r].saturating_add(other.c[r]);
        }
        out
    }

    /// Stable 64-bit key (4 bits per rank supports up to 15 copies, covering 4P double-deck too).
    #[inline]
    pub fn key(&self) -> u64 {
        let mut k = 0u64;
        for r in 0..RANKS {
            k |= (self.c[r] as u64) << (4 * r);
        }
        k
    }

    pub fn from_str_cards(s: &str) -> Self {
        let mut m = Self::empty();
        for ch in s.chars() {
            if let Some(r) = char_rank(ch) {
                m.add(r, 1);
            }
        }
        m
    }

    pub fn to_card_string(&self) -> String {
        let mut out = String::new();
        for r in 0..RANKS {
            for _ in 0..self.c[r] {
                out.push(RANK_CHARS[r]);
            }
        }
        out
    }
}

/// Fast deterministic SplitMix64 RNG matching PerfectDouCPP.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }
}

pub fn shuffled_deck_3p(rng: &mut Rng) -> [usize; DECK_SIZE_3P] {
    let mut deck = [0usize; DECK_SIZE_3P];
    for r in 0..NORMAL_RANKS {
        for k in 0..4 {
            deck[r * 4 + k] = r;
        }
    }
    deck[52] = 13;
    deck[53] = 14;
    for i in (1..DECK_SIZE_3P).rev() {
        let j = rng.below(i + 1);
        deck.swap(i, j);
    }
    deck
}
