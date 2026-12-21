use std::sync::OnceLock;

pub const ROWS: usize = 12;
pub const COLS: usize = 5;
pub const NODE_COUNT: usize = ROWS * COLS;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NodeType {
    Normal = 0,
    Camp = 1,
    Headquarters = 2,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EdgeType {
    Road = 0,
    Railway = 1,
}

#[derive(Copy, Clone, Debug)]
pub struct Edge {
    pub to: u8,
    pub edge_type: EdgeType,
    pub dr: i8,
    pub dc: i8,
}

pub struct BoardGraph {
    pub node_types: [NodeType; NODE_COUNT],
    pub is_railway_node: [bool; NODE_COUNT],
    pub edges: [Vec<Edge>; NODE_COUNT],
}

impl BoardGraph {
    pub fn global() -> &'static BoardGraph {
        static INSTANCE: OnceLock<BoardGraph> = OnceLock::new();
        INSTANCE.get_or_init(BoardGraph::new)
    }

    #[inline]
    pub const fn to_index(row: usize, col: usize) -> usize {
        row * COLS + col
    }

    #[allow(dead_code)]
    #[inline]
    pub const fn get_row(idx: usize) -> usize {
        idx / COLS
    }

    #[allow(dead_code)]
    #[inline]
    pub const fn get_col(idx: usize) -> usize {
        idx % COLS
    }

    #[inline]
    pub const fn node_type_at(row: usize, col: usize) -> NodeType {
        if (row == 0 || row == 11) && (col == 1 || col == 3) {
            return NodeType::Headquarters;
        }
        if (row == 2 || row == 4 || row == 7 || row == 9) && (col == 1 || col == 3) {
            return NodeType::Camp;
        }
        if (row == 3 || row == 8) && col == 2 {
            return NodeType::Camp;
        }
        NodeType::Normal
    }

    /// Transform a node index by one of the 4 exact board symmetries:
    /// 0 = identity, 1 = horizontal flip, 2 = vertical flip, 3 = 180-deg rotation.
    #[inline]
    pub const fn sym_node(idx: usize, sym: u8) -> usize {
        let r = idx / COLS;
        let c = idx % COLS;
        let nr = if (sym & 2) != 0 { ROWS - 1 - r } else { r };
        let nc = if (sym & 1) != 0 { COLS - 1 - c } else { c };
        nr * COLS + nc
    }

    fn new() -> Self {
        let mut node_types = [NodeType::Normal; NODE_COUNT];
        let mut is_railway_node = [false; NODE_COUNT];
        let mut edges: [Vec<Edge>; NODE_COUNT] = std::array::from_fn(|_| Vec::with_capacity(8));

        for r in 0..ROWS {
            for c in 0..COLS {
                node_types[Self::to_index(r, c)] = Self::node_type_at(r, c);
            }
        }

        let add_undirected = |edges: &mut [Vec<Edge>; NODE_COUNT], a: usize, b: usize, et: EdgeType| {
            let ar = (a / COLS) as i8;
            let ac = (a % COLS) as i8;
            let br = (b / COLS) as i8;
            let bc = (b % COLS) as i8;
            if !edges[a].iter().any(|e| e.to as usize == b) {
                edges[a].push(Edge {
                    to: b as u8,
                    edge_type: et,
                    dr: br - ar,
                    dc: bc - ac,
                });
            }
            if !edges[b].iter().any(|e| e.to as usize == a) {
                edges[b].push(Edge {
                    to: a as u8,
                    edge_type: et,
                    dr: ar - br,
                    dc: ac - bc,
                });
            }
        };

        // Horizontal edges
        for r in 0..ROWS {
            let is_rail_row = r == 1 || r == 5 || r == 6 || r == 10;
            let et = if is_rail_row { EdgeType::Railway } else { EdgeType::Road };
            for c in 0..(COLS - 1) {
                add_undirected(&mut edges, Self::to_index(r, c), Self::to_index(r, c + 1), et);
            }
        }

        // Vertical edges inside each half
        for r in 0..(ROWS - 1) {
            if r == 5 {
                continue;
            }
            for c in 0..COLS {
                let is_rail_col = (c == 0 || c == 4) && (1..=9).contains(&r);
                let et = if is_rail_col { EdgeType::Railway } else { EdgeType::Road };
                add_undirected(&mut edges, Self::to_index(r, c), Self::to_index(r + 1, c), et);
            }
        }

        // Mountain crossings: only cols 0, 2, 4
        add_undirected(&mut edges, Self::to_index(5, 0), Self::to_index(6, 0), EdgeType::Railway);
        add_undirected(&mut edges, Self::to_index(5, 2), Self::to_index(6, 2), EdgeType::Railway);
        add_undirected(&mut edges, Self::to_index(5, 4), Self::to_index(6, 4), EdgeType::Railway);

        // Diagonal camp roads
        const DIRS: [(i8, i8); 4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)];
        for idx in 0..NODE_COUNT {
            if node_types[idx] != NodeType::Camp {
                continue;
            }
            let r = (idx / COLS) as i8;
            let c = (idx % COLS) as i8;
            for &(dr, dc) in &DIRS {
                let nr = r + dr;
                let nc = c + dc;
                if nr >= 0 && (nr as usize) < ROWS && nc >= 0 && (nc as usize) < COLS {
                    add_undirected(
                        &mut edges,
                        idx,
                        Self::to_index(nr as usize, nc as usize),
                        EdgeType::Road,
                    );
                }
            }
        }

        for idx in 0..NODE_COUNT {
            is_railway_node[idx] = edges[idx].iter().any(|e| e.edge_type == EdgeType::Railway);
        }

        Self {
            node_types,
            is_railway_node,
            edges,
        }
    }

    #[inline]
    fn get_railway_step(&self, node: usize, dr: i8, dc: i8) -> Option<usize> {
        for e in &self.edges[node] {
            if e.edge_type == EdgeType::Railway && e.dr == dr && e.dc == dc {
                return Some(e.to as usize);
            }
        }
        None
    }

    /// Collect all reachable target nodes from `from` (using 64-bit bitmasks for zero heap allocation).
    pub fn reachable_mask<F>(&self, from: usize, is_engineer: bool, occupied_mask: u64, mut can_enter: F) -> u64
    where
        F: FnMut(usize) -> bool,
    {
        let mut results: u64 = 0;

        // Direct neighbors (road or 1-step railway)
        for e in &self.edges[from] {
            let to = e.to as usize;
            let bit = 1u64 << to;
            if (results & bit) == 0 && can_enter(to) {
                results |= bit;
            }
        }

        if is_engineer {
            let mut bfs_visited: u64 = 1u64 << from;
            let mut queue = [0u8; NODE_COUNT];
            let mut head = 0usize;
            let mut tail = 0usize;
            queue[tail] = from as u8;
            tail += 1;

            while head < tail {
                let cur = queue[head] as usize;
                head += 1;
                for e in &self.edges[cur] {
                    if e.edge_type != EdgeType::Railway {
                        continue;
                    }
                    let to = e.to as usize;
                    let bit = 1u64 << to;
                    if (bfs_visited & bit) != 0 {
                        continue;
                    }
                    bfs_visited |= bit;
                    if (occupied_mask & bit) == 0 {
                        queue[tail] = to as u8;
                        tail += 1;
                    }
                    if (results & bit) == 0 && can_enter(to) {
                        results |= bit;
                    }
                }
            }
        } else {
            for e in &self.edges[from] {
                if e.edge_type != EdgeType::Railway {
                    continue;
                }
                let mut cur = e.to as usize;
                loop {
                    let bit = 1u64 << cur;
                    if (occupied_mask & bit) != 0 {
                        if (results & bit) == 0 && can_enter(cur) {
                            results |= bit;
                        }
                        break;
                    }
                    if (results & bit) == 0 && can_enter(cur) {
                        results |= bit;
                    }
                    match self.get_railway_step(cur, e.dr, e.dc) {
                        Some(next) => cur = next,
                        None => break,
                    }
                }
            }
        }

        results
    }
}
