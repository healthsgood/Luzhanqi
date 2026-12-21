import { EdgeType, NodeType } from './enums';

export interface BoardEdge {
  readonly to: number;
  readonly type: EdgeType;
  readonly dirRow: number;
  readonly dirCol: number;
}

export interface BoardNode {
  readonly index: number;
  readonly row: number;
  readonly col: number;
  readonly type: NodeType;
  readonly edges: BoardEdge[];
}

export class BoardGraph {
  static readonly ROWS = 12;
  static readonly COLS = 5;
  static readonly NODE_COUNT = BoardGraph.ROWS * BoardGraph.COLS;

  readonly nodes: BoardNode[] = [];

  constructor() {
    for (let r = 0; r < BoardGraph.ROWS; r++) {
      for (let c = 0; c < BoardGraph.COLS; c++) {
        this.nodes.push({
          index: BoardGraph.toIndex(r, c),
          row: r,
          col: c,
          type: BoardGraph.getNodeType(r, c),
          edges: []
        });
      }
    }
    this.buildEdges();
  }

  static toIndex(row: number, col: number): number {
    return row * BoardGraph.COLS + col;
  }

  static getRow(index: number): number {
    return Math.floor(index / BoardGraph.COLS);
  }

  static getCol(index: number): number {
    return index % BoardGraph.COLS;
  }

  static getNodeType(row: number, col: number): NodeType {
    if ((row === 0 || row === 11) && (col === 1 || col === 3)) {
      return NodeType.Headquarters;
    }
    if ((row === 2 || row === 4 || row === 7 || row === 9) && (col === 1 || col === 3)) {
      return NodeType.Camp;
    }
    if ((row === 3 || row === 8) && col === 2) {
      return NodeType.Camp;
    }
    return NodeType.Normal;
  }

  isValidNode(index: number): boolean {
    return index >= 0 && index < BoardGraph.NODE_COUNT;
  }

  hasDirectEdge(a: number, b: number): boolean {
    if (!this.isValidNode(a) || !this.isValidNode(b)) return false;
    return this.nodes[a].edges.some((e) => e.to === b);
  }

  findPath(
    from: number,
    to: number,
    isEngineer: boolean,
    isOccupied: (idx: number) => boolean
  ): number[] | null {
    if (!this.isValidNode(from) || !this.isValidNode(to) || from === to) return null;

    // 1. Direct road or single-step railway neighbor
    for (const edge of this.nodes[from].edges) {
      if (edge.to === to) return [from, to];
    }

    // 2. Multi-step railway path
    if (isEngineer) {
      return this.findEngineerRailwayPath(from, to, isOccupied);
    }
    return this.findStraightRailwayPath(from, to, isOccupied);
  }

  getReachableNodes(
    from: number,
    isEngineer: boolean,
    isOccupied: (idx: number) => boolean,
    canEnterTarget: (idx: number) => boolean
  ): number[] {
    const results: number[] = [];
    if (!this.isValidNode(from)) return results;

    const visited = new Array<boolean>(BoardGraph.NODE_COUNT).fill(false);
    const fromNode = this.nodes[from];

    for (const edge of fromNode.edges) {
      if (!visited[edge.to] && canEnterTarget(edge.to)) {
        visited[edge.to] = true;
        results.push(edge.to);
      }
    }

    if (isEngineer) {
      const bfsVisited = new Array<boolean>(BoardGraph.NODE_COUNT).fill(false);
      const queue: number[] = [from];
      bfsVisited[from] = true;

      while (queue.length > 0) {
        const cur = queue.shift()!;
        for (const e of this.nodes[cur].edges) {
          if (e.type !== EdgeType.Railway || bfsVisited[e.to]) continue;
          bfsVisited[e.to] = true;
          if (!isOccupied(e.to)) {
            queue.push(e.to);
          }
          if (!visited[e.to] && canEnterTarget(e.to)) {
            visited[e.to] = true;
            results.push(e.to);
          }
        }
      }
    } else {
      for (const e of fromNode.edges) {
        if (e.type !== EdgeType.Railway) continue;
        let cur = e.to;
        while (true) {
          if (isOccupied(cur)) {
            if (!visited[cur] && canEnterTarget(cur)) {
              visited[cur] = true;
              results.push(cur);
            }
            break;
          }
          if (!visited[cur] && canEnterTarget(cur)) {
            visited[cur] = true;
            results.push(cur);
          }
          const next = this.getRailwayStep(cur, e.dirRow, e.dirCol);
          if (next === -1) break;
          cur = next;
        }
      }
    }

    return results;
  }

  private findStraightRailwayPath(
    from: number,
    to: number,
    isOccupied: (idx: number) => boolean
  ): number[] | null {
    for (const e of this.nodes[from].edges) {
      if (e.type !== EdgeType.Railway) continue;
      const candidate = [from];
      let cur = e.to;
      while (true) {
        candidate.push(cur);
        if (cur === to) return candidate;
        if (isOccupied(cur)) break;
        const next = this.getRailwayStep(cur, e.dirRow, e.dirCol);
        if (next === -1) break;
        cur = next;
      }
    }
    return null;
  }

  private findEngineerRailwayPath(
    from: number,
    to: number,
    isOccupied: (idx: number) => boolean
  ): number[] | null {
    const parent = new Array<number>(BoardGraph.NODE_COUNT).fill(-1);
    const visited = new Array<boolean>(BoardGraph.NODE_COUNT).fill(false);
    const queue: number[] = [from];
    visited[from] = true;

    while (queue.length > 0) {
      const cur = queue.shift()!;
      for (const e of this.nodes[cur].edges) {
        if (e.type !== EdgeType.Railway || visited[e.to]) continue;
        if (e.to === to) {
          parent[e.to] = cur;
          return this.reconstructPath(parent, from, to);
        }
        if (!isOccupied(e.to)) {
          visited[e.to] = true;
          parent[e.to] = cur;
          queue.push(e.to);
        }
      }
    }
    return null;
  }

  private reconstructPath(parent: number[], from: number, to: number): number[] {
    const list: number[] = [];
    let cur = to;
    while (cur !== -1) {
      list.push(cur);
      if (cur === from) break;
      cur = parent[cur];
    }
    list.reverse();
    return list;
  }

  private getRailwayStep(node: number, dr: number, dc: number): number {
    for (const e of this.nodes[node].edges) {
      if (e.type === EdgeType.Railway && e.dirRow === dr && e.dirCol === dc) {
        return e.to;
      }
    }
    return -1;
  }

  private buildEdges(): void {
    // Horizontal edges
    for (let r = 0; r < BoardGraph.ROWS; r++) {
      const isRailRow = r === 1 || r === 5 || r === 6 || r === 10;
      for (let c = 0; c < BoardGraph.COLS - 1; c++) {
        this.addUndirectedEdge(
          BoardGraph.toIndex(r, c),
          BoardGraph.toIndex(r, c + 1),
          isRailRow ? EdgeType.Railway : EdgeType.Road
        );
      }
    }

    // Vertical edges inside each half
    for (let r = 0; r < BoardGraph.ROWS - 1; r++) {
      if (r === 5) continue;
      for (let c = 0; c < BoardGraph.COLS; c++) {
        const isRailCol = (c === 0 || c === 4) && r >= 1 && r <= 9;
        this.addUndirectedEdge(
          BoardGraph.toIndex(r, c),
          BoardGraph.toIndex(r + 1, c),
          isRailCol ? EdgeType.Railway : EdgeType.Road
        );
      }
    }

    // Mountain crossings: only cols 0, 2, 4
    this.addUndirectedEdge(BoardGraph.toIndex(5, 0), BoardGraph.toIndex(6, 0), EdgeType.Railway);
    this.addUndirectedEdge(BoardGraph.toIndex(5, 2), BoardGraph.toIndex(6, 2), EdgeType.Railway);
    this.addUndirectedEdge(BoardGraph.toIndex(5, 4), BoardGraph.toIndex(6, 4), EdgeType.Railway);

    // Diagonal camp roads
    const dirs = [
      [-1, -1],
      [-1, 1],
      [1, -1],
      [1, 1]
    ];
    for (const node of this.nodes) {
      if (node.type !== NodeType.Camp) continue;
      for (const [dr, dc] of dirs) {
        const nr = node.row + dr;
        const nc = node.col + dc;
        if (nr >= 0 && nr < BoardGraph.ROWS && nc >= 0 && nc < BoardGraph.COLS) {
          this.addUndirectedEdge(node.index, BoardGraph.toIndex(nr, nc), EdgeType.Road);
        }
      }
    }
  }

  private addUndirectedEdge(a: number, b: number, type: EdgeType): void {
    const ar = BoardGraph.getRow(a);
    const ac = BoardGraph.getCol(a);
    const br = BoardGraph.getRow(b);
    const bc = BoardGraph.getCol(b);
    this.addDirectedEdge(a, b, type, br - ar, bc - ac);
    this.addDirectedEdge(b, a, type, ar - br, ac - bc);
  }

  private addDirectedEdge(from: number, to: number, type: EdgeType, dr: number, dc: number): void {
    const edges = this.nodes[from].edges;
    if (edges.some((e) => e.to === to)) return;
    edges.push({ to, type, dirRow: dr, dirCol: dc });
  }
}
