/**
 * Zero-dependency pure TypeScript inference engine for Junqi-Zero's Graph-Biased Transformer.
 *
 * Supports both compact protobuf-free `JZW1` binary weights (`FP16` / `INT8` / `INT4`,
 * exported by `export_jzw.py`) and legacy `.onnx` files (`FP16` / `FP32`, exported by
 * `export_onnx.py`), replacing the 14–27 MiB `onnxruntime-web` WASM runtime with pure typed arrays.
 */

import { float16BitsToFloat32, float32ToFloat16Bits } from './float16';
import {
  isJzwBuffer,
  ONNX_FLOAT,
  ONNX_FLOAT16,
  ParsedOnnxGraph,
  ParsedTensor,
  parseJzwGraph
} from './jzwParser';
import {
  NEURAL_ACTION_SPACE,
  NEURAL_COLS,
  NEURAL_GLOBAL_FEATURES,
  NEURAL_NODES,
  NEURAL_ROWS,
  NEURAL_SPATIAL_CHANNELS
} from './neuralEncoder';
import type { NeuralEvalOutput } from './neuralIsmcts';

export { isJzwBuffer, parseJzwGraph };
export type { ParsedOnnxGraph, ParsedTensor };

const NUM_GRAPH_RELATIONS = 8;
const RMS_EPS = 1e-6;

/** Minimal zero-dependency protobuf wire reader for ONNX ModelProto/GraphProto/TensorProto. */
class ProtoReader {
  private readonly view: DataView;
  private readonly bytes: Uint8Array;
  private readonly end: number;
  public pos: number;

  constructor(bytes: Uint8Array, start = 0, end = bytes.length) {
    this.bytes = bytes;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.pos = start;
    this.end = end;
  }

  get hasMore(): boolean {
    return this.pos < this.end;
  }

  readVarint(): number {
    let result = 0;
    let shift = 0;
    while (this.pos < this.end) {
      const b = this.bytes[this.pos++];
      result += (b & 0x7f) * Math.pow(2, shift);
      if ((b & 0x80) === 0) return result;
      shift += 7;
    }
    throw new Error('ONNX protobuf truncated while reading varint');
  }

  readTag(): { field: number; wire: number } {
    const tag = this.readVarint();
    return { field: Math.floor(tag / 8), wire: tag & 7 };
  }

  readBytes(): Uint8Array {
    const len = this.readVarint();
    const s = this.pos;
    this.pos += len;
    return this.bytes.subarray(s, this.pos);
  }

  readString(): string {
    return utf8Decoder.decode(this.readBytes());
  }

  skip(wire: number): void {
    switch (wire) {
      case 0:
        this.readVarint();
        return;
      case 1:
        this.pos += 8;
        return;
      case 2: {
        const len = this.readVarint();
        this.pos += len;
        return;
      }
      case 5:
        this.pos += 4;
        return;
      default:
        throw new Error(`Unsupported ONNX protobuf wire type: ${wire}`);
    }
  }
}

const utf8Decoder = new TextDecoder('utf-8');

function decodeRawFloats(raw: Uint8Array, dataType: number): Float32Array {
  if (dataType === ONNX_FLOAT) {
    const count = raw.byteLength >>> 2;
    const out = new Float32Array(count);
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    for (let i = 0; i < count; i++) out[i] = dv.getFloat32(i * 4, true);
    return out;
  }
  if (dataType === ONNX_FLOAT16) {
    const count = raw.byteLength >>> 1;
    const out = new Float32Array(count);
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    for (let i = 0; i < count; i++) out[i] = float16BitsToFloat32(dv.getUint16(i * 2, true));
    return out;
  }
  throw new Error(`Unsupported ONNX tensor dtype: ${dataType}`);
}

function parseTensorProto(bytes: Uint8Array): ParsedTensor {
  const r = new ProtoReader(bytes);
  let name = '';
  const dims: number[] = [];
  let dataType = 0;
  let rawData: Uint8Array | null = null;
  const floatData: number[] = [];
  const int32Data: number[] = [];

  while (r.hasMore) {
    const { field, wire } = r.readTag();
    if (field === 1) {
      if (wire === 2) {
        const sub = new ProtoReader(r.readBytes());
        while (sub.hasMore) dims.push(sub.readVarint());
      } else {
        dims.push(r.readVarint());
      }
    } else if (field === 2 && wire === 0) {
      dataType = r.readVarint();
    } else if (field === 4) {
      if (wire === 2) {
        const b = r.readBytes();
        const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
        for (let i = 0; i < b.byteLength; i += 4) floatData.push(dv.getFloat32(i, true));
      } else if (wire === 5) {
        const b = bytes.subarray(r.pos, r.pos + 4);
        r.pos += 4;
        floatData.push(new DataView(b.buffer, b.byteOffset, 4).getFloat32(0, true));
      } else {
        r.skip(wire);
      }
    } else if (field === 5) {
      if (wire === 2) {
        const sub = new ProtoReader(r.readBytes());
        while (sub.hasMore) int32Data.push(sub.readVarint());
      } else if (wire === 0) {
        int32Data.push(r.readVarint());
      } else {
        r.skip(wire);
      }
    } else if (field === 8 && wire === 2) {
      name = r.readString();
    } else if (field === 9 && wire === 2) {
      rawData = r.readBytes();
    } else {
      r.skip(wire);
    }
  }

  let data: Float32Array;
  if (rawData && rawData.byteLength > 0) {
    data = decodeRawFloats(rawData, dataType);
  } else if (dataType === ONNX_FLOAT && floatData.length > 0) {
    data = Float32Array.from(floatData);
  } else if (dataType === ONNX_FLOAT16 && int32Data.length > 0) {
    data = new Float32Array(int32Data.length);
    for (let i = 0; i < int32Data.length; i++) data[i] = float16BitsToFloat32(int32Data[i] & 0xffff);
  } else {
    data = new Float32Array(0);
  }

  return { name, dims, dataType, data };
}

function parseValueInfoElemType(bytes: Uint8Array): number {
  const r = new ProtoReader(bytes);
  while (r.hasMore) {
    const { field, wire } = r.readTag();
    if (field === 2 && wire === 2) {
      const tr = new ProtoReader(r.readBytes());
      while (tr.hasMore) {
        const tf = tr.readTag();
        if (tf.field === 1 && tf.wire === 2) {
          const tt = new ProtoReader(tr.readBytes());
          while (tt.hasMore) {
            const ef = tt.readTag();
            if (ef.field === 1 && ef.wire === 0) return tt.readVarint();
            tt.skip(ef.wire);
          }
        } else {
          tr.skip(tf.wire);
        }
      }
    } else {
      r.skip(wire);
    }
  }
  return 0;
}

function parseNodeProto(bytes: Uint8Array): { inputs: string[]; outputs: string[]; name: string; opType: string } {
  const r = new ProtoReader(bytes);
  const inputs: string[] = [];
  const outputs: string[] = [];
  let name = '';
  let opType = '';
  while (r.hasMore) {
    const { field, wire } = r.readTag();
    if (field === 1 && wire === 2) inputs.push(r.readString());
    else if (field === 2 && wire === 2) outputs.push(r.readString());
    else if (field === 3 && wire === 2) name = r.readString();
    else if (field === 4 && wire === 2) opType = r.readString();
    else r.skip(wire);
  }
  return { inputs, outputs, name, opType };
}

export function parseOnnxGraph(buffer: ArrayBuffer): ParsedOnnxGraph {
  const bytes = new Uint8Array(buffer);
  const modelReader = new ProtoReader(bytes);
  let graphBytes: Uint8Array | null = null;
  while (modelReader.hasMore) {
    const { field, wire } = modelReader.readTag();
    if (field === 7 && wire === 2) {
      graphBytes = modelReader.readBytes();
    } else {
      modelReader.skip(wire);
    }
  }
  if (!graphBytes) {
    throw new Error('无效的 ONNX 文件：未找到 GraphProto');
  }

  const initializers = new Map<string, ParsedTensor>();
  const rawNodes: Array<{ inputs: string[]; outputs: string[]; name: string; opType: string }> = [];
  let inputIsFp16 = false;
  let sawInputType = false;

  const gr = new ProtoReader(graphBytes);
  while (gr.hasMore) {
    const { field, wire } = gr.readTag();
    if (field === 1 && wire === 2) {
      rawNodes.push(parseNodeProto(gr.readBytes()));
    } else if (field === 5 && wire === 2) {
      const t = parseTensorProto(gr.readBytes());
      if (t.name) initializers.set(t.name, t);
    } else if (field === 11 && wire === 2 && !sawInputType) {
      const et = parseValueInfoElemType(gr.readBytes());
      if (et !== 0) {
        inputIsFp16 = et === ONNX_FLOAT16;
        sawInputType = true;
      }
    } else {
      gr.skip(wire);
    }
  }

  // Resolve Identity aliases emitted by PyTorch ONNX exporter for shared/unfolded weights (e.g. norm weights)
  let aliased = true;
  while (aliased) {
    aliased = false;
    for (const n of rawNodes) {
      if (
        n.opType === 'Identity' &&
        n.inputs.length >= 1 &&
        n.outputs.length >= 1 &&
        !initializers.has(n.outputs[0]) &&
        initializers.has(n.inputs[0])
      ) {
        initializers.set(n.outputs[0], initializers.get(n.inputs[0])!);
        aliased = true;
      }
    }
  }

  const matMulWeights = new Map<string, string>();
  for (const n of rawNodes) {
    if (n.opType === 'MatMul' && n.inputs.length >= 2 && initializers.has(n.inputs[1])) {
      matMulWeights.set(n.name, n.inputs[1]);
    }
  }

  if (!sawInputType) {
    const first = initializers.values().next().value;
    if (first) inputIsFp16 = first.dataType === ONNX_FLOAT16;
  }

  return { inputIsFp16, initializers, matMulWeights };
}

/**
 * Exact 1:1 TypeScript mirror of `junqi-zero/python/junqi_zero/model.py::build_junqi_relation_matrix`.
 */
export function buildJunqiRelationMatrix(): Uint8Array {
  const roadAdj = new Uint8Array(NEURAL_NODES * NEURAL_NODES);
  const railAdj = new Uint8Array(NEURAL_NODES * NEURAL_NODES);
  const isRail = new Uint8Array(NEURAL_NODES);
  const idx = (r: number, c: number) => r * NEURAL_COLS + c;
  const addEdge = (a: number, b: number, railway: boolean) => {
    if (railway) {
      railAdj[a * NEURAL_NODES + b] = 1;
      railAdj[b * NEURAL_NODES + a] = 1;
      isRail[a] = 1;
      isRail[b] = 1;
    } else {
      roadAdj[a * NEURAL_NODES + b] = 1;
      roadAdj[b * NEURAL_NODES + a] = 1;
    }
  };

  for (let r = 0; r < NEURAL_ROWS; r++) {
    const isRailRow = r === 1 || r === 5 || r === 6 || r === 10;
    for (let c = 0; c < NEURAL_COLS - 1; c++) {
      addEdge(idx(r, c), idx(r, c + 1), isRailRow);
    }
  }
  for (let r = 0; r < NEURAL_ROWS - 1; r++) {
    if (r === 5) continue;
    for (let c = 0; c < NEURAL_COLS; c++) {
      const isRailCol = (c === 0 || c === 4) && r >= 1 && r <= 9;
      addEdge(idx(r, c), idx(r + 1, c), isRailCol);
    }
  }
  for (const c of [0, 2, 4]) {
    addEdge(idx(5, c), idx(6, c), true);
  }
  const camps: ReadonlyArray<[number, number]> = [
    [2, 1], [2, 3], [3, 2], [4, 1], [4, 3],
    [7, 1], [7, 3], [8, 2], [9, 1], [9, 3]
  ];
  for (const [cr, cc] of camps) {
    for (const dr of [-1, 1]) {
      for (const dc of [-1, 1]) {
        const nr = cr + dr;
        const nc = cc + dc;
        if (nr >= 0 && nr < NEURAL_ROWS && nc >= 0 && nc < NEURAL_COLS) {
          addEdge(idx(cr, cc), idx(nr, nc), false);
        }
      }
    }
  }

  const sameStraightRail = (a: number, b: number): boolean => {
    const ar = (a / NEURAL_COLS) | 0;
    const ac = a % NEURAL_COLS;
    const br = (b / NEURAL_COLS) | 0;
    const bc = b % NEURAL_COLS;
    if (ar === br && (ar === 1 || ar === 5 || ar === 6 || ar === 10)) return true;
    if (ac === bc && (ac === 0 || ac === 4) && ar >= 1 && ar <= 10 && br >= 1 && br <= 10) return true;
    return false;
  };

  const isMountainBlocked = (a: number, b: number): boolean =>
    (a === idx(5, 1) && b === idx(6, 1)) ||
    (a === idx(6, 1) && b === idx(5, 1)) ||
    (a === idx(5, 3) && b === idx(6, 3)) ||
    (a === idx(6, 3) && b === idx(5, 3));

  const mat = new Uint8Array(NEURAL_NODES * NEURAL_NODES);
  for (let a = 0; a < NEURAL_NODES; a++) {
    const ar = (a / NEURAL_COLS) | 0;
    const ac = a % NEURAL_COLS;
    for (let b = 0; b < NEURAL_NODES; b++) {
      const p = a * NEURAL_NODES + b;
      if (a === b) mat[p] = 0;
      else if (railAdj[p]) mat[p] = 2;
      else if (roadAdj[p]) mat[p] = 1;
      else if (isMountainBlocked(a, b)) mat[p] = 5;
      else if (sameStraightRail(a, b)) mat[p] = 3;
      else if (isRail[a] && isRail[b]) mat[p] = 4;
      else {
        const br = (b / NEURAL_COLS) | 0;
        const bc = b % NEURAL_COLS;
        mat[p] = Math.abs(ar - br) + Math.abs(ac - bc) <= 2 ? 6 : 7;
      }
    }
  }
  return mat;
}

/** Transpose row-major [rows, cols] -> contiguous [cols, rows] so dot products stay cache-linear. */
function transpose2D(src: Float32Array, rows: number, cols: number): Float32Array {
  const dst = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const rowBase = r * cols;
    for (let c = 0; c < cols; c++) {
      dst[c * rows + r] = src[rowBase + c];
    }
  }
  return dst;
}

interface LinearLayer {
  /** Row-major [outDim, inDim] */
  weight: Float32Array;
  bias: Float32Array | null;
  inDim: number;
  outDim: number;
}

interface TransformerBlockWeights {
  norm1: Float32Array;
  qkv: LinearLayer;
  qNorm: Float32Array;
  kNorm: Float32Array;
  proj: LinearLayer;
  /** Pre-expanded [numHeads, 60, 60] attention bias for instant inner-loop lookup */
  relBiasExpanded: Float32Array;
  norm2: Float32Array;
  wGate: LinearLayer;
  wUp: LinearLayer;
  wDown: LinearLayer;
  adaln: LinearLayer;
}

function silu(x: number): number {
  return x / (1 + Math.exp(-x));
}

function linearVec(
  x: Float32Array,
  xOff: number,
  layer: LinearLayer,
  out: Float32Array,
  outOff: number
): void {
  const { weight, bias, inDim, outDim } = layer;
  const inLim = inDim - 3;
  for (let o = 0; o < outDim; o++) {
    let acc = bias ? bias[o] : 0;
    const wOff = o * inDim;
    let k = 0;
    for (; k < inLim; k += 4) {
      acc +=
        x[xOff + k] * weight[wOff + k] +
        x[xOff + k + 1] * weight[wOff + k + 1] +
        x[xOff + k + 2] * weight[wOff + k + 2] +
        x[xOff + k + 3] * weight[wOff + k + 3];
    }
    for (; k < inDim; k++) {
      acc += x[xOff + k] * weight[wOff + k];
    }
    out[outOff + o] = acc;
  }
}

function linearBatch(
  x: Float32Array,
  rows: number,
  layer: LinearLayer,
  out: Float32Array
): void {
  const { weight, bias, inDim, outDim } = layer;
  let r = 0;
  // 4-token register blocking: loads each weight once and reuses it across 4 board tokens (4x less weight bandwidth)
  for (; r + 3 < rows; r += 4) {
    const x0 = r * inDim;
    const x1 = x0 + inDim;
    const x2 = x1 + inDim;
    const x3 = x2 + inDim;
    const o0 = r * outDim;
    const o1 = o0 + outDim;
    const o2 = o1 + outDim;
    const o3 = o2 + outDim;
    for (let o = 0; o < outDim; o++) {
      const b = bias ? bias[o] : 0;
      let a0 = b;
      let a1 = b;
      let a2 = b;
      let a3 = b;
      const wOff = o * inDim;
      for (let k = 0; k < inDim; k++) {
        const w = weight[wOff + k];
        a0 += x[x0 + k] * w;
        a1 += x[x1 + k] * w;
        a2 += x[x2 + k] * w;
        a3 += x[x3 + k] * w;
      }
      out[o0 + o] = a0;
      out[o1 + o] = a1;
      out[o2 + o] = a2;
      out[o3 + o] = a3;
    }
  }
  for (; r < rows; r++) {
    linearVec(x, r * inDim, layer, out, r * outDim);
  }
}

function rmsNormVec(
  x: Float32Array,
  xOff: number,
  w: Float32Array,
  dim: number,
  out: Float32Array,
  outOff: number
): void {
  let sumSq = 0;
  for (let i = 0; i < dim; i++) {
    const v = x[xOff + i];
    sumSq += v * v;
  }
  const inv = 1 / Math.sqrt(sumSq / dim + RMS_EPS);
  for (let i = 0; i < dim; i++) {
    out[outOff + i] = x[xOff + i] * inv * w[i];
  }
}

/**
 * Pure TypeScript 1:1 runtime for Junqi-Zero `arch="transformer"` ONNX models.
 */
export class JunqiTransformer {
  public readonly isFp16: boolean;
  public readonly quantLabel: string;
  public readonly isLooped: boolean;
  public readonly globalFeatures: number;
  public readonly actionSpace: number;
  public readonly maxLoops: number;
  public readonly hasDrawHead: boolean;
  public readonly dModel: number;
  public readonly numBlocks: number;
  public readonly numHeads: number;
  public readonly headDim: number;
  public readonly ffnHidden: number;
  public readonly globalHidden: number;
  public readonly polDim: number;
  public readonly policyEmbedDim: number;
  public readonly valNodeDim: number;
  private activeLoops: number;
  private readonly loopInjectScale: number;

  private readonly attnScale: number;
  private readonly policyScale: number;

  private readonly globalEnc0: LinearLayer;
  private readonly globalEnc2: LinearLayer;
  private readonly tokenIn: LinearLayer;
  private readonly posEmb: Float32Array;
  private readonly globalToStem: LinearLayer;
  private readonly blocks: TransformerBlockWeights[];
  private readonly inBlocks: TransformerBlockWeights[];
  private readonly loopBlocks: TransformerBlockWeights[];
  private readonly outBlocks: TransformerBlockWeights[];
  private readonly loopStepEmb: Float32Array | null;
  private readonly finalNorm: Float32Array;

  private readonly polProj: LinearLayer;
  private readonly fromProj: LinearLayer;
  private readonly toProj: LinearLayer;
  private readonly fromBias: LinearLayer;
  private readonly toBias: LinearLayer;
  private readonly flipHead: LinearLayer;
  /** Pre-expanded [60, 60] policy graph prior */
  private readonly relPolicyPrior: Float32Array;

  private readonly valNode: LinearLayer;
  private readonly valFc0: LinearLayer;
  private readonly valFc2: LinearLayer;
  private readonly drawHead: LinearLayer | null;

  // Reusable zero-GC scratch buffers (single-sample forward pass)
  private readonly tokenInBuf: Float32Array;
  private readonly glInBuf: Float32Array;
  private readonly glTmp: Float32Array;
  private readonly g: Float32Array;
  private readonly gK: Float32Array;
  private readonly gStem: Float32Array;
  private readonly g1: Float32Array;
  private readonly b1: Float32Array;
  private readonly g2: Float32Array;
  private readonly b2: Float32Array;
  private readonly x: Float32Array;
  private readonly x0: Float32Array;
  private readonly h: Float32Array;
  private readonly adalnOut: Float32Array;
  private readonly qkv: Float32Array;
  private readonly q: Float32Array;
  private readonly k: Float32Array;
  private readonly v: Float32Array;
  private readonly scores: Float32Array;
  private readonly attnOut: Float32Array;
  private readonly projOut: Float32Array;
  private readonly gateBuf: Float32Array;
  private readonly upBuf: Float32Array;
  private readonly ffnOut: Float32Array;
  private readonly pBuf: Float32Array;
  private readonly fEmb: Float32Array;
  private readonly tEmb: Float32Array;
  private readonly fB: Float32Array;
  private readonly tB: Float32Array;
  private readonly flipBuf: Float32Array;
  private readonly valCat: Float32Array;
  private readonly valHidden: Float32Array;
  private readonly valScalar: Float32Array;
  private readonly drawBuf: Float32Array;

  constructor(buffer: ArrayBuffer) {
    const graph = isJzwBuffer(buffer) ? parseJzwGraph(buffer) : parseOnnxGraph(buffer);
    this.isFp16 = graph.inputIsFp16;
    this.quantLabel = graph.quantLabel ?? (graph.inputIsFp16 ? 'FP16' : 'FP32');

    const getInit = (name: string): ParsedTensor => {
      const t = graph.initializers.get(name);
      if (!t) throw new Error(`ONNX 模型缺少权重张量: ${name}（目前内置引擎仅支持 transformer 架构）`);
      return t;
    };

    const getGemm = (prefix: string): LinearLayer => {
      const w = getInit(`${prefix}.weight`);
      const b = graph.initializers.get(`${prefix}.bias`);
      if (w.dims.length !== 2) throw new Error(`期望 2D 权重: ${prefix}.weight`);
      return {
        weight: w.data,
        bias: b ? b.data : null,
        outDim: w.dims[0],
        inDim: w.dims[1]
      };
    };

    const getMatMulLinear = (nodeName: string, fallbackWeightName: string, biasName?: string): LinearLayer => {
      const bias = biasName ? getInit(biasName).data : null;
      const mapped = graph.matMulWeights.get(nodeName);
      if (mapped) {
        const w = getInit(mapped);
        if (w.dims.length !== 2) throw new Error(`期望 2D MatMul 权重: ${nodeName}`);
        const [inDim, outDim] = w.dims;
        return { weight: transpose2D(w.data, inDim, outDim), bias, inDim, outDim };
      }
      const w = getInit(fallbackWeightName);
      if (w.dims.length !== 2) throw new Error(`期望 2D 权重: ${fallbackWeightName}`);
      return { weight: w.data, bias, outDim: w.dims[0], inDim: w.dims[1] };
    };

    const relIdx = buildJunqiRelationMatrix();

    this.globalEnc0 = getGemm('global_encoder.0');
    this.globalEnc2 = getGemm('global_encoder.2');
    this.globalFeatures = this.globalEnc0.inDim;
    this.globalHidden = this.globalEnc2.outDim;

    this.tokenIn = getMatMulLinear('/token_in/MatMul', 'token_in.weight', 'token_in.bias');
    this.dModel = this.tokenIn.outDim;
    this.posEmb = getInit('pos_emb').data;
    if (this.posEmb.length !== NEURAL_NODES * this.dModel) {
      throw new Error('pos_emb 形状与 60 格棋盘不匹配');
    }
    this.globalToStem = getGemm('global_to_stem');

    const loadBlockGroup = (groupName: string, numHeads: number): TransformerBlockWeights[] => {
      const out: TransformerBlockWeights[] = [];
      let l = 0;
      while (graph.initializers.has(`${groupName}.${l}.norm1.weight`)) {
        const p = `${groupName}.${l}`;
        const rb = getInit(`${p}.rel_bias.weight`).data;
        const relBiasExpanded = new Float32Array(numHeads * NEURAL_NODES * NEURAL_NODES);
        for (let h = 0; h < numHeads; h++) {
          const hBase = h * NEURAL_NODES * NEURAL_NODES;
          for (let i = 0; i < NEURAL_NODES * NEURAL_NODES; i++) {
            relBiasExpanded[hBase + i] = rb[relIdx[i] * numHeads + h];
          }
        }
        out.push({
          norm1: getInit(`${p}.norm1.weight`).data,
          qkv: getMatMulLinear(`/${p}/qkv/MatMul`, `${p}.qkv.weight`),
          qNorm: getInit(`${p}.q_norm.weight`).data,
          kNorm: getInit(`${p}.k_norm.weight`).data,
          proj: getMatMulLinear(`/${p}/proj/MatMul`, `${p}.proj.weight`),
          relBiasExpanded,
          norm2: getInit(`${p}.norm2.weight`).data,
          wGate: getMatMulLinear(`/${p}/ffn/w_gate/MatMul`, `${p}.ffn.w_gate.weight`),
          wUp: getMatMulLinear(`/${p}/ffn/w_up/MatMul`, `${p}.ffn.w_up.weight`),
          wDown: getMatMulLinear(`/${p}/ffn/w_down/MatMul`, `${p}.ffn.w_down.weight`),
          adaln: getGemm(`${p}.adaln`)
        });
        l++;
      }
      return out;
    };

    const isLooped = graph.initializers.has('loop_blocks.0.norm1.weight');
    this.isLooped = isLooped;
    this.loopInjectScale = graph.loopInjectScale ?? 0.25;

    if (isLooped) {
      const firstRelBias = getInit('loop_blocks.0.rel_bias.weight');
      this.numHeads = firstRelBias.dims[1];
      this.headDim = this.dModel / this.numHeads;
      if (!Number.isInteger(this.headDim)) {
        throw new Error(`dModel=${this.dModel} 无法被 numHeads=${this.numHeads} 整除`);
      }
      this.attnScale = 1 / Math.sqrt(this.headDim);
      this.blocks = [];
      this.inBlocks = loadBlockGroup('in_blocks', this.numHeads);
      this.loopBlocks = loadBlockGroup('loop_blocks', this.numHeads);
      this.outBlocks = loadBlockGroup('out_blocks', this.numHeads);
      const lse = getInit('loop_step_emb.weight');
      this.loopStepEmb = lse.data;
      this.maxLoops = lse.dims[0];
      this.activeLoops = Math.max(1, Math.min(graph.defaultLoops ?? 3, this.maxLoops));
      this.numBlocks = this.inBlocks.length + this.loopBlocks.length + this.outBlocks.length;
      this.ffnHidden = this.loopBlocks[0].wGate.outDim;
    } else {
      if (!graph.initializers.has('blocks.0.norm1.weight')) {
        throw new Error('未检测到 Transformer blocks（目前内置引擎支持 transformer 与 looped_transformer）');
      }
      const firstRelBias = getInit('blocks.0.rel_bias.weight');
      this.numHeads = firstRelBias.dims[1];
      this.headDim = this.dModel / this.numHeads;
      if (!Number.isInteger(this.headDim)) {
        throw new Error(`dModel=${this.dModel} 无法被 numHeads=${this.numHeads} 整除`);
      }
      this.attnScale = 1 / Math.sqrt(this.headDim);
      this.blocks = loadBlockGroup('blocks', this.numHeads);
      this.inBlocks = [];
      this.loopBlocks = [];
      this.outBlocks = [];
      this.loopStepEmb = null;
      this.maxLoops = 1;
      this.activeLoops = 1;
      this.numBlocks = this.blocks.length;
      this.ffnHidden = this.blocks[0].wGate.outDim;
    }
    this.finalNorm = getInit('final_norm.weight').data;

    this.polProj = getMatMulLinear('/pol_proj/pol_proj.0/MatMul', 'pol_proj.0.weight', 'pol_proj.0.bias');
    this.polDim = this.polProj.outDim;
    this.fromProj = getMatMulLinear('/from_proj/MatMul', 'from_proj.weight', 'from_proj.bias');
    this.toProj = getMatMulLinear('/to_proj/MatMul', 'to_proj.weight', 'to_proj.bias');
    this.policyEmbedDim = this.fromProj.outDim;
    this.policyScale = 1 / Math.sqrt(this.policyEmbedDim);
    this.fromBias = getMatMulLinear('/from_bias/MatMul', 'from_bias.weight', 'from_bias.bias');
    this.toBias = getMatMulLinear('/to_bias/MatMul', 'to_bias.weight', 'to_bias.bias');
    this.flipHead = getMatMulLinear('/flip_head/MatMul', 'flip_head.weight', 'flip_head.bias');

    const rpb = getInit('rel_policy_bias.weight').data;
    if (rpb.length !== NUM_GRAPH_RELATIONS) {
      throw new Error(`rel_policy_bias 大小异常: ${rpb.length}`);
    }
    this.relPolicyPrior = new Float32Array(NEURAL_NODES * NEURAL_NODES);
    for (let i = 0; i < NEURAL_NODES * NEURAL_NODES; i++) {
      this.relPolicyPrior[i] = rpb[relIdx[i]];
    }

    this.valNode = getMatMulLinear('/val_node/val_node.0/MatMul', 'val_node.0.weight', 'val_node.0.bias');
    this.valNodeDim = this.valNode.outDim;
    this.valFc0 = getGemm('val_fc.0');
    this.valFc2 = getGemm('val_fc.2');
    this.hasDrawHead = graph.initializers.has('draw_head.weight');
    this.drawHead = this.hasDrawHead ? getGemm('draw_head') : null;
    this.actionSpace = this.hasDrawHead ? NEURAL_ACTION_SPACE + 3 : NEURAL_ACTION_SPACE;

    // Allocate reusable scratch buffers
    const N = NEURAL_NODES;
    const D = this.dModel;
    this.tokenInBuf = new Float32Array(N * NEURAL_SPATIAL_CHANNELS);
    this.glInBuf = new Float32Array(this.globalFeatures);
    this.glTmp = new Float32Array(this.globalHidden);
    this.g = new Float32Array(this.globalHidden);
    this.gK = new Float32Array(this.globalHidden);
    this.gStem = new Float32Array(D);
    this.g1 = new Float32Array(D);
    this.b1 = new Float32Array(D);
    this.g2 = new Float32Array(D);
    this.b2 = new Float32Array(D);
    this.x = new Float32Array(N * D);
    this.x0 = new Float32Array(N * D);
    this.h = new Float32Array(N * D);
    this.adalnOut = new Float32Array(D * 4);
    this.qkv = new Float32Array(N * D * 3);
    this.q = new Float32Array(this.numHeads * N * this.headDim);
    this.k = new Float32Array(this.numHeads * N * this.headDim);
    this.v = new Float32Array(this.numHeads * N * this.headDim);
    this.scores = new Float32Array(N);
    this.attnOut = new Float32Array(N * D);
    this.projOut = new Float32Array(N * D);
    this.gateBuf = new Float32Array(N * this.ffnHidden);
    this.upBuf = new Float32Array(N * this.ffnHidden);
    this.ffnOut = new Float32Array(N * D);
    this.pBuf = new Float32Array(N * this.polDim);
    this.fEmb = new Float32Array(N * this.policyEmbedDim);
    this.tEmb = new Float32Array(N * this.policyEmbedDim);
    this.fB = new Float32Array(N);
    this.tB = new Float32Array(N);
    this.flipBuf = new Float32Array(N);
    this.valCat = new Float32Array(N * this.valNodeDim + this.globalHidden);
    this.valHidden = new Float32Array(this.valFc0.outDim);
    this.valScalar = new Float32Array(1);
    this.drawBuf = new Float32Array(3);
  }

  /** Set runtime loop count K (native adaptive difficulty slider for v4 looped_transformer models). */
  setLoops(loops: number): void {
    this.activeLoops = Math.max(1, Math.min(this.maxLoops, Math.round(loops)));
  }

  evaluate(batchSize: number, spatial: Float32Array, globalFeats: Float32Array, loopsOverride?: number): NeuralEvalOutput {
    const outStride = this.actionSpace;
    const policyLogits = new Float32Array(batchSize * outStride);
    const values = new Float32Array(batchSize);
    const effLoops = this.isLooped
      ? Math.max(1, Math.min(this.maxLoops, Math.round(loopsOverride ?? this.activeLoops)))
      : 1;

    const spStride = NEURAL_SPATIAL_CHANNELS * NEURAL_ROWS * NEURAL_COLS;
    const glStride = this.globalFeatures;
    const callerGlStride = batchSize > 0 ? Math.floor(globalFeats.length / batchSize) : glStride;
    const copyGl = Math.min(glStride, callerGlStride);
    const tokenInBuf = this.tokenInBuf;
    const glInBuf = this.glInBuf;

    for (let b = 0; b < batchSize; b++) {
      // Match ONNX FP16 input quantization when the loaded model expects FP16 inputs
      const spBase = b * spStride;
      for (let n = 0; n < NEURAL_NODES; n++) {
        const dstBase = n * NEURAL_SPATIAL_CHANNELS;
        for (let c = 0; c < NEURAL_SPATIAL_CHANNELS; c++) {
          const val = spatial[spBase + c * NEURAL_NODES + n];
          tokenInBuf[dstBase + c] = this.isFp16 ? float16BitsToFloat32(float32ToFloat16Bits(val)) : val;
        }
      }
      const glBase = b * callerGlStride;
      for (let i = 0; i < copyGl; i++) {
        const val = globalFeats[glBase + i];
        glInBuf[i] = this.isFp16 ? float16BitsToFloat32(float32ToFloat16Bits(val)) : val;
      }
      // Zero-pad trailing v4 mutual-draw features (indices 32..34) when caller provides v3 32-dim features
      for (let i = copyGl; i < glStride; i++) {
        glInBuf[i] = 0;
      }

      this.forwardSingle(
        tokenInBuf,
        glInBuf,
        effLoops,
        policyLogits,
        b * outStride,
        values,
        b
      );
    }

    return { policyLogits, values };
  }

  private runBlock(blk: TransformerBlockWeights, gCond: Float32Array): void {
    const N = NEURAL_NODES;
    const D = this.dModel;
    const H = this.numHeads;
    const hd = this.headDim;
    const qkvStride = D * 3;
    const nSq = N * N;
    const g1 = this.g1;
    const b1 = this.b1;
    const g2 = this.g2;
    const b2 = this.b2;

    // AdaLN-Zero conditioning
    linearVec(gCond, 0, blk.adaln, this.adalnOut, 0);
    for (let d = 0; d < D; d++) {
      g1[d] = 1 + 0.25 * Math.tanh(this.adalnOut[d]);
      b1[d] = 0.25 * this.adalnOut[D + d];
      g2[d] = 1 + 0.25 * Math.tanh(this.adalnOut[2 * D + d]);
      b2[d] = 0.25 * this.adalnOut[3 * D + d];
    }

    // Pre-RMSNorm + AdaLN modulation
    for (let n = 0; n < N; n++) {
      const base = n * D;
      rmsNormVec(this.x, base, blk.norm1, D, this.h, base);
      for (let d = 0; d < D; d++) this.h[base + d] = this.h[base + d] * g1[d] + b1[d];
    }

    // QKV projection + QK-Norm -> (H, N, hd)
    linearBatch(this.h, N, blk.qkv, this.qkv);
    for (let n = 0; n < N; n++) {
      const srcBase = n * qkvStride;
      for (let hh = 0; hh < H; hh++) {
        const dstOff = (hh * N + n) * hd;
        const qSrc = srcBase + hh * hd;
        const kSrc = srcBase + D + hh * hd;
        const vSrc = srcBase + 2 * D + hh * hd;
        rmsNormVec(this.qkv, qSrc, blk.qNorm, hd, this.q, dstOff);
        rmsNormVec(this.qkv, kSrc, blk.kNorm, hd, this.k, dstOff);
        for (let d = 0; d < hd; d++) this.v[dstOff + d] = this.qkv[vSrc + d];
      }
    }

    // Multi-head graph-biased self-attention
    this.attnOut.fill(0);
    const rb = blk.relBiasExpanded;
    for (let hh = 0; hh < H; hh++) {
      const headOff = hh * N * hd;
      const rbHead = hh * nSq;
      for (let i = 0; i < N; i++) {
        const qOff = headOff + i * hd;
        const rbRow = rbHead + i * N;
        let maxS = -Infinity;
        for (let j = 0; j < N; j++) {
          const kOff = headOff + j * hd;
          let dot = 0;
          for (let d = 0; d < hd; d++) dot += this.q[qOff + d] * this.k[kOff + d];
          const s = dot * this.attnScale + rb[rbRow + j];
          this.scores[j] = s;
          if (s > maxS) maxS = s;
        }
        let sumExp = 0;
        for (let j = 0; j < N; j++) {
          const e = Math.exp(this.scores[j] - maxS);
          this.scores[j] = e;
          sumExp += e;
        }
        const invSum = 1 / sumExp;
        const outBase = i * D + hh * hd;
        for (let j = 0; j < N; j++) {
          const w = this.scores[j] * invSum;
          const vOff = headOff + j * hd;
          for (let d = 0; d < hd; d++) this.attnOut[outBase + d] += w * this.v[vOff + d];
        }
      }
    }

    // Attention residual
    linearBatch(this.attnOut, N, blk.proj, this.projOut);
    for (let i = 0; i < N * D; i++) this.x[i] += this.projOut[i];

    // FFN Pre-RMSNorm + AdaLN modulation
    for (let n = 0; n < N; n++) {
      const base = n * D;
      rmsNormVec(this.x, base, blk.norm2, D, this.h, base);
      for (let d = 0; d < D; d++) this.h[base + d] = this.h[base + d] * g2[d] + b2[d];
    }

    // SwiGLU FFN + residual
    linearBatch(this.h, N, blk.wGate, this.gateBuf);
    linearBatch(this.h, N, blk.wUp, this.upBuf);
    for (let i = 0; i < N * this.ffnHidden; i++) {
      this.gateBuf[i] = silu(this.gateBuf[i]) * this.upBuf[i];
    }
    linearBatch(this.gateBuf, N, blk.wDown, this.ffnOut);
    for (let i = 0; i < N * D; i++) this.x[i] += this.ffnOut[i];
  }

  private forwardSingle(
    tokensRaw: Float32Array,
    globalRaw: Float32Array,
    effLoops: number,
    policyOut: Float32Array,
    polOutOff: number,
    valOut: Float32Array,
    valOutIdx: number
  ): void {
    const N = NEURAL_NODES;
    const D = this.dModel;

    // 1. Global encoder MLP
    linearVec(globalRaw, 0, this.globalEnc0, this.glTmp, 0);
    for (let i = 0; i < this.glTmp.length; i++) this.glTmp[i] = silu(this.glTmp[i]);
    linearVec(this.glTmp, 0, this.globalEnc2, this.g, 0);
    for (let i = 0; i < this.g.length; i++) this.g[i] = silu(this.g[i]);

    // 2. Token embedding + pos_emb + global_to_stem
    linearVec(this.g, 0, this.globalToStem, this.gStem, 0);
    linearBatch(tokensRaw, N, this.tokenIn, this.x);
    for (let n = 0; n < N; n++) {
      const base = n * D;
      for (let d = 0; d < D; d++) {
        this.x[base + d] += this.posEmb[base + d] + this.gStem[d];
      }
    }

    // 3. Transformer trunk (legacy sequential v3 OR recurrent looped v4)
    if (this.isLooped) {
      for (let l = 0; l < this.inBlocks.length; l++) {
        this.runBlock(this.inBlocks[l], this.g);
      }
      this.x0.set(this.x);
      const lse = this.loopStepEmb!;
      const gh = this.globalHidden;
      const inj = this.loopInjectScale;
      for (let k = 0; k < effLoops; k++) {
        const embOff = k * gh;
        for (let i = 0; i < gh; i++) this.gK[i] = this.g[i] + lse[embOff + i];
        for (let i = 0; i < N * D; i++) this.x[i] += inj * this.x0[i];
        for (let l = 0; l < this.loopBlocks.length; l++) {
          this.runBlock(this.loopBlocks[l], this.gK);
        }
      }
      for (let l = 0; l < this.outBlocks.length; l++) {
        this.runBlock(this.outBlocks[l], this.g);
      }
    } else {
      for (let l = 0; l < this.blocks.length; l++) {
        this.runBlock(this.blocks[l], this.g);
      }
    }

    // 4. Final RMSNorm
    for (let n = 0; n < N; n++) {
      rmsNormVec(this.x, n * D, this.finalNorm, D, this.h, n * D);
    }

    // 5. Factored Policy Head + Graph Relation Prior
    linearBatch(this.h, N, this.polProj, this.pBuf);
    for (let i = 0; i < this.pBuf.length; i++) this.pBuf[i] = silu(this.pBuf[i]);
    linearBatch(this.pBuf, N, this.fromProj, this.fEmb);
    linearBatch(this.pBuf, N, this.toProj, this.tEmb);
    linearBatch(this.pBuf, N, this.fromBias, this.fB);
    linearBatch(this.pBuf, N, this.toBias, this.tB);
    linearBatch(this.pBuf, N, this.flipHead, this.flipBuf);

    const pd = this.policyEmbedDim;
    const pScale = this.policyScale;
    for (let a = 0; a < N; a++) {
      const fBase = a * pd;
      const fb = this.fB[a];
      const rowBase = a * N;
      for (let b = 0; b < N; b++) {
        if (a === b) {
          policyOut[polOutOff + rowBase + b] = this.flipBuf[a];
          continue;
        }
        const tBase = b * pd;
        let dot = 0;
        for (let d = 0; d < pd; d++) dot += this.fEmb[fBase + d] * this.tEmb[tBase + d];
        policyOut[polOutOff + rowBase + b] =
          dot * pScale + fb + this.tB[b] + this.relPolicyPrior[rowBase + b];
      }
    }

    // 6. Value Head
    linearBatch(this.h, N, this.valNode, this.valCat);
    const valNodeTotal = N * this.valNodeDim;
    for (let i = 0; i < valNodeTotal; i++) this.valCat[i] = silu(this.valCat[i]);
    for (let i = 0; i < this.globalHidden; i++) this.valCat[valNodeTotal + i] = this.g[i];

    linearVec(this.valCat, 0, this.valFc0, this.valHidden, 0);
    for (let i = 0; i < this.valHidden.length; i++) this.valHidden[i] = silu(this.valHidden[i]);
    linearVec(this.valHidden, 0, this.valFc2, this.valScalar, 0);
    valOut[valOutIdx] = Math.tanh(this.valScalar[0]);
    if (this.drawHead) {
      linearVec(this.valHidden, 0, this.drawHead, this.drawBuf, 0);
      policyOut[polOutOff + NEURAL_ACTION_SPACE] = this.drawBuf[0];
      policyOut[polOutOff + NEURAL_ACTION_SPACE + 1] = this.drawBuf[1];
      policyOut[polOutOff + NEURAL_ACTION_SPACE + 2] = this.drawBuf[2];
    }
  }
}
