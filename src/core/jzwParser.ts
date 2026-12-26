/**
 * Zero-dependency parser for compact `JZW1` binary model weights
 * exported by `junqi-zero/python/junqi_zero/export_jzw.py`.
 *
 * Supports FP16 (dtype=0), row-symmetric INT8 (dtype=1), and packed
 * row-symmetric INT4 (dtype=2, low nibble first, offset +8 -> signed -7..+7).
 */

import { float16BitsToFloat32 } from './float16';

export const ONNX_FLOAT = 1;
export const ONNX_FLOAT16 = 10;

export interface ParsedTensor {
  name: string;
  dims: number[];
  dataType: number;
  data: Float32Array;
}

export interface ParsedOnnxGraph {
  inputIsFp16: boolean;
  initializers: Map<string, ParsedTensor>;
  /** Maps ONNX MatMul node name (e.g. "/blocks.0/qkv/MatMul") -> initializer name */
  matMulWeights: Map<string, string>;
  /** Optional metadata present in compact JZW1 binary files */
  defaultLoops?: number;
  loopInjectScale?: number;
  quantLabel?: string;
}

const JZW_MAGIC = [0x4a, 0x5a, 0x57, 0x31]; // "JZW1"
const utf8Decoder = new TextDecoder('utf-8');

export function isJzwBuffer(buffer: ArrayBuffer): boolean {
  if (buffer.byteLength < 16) return false;
  const u8 = new Uint8Array(buffer, 0, 4);
  return u8[0] === JZW_MAGIC[0] && u8[1] === JZW_MAGIC[1] && u8[2] === JZW_MAGIC[2] && u8[3] === JZW_MAGIC[3];
}

/**
 * Decodes a `JZW1` binary buffer into the canonical `[outDim, inDim]` tensor map
 * consumed by `JunqiTransformer`.
 */
export function parseJzwGraph(buffer: ArrayBuffer): ParsedOnnxGraph {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  const version = view.getUint32(4, true);
  if (version !== 1) throw new Error(`不支持的 JZW 版本: ${version}`);
  const tensorCount = view.getUint32(8, true);
  const metaLen = view.getUint32(12, true);
  let pos = 16;
  const metaJson = utf8Decoder.decode(bytes.subarray(pos, pos + metaLen));
  pos += metaLen;
  const meta = JSON.parse(metaJson) as {
    defaultLoops?: number;
    loopInjectScale?: number;
    quant?: string;
  };

  const initializers = new Map<string, ParsedTensor>();
  for (let i = 0; i < tensorCount; i++) {
    const nameLen = view.getUint16(pos, true);
    pos += 2;
    const name = utf8Decoder.decode(bytes.subarray(pos, pos + nameLen));
    pos += nameLen;
    const dtype = bytes[pos++];
    const ndim = bytes[pos++];
    const dims: number[] = [];
    let numel = 1;
    for (let d = 0; d < ndim; d++) {
      const dim = view.getUint16(pos, true);
      pos += 2;
      dims.push(dim);
      numel *= dim;
    }

    if (dtype === 0) {
      const data = new Float32Array(numel);
      for (let k = 0; k < numel; k++) {
        data[k] = float16BitsToFloat32(view.getUint16(pos + k * 2, true));
      }
      pos += numel * 2;
      initializers.set(name, { name, dims, dataType: ONNX_FLOAT16, data });
    } else if (dtype === 1) {
      if (dims.length !== 2) throw new Error(`JZW INT8 仅支持 2D 矩阵: ${name}`);
      const [rows, cols] = dims;
      const data = new Float32Array(rows * cols);
      const scalesPos = pos;
      pos += rows * 2;
      const qPos = pos;
      pos += rows * cols;
      for (let r = 0; r < rows; r++) {
        const s = float16BitsToFloat32(view.getUint16(scalesPos + r * 2, true));
        const rOff = r * cols;
        for (let c = 0; c < cols; c++) {
          const raw = bytes[qPos + rOff + c];
          const signed = raw > 127 ? raw - 256 : raw;
          data[rOff + c] = signed * s;
        }
      }
      initializers.set(name, { name, dims, dataType: ONNX_FLOAT, data });
    } else if (dtype === 2) {
      if (dims.length !== 2) throw new Error(`JZW INT4 仅支持 2D 矩阵: ${name}`);
      const [rows, cols] = dims;
      const numel2 = rows * cols;
      const packedLen = (numel2 + 1) >>> 1;
      const data = new Float32Array(numel2);
      const scalesPos = pos;
      pos += rows * 2;
      const pPos = pos;
      pos += packedLen;
      for (let r = 0; r < rows; r++) {
        const s = float16BitsToFloat32(view.getUint16(scalesPos + r * 2, true));
        const rOff = r * cols;
        for (let c = 0; c < cols; c++) {
          const flat = rOff + c;
          const packedByte = bytes[pPos + (flat >>> 1)];
          const nib = (flat & 1) === 0 ? packedByte & 0x0f : (packedByte >>> 4) & 0x0f;
          data[flat] = (nib - 8) * s;
        }
      }
      initializers.set(name, { name, dims, dataType: ONNX_FLOAT, data });
    } else {
      throw new Error(`未知 JZW dtype=${dtype} (${name})`);
    }
  }

  return {
    inputIsFp16: false,
    initializers,
    matMulWeights: new Map(),
    defaultLoops: typeof meta.defaultLoops === 'number' ? meta.defaultLoops : undefined,
    loopInjectScale: typeof meta.loopInjectScale === 'number' ? meta.loopInjectScale : undefined,
    quantLabel: meta.quant === 'int4' ? 'INT4' : meta.quant === 'int8' ? 'INT8' : 'FP16'
  };
}
