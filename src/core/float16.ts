// Shared IEEE-754 float32 <-> float16 conversion helpers for FP16 ONNX models in Browser & Node.js

const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);

export function float32ToFloat16Bits(val: number): number {
  f32View[0] = val;
  const x = u32View[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >>> (1 - exp);
    return sign | ((mant + 0x00001000) >>> 13);
  }
  if (exp >= 31) {
    return sign | 0x7c00;
  }
  return sign | (exp << 10) | ((mant + 0x00001000) >>> 13);
}

export function float16BitsToFloat32(h: number): number {
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;

  if (exp === 0) {
    if (mant === 0) {
      u32View[0] = sign;
      return f32View[0];
    }
    let e = -14;
    let m = mant;
    while ((m & 0x0400) === 0) {
      m <<= 1;
      e--;
    }
    m &= 0x03ff;
    u32View[0] = sign | ((e + 127) << 23) | (m << 13);
    return f32View[0];
  }
  if (exp === 31) {
    u32View[0] = sign | 0x7f800000 | (mant << 13);
    return f32View[0];
  }
  u32View[0] = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  return f32View[0];
}

export function toFloat16Array(src: Float32Array): Uint16Array {
  const dst = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) {
    dst[i] = float32ToFloat16Bits(src[i]);
  }
  return dst;
}

export function toFloat32Array(data: unknown): Float32Array {
  if (data instanceof Float32Array) return data;
  if (data instanceof Uint16Array) {
    const out = new Float32Array(data.length);
    for (let i = 0; i < data.length; i++) out[i] = float16BitsToFloat32(data[i]);
    return out;
  }
  if (ArrayBuffer.isView(data)) {
    const arr = data as unknown as ArrayLike<number>;
    const out = new Float32Array(arr.length);
    for (let i = 0; i < arr.length; i++) out[i] = Number(arr[i]);
    return out;
  }
  return new Float32Array(0);
}
