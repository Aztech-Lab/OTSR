// The PNG / PNM code of the command line (tools/png.mjs).
import { deflateSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';
// @ts-expect-error plain JavaScript module
import { decodeImage, encodePng } from '../../tools/png.mjs';

const W = 13, H = 7;
const rgba = Uint8Array.from({ length: W * H * 4 }, (_, i) => (i % 4 === 3 ? 255 : (i * 37 + (i >> 5) * 11) & 255));

describe('png', () => {
  it('survives a round trip', () => {
    const d = decodeImage(encodePng(rgba, W, H));
    expect([d.W, d.H]).toEqual([W, H]);
    expect(Buffer.from(d.rgba).equals(Buffer.from(rgba))).toBe(true);
  });
  it('undoes every row filter', () => {
    const n = 3, stride = W * n, px = (x: number, y: number, k: number) => (x < 0 || y < 0 ? 0 : rgba[4 * (y * W + x) + k]);
    const raw = Buffer.alloc((stride + 1) * H);
    for (let y = 0; y < H; y++) {
      const f = y % 5;
      raw[y * (stride + 1)] = f;
      for (let x = 0; x < W; x++) for (let k = 0; k < n; k++) {
        const a = px(x - 1, y, k), b = px(x, y - 1, k), c = x > 0 && y > 0 ? px(x - 1, y - 1, k) : 0, q = a + b - c;
        const pa = Math.abs(q - a), pb = Math.abs(q - b), pc = Math.abs(q - c), paeth = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        raw[y * (stride + 1) + 1 + x * n + k] = px(x, y, k) - [0, a, b, (a + b) >> 1, paeth][f];
      }
    }
    const good: Buffer = encodePng(rgba, W, H), z = deflateSync(raw), len = Buffer.alloc(4);
    len.writeUInt32BE(z.length);
    const file = Buffer.concat([good.subarray(0, 33), len, Buffer.from('IDAT'), z, Buffer.alloc(4), good.subarray(good.length - 12)]);
    expect(Buffer.from(decodeImage(file).rgba).equals(Buffer.from(rgba))).toBe(true);
  });
  it('reads PNM and refuses the rest', () => {
    const d = decodeImage(Buffer.concat([Buffer.from('P6\n# note\n2 1\n255\n'), Buffer.from([1, 2, 3, 4, 5, 6])]));
    expect([...d.rgba]).toEqual([1, 2, 3, 255, 4, 5, 6, 255]);
    expect(() => decodeImage(Buffer.from('GIF89a........'))).toThrow(/PNG/);
  });
});
