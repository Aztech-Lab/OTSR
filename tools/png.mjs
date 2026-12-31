// PNG and PNM (P5 / P6) without dependencies, for the command line: 8-bit RGBA in, RGB out.
import zlib from 'node:zlib';

const SIG = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

/** PNG or binary PNM bytes -> { W, H, rgba (Uint8Array) }. Like the app, alpha is ignored: the stored colours count. */
export function decodeImage(buf) {
  if (buf.length > 8 && buf.subarray(0, 8).equals(SIG)) return decodePng(buf);
  if (buf[0] === 0x50 && (buf[1] === 0x35 || buf[1] === 0x36)) return decodePnm(buf);
  throw new Error('only PNG and binary PNM (P5, P6) can be read; convert first, e.g.  magick photo.jpg png:- | otsr - -o out.png');
}

function decodePnm(buf) {
  const v = [];
  let p = 2;
  while (v.length < 3) {
    while (/\s/.test(String.fromCharCode(buf[p]))) p++;
    if (buf[p] === 0x23) { while (buf[p] !== 10) p++; continue; }
    let s = '';
    while (p < buf.length && !/\s/.test(String.fromCharCode(buf[p]))) s += String.fromCharCode(buf[p++]);
    v.push(Number(s));
  }
  p++;
  const [W, H, max] = v, n = buf[1] === 0x36 ? 3 : 1, two = max > 255, rgba = new Uint8Array(W * H * 4).fill(255);
  if (!(W > 0 && H > 0 && max > 0) || buf.length < p + W * H * n * (two ? 2 : 1)) throw new Error('damaged PNM file');
  const at = (i) => Math.round(((two ? buf.readUInt16BE(p + 2 * i) : buf[p + i]) / max) * 255);
  for (let i = 0; i < W * H; i++) for (let k = 0; k < 3; k++) rgba[4 * i + k] = at(i * n + (n === 3 ? k : 0));
  return { W, H, rgba };
}

function decodePng(buf) {
  let p = 8, head = null, palette = null;
  const data = [];
  while (p + 8 <= buf.length) {
    const len = buf.readUInt32BE(p), type = buf.toString('latin1', p + 4, p + 8), d = buf.subarray(p + 8, p + 8 + len);
    if (type === 'IHDR') head = { W: d.readUInt32BE(0), H: d.readUInt32BE(4), bits: d[8], color: d[9], interlace: d[12] };
    if (type === 'PLTE') palette = d;
    if (type === 'IDAT') data.push(d);
    if (type === 'IEND') break;
    p += 12 + len;
  }
  if (!head || !data.length || !(head.color in CHANNELS)) throw new Error('damaged PNG file');
  const { W, H, bits, color } = head, n = CHANNELS[color], bpp = Math.max(1, (n * bits) >> 3), raw = zlib.inflateSync(Buffer.concat(data)), rgba = new Uint8Array(W * H * 4).fill(255);
  const max = (1 << Math.min(bits, 8)) - 1;
  let o = 0;
  // Adam7 passes, or the whole picture as one pass
  const passes = head.interlace ? [[0, 0, 8, 8], [4, 0, 8, 8], [0, 4, 4, 8], [2, 0, 4, 4], [0, 2, 2, 4], [1, 0, 2, 2], [0, 1, 1, 2]] : [[0, 0, 1, 1]];
  for (const [x0, y0, dx, dy] of passes) {
    const w = Math.ceil((W - x0) / dx), h = Math.ceil((H - y0) / dy);
    if (w <= 0 || h <= 0) continue;
    const stride = Math.ceil((w * n * bits) / 8);
    let prev = new Uint8Array(stride);
    for (let y = 0; y < h; y++) {
      const f = raw[o++], row = raw.subarray(o, o + stride);
      if (row.length < stride) throw new Error('damaged PNG file');
      o += stride;
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? row[i - bpp] : 0, b = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
        if (f === 1) row[i] += a;
        else if (f === 2) row[i] += b;
        else if (f === 3) row[i] += (a + b) >> 1;
        else if (f === 4) { const q = a + b - c, pa = Math.abs(q - a), pb = Math.abs(q - b), pc = Math.abs(q - c); row[i] += pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      }
      prev = row;
      const at = (i) => (bits === 8 ? row[i] : bits === 16 ? row[2 * i] : (row[(i * bits) >> 3] >> (8 - bits - ((i * bits) & 7))) & max);
      for (let x = 0; x < w; x++) {
        const t = 4 * ((y0 + y * dy) * W + x0 + x * dx);
        for (let k = 0; k < 3; k++) rgba[t + k] = color === 3 ? palette[3 * at(x) + k] : n >= 3 ? at(x * n + k) : bits < 8 ? Math.round((at(x * n) / max) * 255) : at(x * n);
      }
    }
  }
  return { W, H, rgba };
}

/** 8-bit RGBA -> PNG (RGB, 8 bit). */
export function encodePng(rgba, W, H) {
  const stride = W * 3, raw = Buffer.allocUnsafe((stride + 1) * H);
  for (let y = 0; y < H; y++) {
    let o = y * (stride + 1);
    raw[o++] = 1; // the "sub" filter
    for (let x = 0; x < W; x++) for (let k = 0; k < 3; k++) { const s = 4 * (y * W + x) + k; raw[o++] = rgba[s] - (x ? rgba[s - 4] : 0); }
  }
  const chunk = (type, d) => {
    const b = Buffer.allocUnsafe(12 + d.length);
    b.writeUInt32BE(d.length, 0);
    b.write(type, 4, 'latin1');
    d.copy(b, 8);
    b.writeUInt32BE(zlib.crc32(b.subarray(4, 8 + d.length)), 8 + d.length);
    return b;
  };
  const head = Buffer.alloc(13);
  head.writeUInt32BE(W, 0);
  head.writeUInt32BE(H, 4);
  head[8] = 8;
  head[9] = 2;
  return Buffer.concat([SIG, chunk('IHDR', head), chunk('IDAT', zlib.deflateSync(raw, { level: 6 })), chunk('IEND', Buffer.alloc(0))]);
}
