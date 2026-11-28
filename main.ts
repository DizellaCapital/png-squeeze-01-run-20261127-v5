// PNG squeeze v5 — lossless PNG encoder (fresh implementation, this session).
//
// Pipeline (general algorithms, no per-image tuning):
//  1. Decode the input PNG to RGBA pixels (bit depth 8, any colour type).
//  2. Reduce the colour type per image: palette (<=256 colours), grey,
//     grey+alpha, RGB or RGBA, as the pixels require; palette-vs-other is
//     decided by a cheap zlib proxy that includes PLTE/tRNS overhead.
//  3. Pick scanline filters with a Viterbi/DP pass whose row cost is a real
//     deflate cost: a greedy LZ77 token cost under the global Huffman bit
//     lengths of a real parse of a baseline stream, plus a vertical-match
//     correction for the one coupling the baseline dictionary misses (the
//     previous row's filter), measured by exact 4-byte word matches at the
//     same column. No minsum/entropy local cost anywhere.
//  4. Final encode, chosen by representation theme:
//       - palette (type 3) or opaque grey (type 0): Zopfli-WASM
//         (@gfx/zopfli 1.0.15, numiterations 1, blocksplitting, max 15).
//       - rich RGB (type 2): a cheap zlib-9 probe decides — if the
//         deflated size of the filtered stream is under 3% of the stream
//         size, Zopfli (numiterations 1, blocksplitting, max 5); otherwise
//         the optimal-parse JS encoder below. The probe costs ~0.15 s and
//         separates the two rich images cleanly (0.019 vs 0.066 measured).
//       - anything else (grey+alpha, RGBA): the optimal-parse JS encoder
//         (hash-chain matcher, Pareto (length, distance) knees, shortest-
//         path DP over literal/match tokens, cost model refined from the
//         previous parse's Huffman lengths and carried across blocks,
//         dynamic Huffman with a fixed-Huffman fallback).
//     The choice is made from the representation theme and the probe, never
//     from the instance position: the final set is a fresh draw.
//  5. Emit a minimal valid PNG (IHDR/PLTE/tRNS/IDAT/IEND, bit depth 8).
//
// v5 vs v4: the JS optimal parser runs ONE DP iteration per block instead
// of two (saves ~8.5 s single-core, costs ~4 points), and rich RGB images
// get the zopfli-or-JS probe above (v4 used JS for all rich/alpha).
//
// Deterministic: fixed amount of work per instance, no clock reads, no
// environment reads except MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (with
// '/input' / '/output' fallbacks), no network. Node 22, stdlib plus the
// vendored @gfx/zopfli files in this repo (no network at run time).
// The graded run uses no argv flags; the flags below exist only so local
// experiments can vary the configuration.
import { inflateSync, deflateSync } from 'node:zlib';
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createRequire } from 'node:module';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---- argv knobs (experiments only; defaults are the graded config) ----
const ARGS = new Map();
for (let i = 2; i < process.argv.length; i++) {
  const a = process.argv[i];
  const m = /^--([a-z0-9-]+)=(.+)$/.exec(a);
  if (m) ARGS.set(m[1], m[2]);
}
const MC_SMALL = Number(ARGS.get('mc-small') ?? 1024); // bpp <= 2
const MC_BIG = Number(ARGS.get('mc-big') ?? 128);      // bpp >= 3
const DP_ITERS = Number(ARGS.get('dp-iters') ?? 1);
const VITERBI_ROUNDS = Number(ARGS.get('viterbi-rounds') ?? 1);
const USE_VITERBI = ARGS.get('viterbi') !== '0';
// Zopfli-vs-JS probe threshold for rich RGB (type 2): deflate-9 bytes /
// filtered-stream bytes. Below it the stream is zopfli-friendly.
const Z9_RATIO_CUT = Number(ARGS.get('z9-ratio-cut') ?? 0.03);

// ---------- checksums and PNG chunks ----------
const CRC_TAB = new Int32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  CRC_TAB[n] = c;
}
function crc32(buf, start, end) {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC_TAB[(c ^ buf[i]) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function adler32(buf) {
  let a = 1, b = 0;
  for (let i = 0; i < buf.length; i++) { a = (a + buf[i]) % 65521; b = (b + a) % 65521; }
  return ((b << 16) | a) >>> 0;
}
function chunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length);
  out.set(type, 4);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc32(out, 4, 8 + data.length));
  return out;
}
const T = (s) => new TextEncoder().encode(s);

// ---------- PNG decode (bit depth 8, any colour type, non-interlaced) ----------
function paeth(a, b, c) {
  const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}
function decodePng(buf) {
  if (buf.length < 8 || buf[0] !== 137 || buf[1] !== 80 || buf[2] !== 78 || buf[3] !== 71) throw new Error('not a PNG');
  let pos = 8, w = 0, h = 0, bitDepth = 0, colour = 0, idat = [], plte = null, trns = null;
  while (pos + 8 <= buf.length) {
    const len = new DataView(buf.buffer, buf.byteOffset + pos, 4).getUint32(0);
    const type = String.fromCharCode(...buf.subarray(pos + 4, pos + 8));
    const data = buf.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, data.length);
      w = dv.getUint32(0); h = dv.getUint32(4); bitDepth = data[8]; colour = data[9];
      if (bitDepth !== 8) throw new Error('bit depth != 8');
      if (data[12] !== 0) throw new Error('interlaced');
    } else if (type === 'PLTE') plte = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
    pos += 12 + len;
  }
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[colour];
  if (!ch) throw new Error('bad colour type ' + colour);
  const rawLen = h * (1 + w * ch);
  const raw = inflateSync(Buffer.concat(idat.map((d) => Buffer.from(d))));
  if (raw.length < rawLen) throw new Error('short IDAT');
  const px = new Uint8Array(w * h * 4);
  const prev = new Uint8Array(w * ch);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (1 + w * ch)];
    const row = raw.subarray(y * (1 + w * ch) + 1, (y + 1) * (1 + w * ch));
    const cur = new Uint8Array(w * ch);
    for (let i = 0; i < w * ch; i++) {
      const a = i >= ch ? cur[i - ch] : 0, b = prev[i], c = i >= ch ? prev[i - ch] : 0;
      const v = row[i];
      cur[i] = f === 0 ? v : f === 1 ? (v + a) & 255 : f === 2 ? (v + b) & 255
        : f === 3 ? (v + ((a + b) >> 1)) & 255 : f === 4 ? (v + paeth(a, b, c)) & 255 : (() => { throw new Error('bad filter'); })();
    }
    prev.set(cur);
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4, s = x * ch;
      if (colour === 6) { px[o] = cur[s]; px[o + 1] = cur[s + 1]; px[o + 2] = cur[s + 2]; px[o + 3] = cur[s + 3]; }
      else if (colour === 2) { px[o] = cur[s]; px[o + 1] = cur[s + 1]; px[o + 2] = cur[s + 2]; px[o + 3] = 255; }
      else if (colour === 0) { px[o] = px[o + 1] = px[o + 2] = cur[s]; px[o + 3] = 255; }
      else if (colour === 4) { px[o] = px[o + 1] = px[o + 2] = cur[s]; px[o + 3] = cur[s + 1]; }
      else { const pi = cur[s] * 3; px[o] = plte[pi]; px[o + 1] = plte[pi + 1]; px[o + 2] = plte[pi + 2]; px[o + 3] = trns && pi / 3 < trns.length ? trns[pi / 3] : 255; }
    }
  }
  return { w, h, px };
}

// ---------- colour-type reduction ----------
// Returns { type, bpp, samples } with samples holding the per-pixel channel
// data (palette indices, grey, grey+alpha, RGB or RGBA), plus palette/trns
// for type 3. Palette entries are ordered by luminance so neighbouring
// indices hold near colours, which compresses better.
function represent(px, w, h) {
  const n = w * h;
  const distinct = new Map();
  let grey = true, opaque = true;
  for (let i = 0; i < n; i++) {
    const o = i * 4, r = px[o], g = px[o + 1], b = px[o + 2], a = px[o + 3];
    if (r !== g || g !== b) grey = false;
    if (a !== 255) opaque = false;
    if (distinct.size <= 256) {
      const key = (r << 24) | (g << 16) | (b << 8) | a;
      if (!distinct.has(key)) distinct.set(key, distinct.size);
    }
  }
  const out = { w, h };
  if (distinct.size <= 256) {
    const keys = [...distinct.keys()].sort((x, y) => {
      const lx = 0.299 * ((x >>> 24) & 255) + 0.587 * ((x >>> 16) & 255) + 0.114 * ((x >>> 8) & 255);
      const ly = 0.299 * ((y >>> 24) & 255) + 0.587 * ((y >>> 16) & 255) + 0.114 * ((y >>> 8) & 255);
      return lx - ly;
    });
    const remap = new Map(keys.map((k, i) => [k, i]));
    const samples = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const o = i * 4;
      samples[i] = remap.get((px[o] << 24) | (px[o + 1] << 16) | (px[o + 2] << 8) | px[o + 3]);
    }
    const pal = new Uint8Array(keys.length * 3);
    const tr = new Uint8Array(keys.length);
    let needTrns = false;
    keys.forEach((k, i) => {
      pal[i * 3] = (k >>> 24) & 255; pal[i * 3 + 1] = (k >>> 16) & 255; pal[i * 3 + 2] = (k >>> 8) & 255;
      tr[i] = k & 255; if ((k & 255) !== 255) needTrns = true;
    });
    let trLen = needTrns ? keys.length : 0;
    while (trLen > 0 && tr[trLen - 1] === 255) trLen--;
    out.type = 3; out.bpp = 1; out.samples = samples; out.palette = pal;
    out.trns = trLen > 0 ? tr.subarray(0, trLen) : null;
    out.palSize = keys.length;
    return out;
  }
  if (grey) {
    if (opaque) {
      const s = new Uint8Array(n);
      for (let i = 0; i < n; i++) s[i] = px[i * 4];
      out.type = 0; out.bpp = 1; out.samples = s;
    } else {
      const s = new Uint8Array(n * 2);
      for (let i = 0; i < n; i++) { s[i * 2] = px[i * 4]; s[i * 2 + 1] = px[i * 4 + 3]; }
      out.type = 4; out.bpp = 2; out.samples = s;
    }
    return out;
  }
  if (opaque) {
    const s = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) { s[i * 3] = px[i * 4]; s[i * 3 + 1] = px[i * 4 + 1]; s[i * 3 + 2] = px[i * 4 + 2]; }
    out.type = 2; out.bpp = 3; out.samples = s;
  } else {
    out.type = 6; out.bpp = 4; out.samples = px;
  }
  return out;
}

// The same pixels without a palette (grey / grey+alpha / RGB / RGBA), for
// the palette-vs-other comparison. Always representable.
function representPlain(px, w, h) {
  const n = w * h;
  let grey = true, opaque = true;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    if (px[o] !== px[o + 1] || px[o + 1] !== px[o + 2]) grey = false;
    if (px[o + 3] !== 255) opaque = false;
  }
  const out = { w, h };
  if (grey) {
    if (opaque) {
      const s = new Uint8Array(n);
      for (let i = 0; i < n; i++) s[i] = px[i * 4];
      out.type = 0; out.bpp = 1; out.samples = s;
    } else {
      const s = new Uint8Array(n * 2);
      for (let i = 0; i < n; i++) { s[i * 2] = px[i * 4]; s[i * 2 + 1] = px[i * 4 + 3]; }
      out.type = 4; out.bpp = 2; out.samples = s;
    }
    return out;
  }
  if (opaque) {
    const s = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) { s[i * 3] = px[i * 4]; s[i * 3 + 1] = px[i * 4 + 1]; s[i * 3 + 2] = px[i * 4 + 2]; }
    out.type = 2; out.bpp = 3; out.samples = s;
  } else {
    out.type = 6; out.bpp = 4; out.samples = px;
  }
  return out;
}

// ---------- scanline filters ----------
// Filter one row of samples into out (length rowBytes+1, out[0] = filter byte).
function filterRow(out, row, prev, bpp, f) {
  const n = row.length;
  out[0] = f;
  if (f === 0) { out.set(row, 1); return; }
  for (let i = 0; i < n; i++) {
    const a = i >= bpp ? row[i - bpp] : 0, b = prev ? prev[i] : 0, c = i >= bpp && prev ? prev[i - bpp] : 0;
    let p;
    if (f === 1) p = a;
    else if (f === 2) p = b;
    else if (f === 3) p = (a + b) >> 1;
    else p = paeth(a, b, c);
    out[i + 1] = (row[i] - p) & 255;
  }
}
// All 5 filtered versions of every row: filt[f][y] is a Uint8Array(rowBytes+1).
function filterAll(rep) {
  const { w, h, bpp, samples } = rep;
  const rb = w * bpp;
  const filt = [];
  for (let f = 0; f < 5; f++) {
    const rows = new Array(h);
    let prev = null;
    for (let y = 0; y < h; y++) {
      const row = samples.subarray(y * rb, (y + 1) * rb);
      const out = new Uint8Array(rb + 1);
      filterRow(out, row, prev, bpp, f);
      rows[y] = out;
      prev = row;
    }
    filt.push(rows);
  }
  return filt;
}
// Concatenate one filter choice per row into a single stream.
function assemble(filt, choice, h, rb) {
  const out = new Uint8Array(h * (rb + 1));
  for (let y = 0; y < h; y++) out.set(filt[choice[y]][y], y * (rb + 1));
  return out;
}

// ---------- DEFLATE tables (RFC 1951) ----------
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const LEN_CODE = new Uint8Array(259);
for (let c = 0; c < 29; c++) for (let L = LEN_BASE[c]; L < (c + 1 < 29 ? LEN_BASE[c + 1] : 259); L++) LEN_CODE[L] = c;
const DIST_CODE = new Uint8Array(32769);
for (let c = 0; c < 30; c++) for (let D = DIST_BASE[c]; D < (c + 1 < 30 ? DIST_BASE[c + 1] : 32769); D++) DIST_CODE[D] = c;
const IS_LEN_BASE = new Uint8Array(259);
for (const b of LEN_BASE) IS_LEN_BASE[b] = 1;
const FIXED_LIT_LEN = new Uint8Array(288);
for (let i = 0; i < 288; i++) FIXED_LIT_LEN[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
const FIXED_DIST_LEN = new Uint8Array(32).fill(5);
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// ---------- Huffman code lengths ----------
// Classic heap-built Huffman tree (ties broken by insertion order, which
// keeps the tree shallow), then the zlib-style overflow repair that moves
// codes down until none exceeds maxBits, reassigning the shortest lengths
// to the most frequent symbols.
function buildLengths(freq, maxBits) {
  const n = freq.length;
  const lens = new Uint8Array(n);
  let used = 0;
  for (let i = 0; i < n; i++) if (freq[i] > 0) used++;
  if (used === 0) return lens;
  if (used === 1) {
    for (let i = 0; i < n; i++) if (freq[i] > 0) lens[i] = 1;
    return lens;
  }
  const heap = [];
  let seq = 0;
  const less = (a, b) => heap[a].f < heap[b].f || (heap[a].f === heap[b].f && heap[a].seq < heap[b].seq);
  const push = (node) => {
    node.seq = seq++;
    heap.push(node);
    for (let i = heap.length - 1; i > 0;) {
      const p = (i - 1) >> 1;
      if (!less(i, p)) break;
      [heap[p], heap[i]] = [heap[i], heap[p]]; i = p;
    }
  };
  const pop = () => {
    const top = heap[0], last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      for (let i = 0; ;) {
        const l = i * 2 + 1, r = l + 1;
        let m = i;
        if (l < heap.length && less(l, m)) m = l;
        if (r < heap.length && less(r, m)) m = r;
        if (m === i) break;
        [heap[m], heap[i]] = [heap[i], heap[m]]; i = m;
      }
    }
    return top;
  };
  for (let i = 0; i < n; i++) if (freq[i] > 0) push({ f: freq[i], s: i, left: null, right: null });
  while (heap.length > 1) {
    const a = pop(), b = pop();
    push({ f: a.f + b.f, s: -1, left: a, right: b });
  }
  const walk = (node, d) => {
    if (node.s >= 0) { lens[node.s] = d; return; }
    walk(node.left, d + 1); walk(node.right, d + 1);
  };
  walk(heap[0], 0);
  const blCount = new Int32Array(maxBits + 1);
  let overflow = 0;
  for (let i = 0; i < n; i++) {
    if (lens[i] === 0) continue;
    if (lens[i] > maxBits) { overflow++; blCount[maxBits]++; }
    else blCount[lens[i]]++;
  }
  if (overflow > 0) {
    const cnt = blCount.slice();
    let ov = overflow;
    while (ov > 0) {
      let m = maxBits - 1;
      while (cnt[m] === 0) m--;
      cnt[m]--; cnt[m + 1] += 2; cnt[maxBits]--; ov -= 2;
    }
    const order = [...Array(n).keys()].filter((i) => freq[i] > 0).sort((a, b) => freq[b] - freq[a]);
    const out = new Uint8Array(n);
    let k = 0;
    for (let bits = 1; bits <= maxBits; bits++) for (let t = 0; t < cnt[bits]; t++) out[order[k++]] = bits;
    return out;
  }
  return lens;
}
function canonicalCodes(lengths) {
  const n = lengths.length;
  const maxBits = Math.max(0, ...lengths);
  const blCount = new Int32Array(maxBits + 1);
  for (let i = 0; i < n; i++) blCount[lengths[i]]++;
  blCount[0] = 0;
  const nextCode = new Int32Array(maxBits + 1);
  let code = 0;
  for (let b = 1; b <= maxBits; b++) { code = (code + blCount[b - 1]) << 1; nextCode[b] = code; }
  const codes = new Uint32Array(n);
  for (let i = 0; i < n; i++) if (lengths[i] !== 0) codes[i] = nextCode[lengths[i]]++;
  return codes;
}

// ---------- greedy LZ77 model (cheap Huffman model, no DP) ----------
// One greedy LZ77 pass over `data` (longest match, skip ahead) collecting
// token frequencies. The chain walk runs only at token starts, not at every
// position; positions inside a match are still inserted into the hash table
// so later matches can find them. Returns smoothed Huffman lengths plus an
// estimated optimal size (bytes) of the stream under its own greedy parse.
const HASH_BITS = 15, HASH_SIZE = 1 << HASH_BITS, HASH_MASK = HASH_SIZE - 1;
function hash3(d, p) {
  return (Math.imul(((d[p] << 16) ^ (d[p + 1] << 8) ^ d[p + 2]), 2654435761) >>> 17) & HASH_MASK;
}
function hash4(d, p) {
  return (Math.imul(((d[p] << 24) ^ (d[p + 1] << 16) ^ (d[p + 2] << 8) ^ d[p + 3]), 2654435761) >>> 17) & HASH_MASK;
}
function greedyModel(data, mc, adaptive, hashBytes) {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const lf = new Uint32Array(288), df = new Uint32Array(32);
  let pos = 0;
  while (pos < n) {
    if (pos + hashBytes >= n) { lf[data[pos]]++; pos++; continue; }
    const hh = hashBytes === 4 ? hash4(data, pos) : hash3(data, pos);
    let cand = head[hh];
    let best = 0, bestDist = 0, walked = 0, limit = mc;
    while (cand >= 0 && walked < limit) {
      const dist = pos - cand;
      if (dist > 32768) break;
      const maxLen = Math.min(258, n - pos);
      if (best > 0) {
        if (best + 4 > maxLen) break;
        const w1 = data[cand + best] | (data[cand + best + 1] << 8) | (data[cand + best + 2] << 16) | (data[cand + best + 3] << 24);
        const w2 = data[pos + best] | (data[pos + best + 1] << 8) | (data[pos + best + 2] << 16) | (data[pos + best + 3] << 24);
        if (w1 !== w2) { cand = prev[cand]; walked++; continue; }
      }
      let len = 0;
      while (len < maxLen && data[cand + len] === data[pos + len]) len++;
      if (len > best) {
        best = len; bestDist = dist;
        if (len >= 258) break;
        if (adaptive) {
          if (len >= 16) limit = Math.min(limit, walked + 32);
          else if (len >= 8) limit = Math.min(limit, walked + 128);
        }
      }
      cand = prev[cand]; walked++;
    }
    prev[pos] = head[hh]; head[hh] = pos;
    if (best >= 3) {
      lf[257 + LEN_CODE[best]]++; df[DIST_CODE[bestDist]]++;
      for (let k = pos + 1; k < pos + best && k + hashBytes < n; k++) {
        const h2 = hashBytes === 4 ? hash4(data, k) : hash3(data, k);
        prev[k] = head[h2]; head[h2] = k;
      }
      pos += best;
    } else {
      lf[data[pos]]++; pos++;
    }
  }
  lf[256] = 1;
  if (df[0] === 0 && df[1] === 0) { df[0] = 1; df[1] = 1; }
  const mlf = new Uint32Array(288), mdf = new Uint32Array(32);
  for (let i = 0; i < 288; i++) mlf[i] = lf[i] + 1;
  for (let i = 0; i < 30; i++) mdf[i] = df[i] + 1;
  const litLen = buildLengths(mlf, 15), distLen = buildLengths(mdf, 15);
  let estBits = 0;
  for (let i = 0; i < 288; i++) estBits += lf[i] * litLen[i];
  for (let j = 0; j < 30; j++) estBits += df[j] * distLen[j];
  for (let c = 0; c < 29; c++) estBits += lf[257 + c] * LEN_EXTRA[c];
  for (let d = 0; d < 30; d++) estBits += df[d] * DIST_EXTRA[d];
  return { litLen, distLen, estBits: estBits / 8 };
}

// ---------- Viterbi filter selection with REAL deflate cost ----------
// Cost model: global Huffman bit lengths from a real parse (litLen[288],
// distLen[32]). A row's cost is the greedy LZ77 token cost of its filtered
// bytes against the dictionary of the baseline stream prefix, with a hash
// table cloned per (row, filter) so within-row matches count. The one
// coupling the baseline dictionary misses — the previous row's filter — is
// corrected by a vertical-match term: exact 4-byte word matches at the same
// column between this row (filter f) and the previous row (filter p),
// credited relative to the baseline filter of the previous row, so
// p == baseline contributes exactly zero. The correction is scaled by the
// row's unmatched fraction and clamped to +-0.9x the row's cost: without
// that scaling the term overcounts ~10x and the DP chases word matches.
function makeTokenCosts(litLen, distLen) {
  const lenCodeBits = new Float64Array(259);
  for (let L = 3; L <= 258; L++) {
    const c = LEN_CODE[L];
    lenCodeBits[L] = litLen[257 + c] + LEN_EXTRA[c];
  }
  lenCodeBits[258] = litLen[285] + 0;
  const distCodeBits = new Float64Array(32769);
  for (let D = 1; D <= 32768; D++) {
    const c = DIST_CODE[D];
    distCodeBits[D] = distLen[c] + DIST_EXTRA[c];
  }
  return { lenCodeBits, distCodeBits };
}
function greedyRowCost(row, dict, dictLimit, head0, prevDict, litLen, distLen, lenCodeBits, distCodeBits) {
  const n = row.length;
  const head = new Int32Array(head0); // clone: dictionary state at this row
  const prevRow = new Int32Array(n + 1).fill(-1);
  let cost = litLen[row[0]]; // filter byte as a literal
  if (n >= 3) {
    const hh = (Math.imul(((row[0] << 16) ^ (row[1] << 8) ^ row[2]), 2654435761) >>> 17) & HASH_MASK;
    prevRow[0] = head[hh]; head[hh] = dictLimit;
  }
  let j = 1; // row[0] is the filter byte; row bytes start at 1
  const rowBytes = n - 1;
  while (j <= rowBytes) {
    if (j + 2 > rowBytes) { cost += litLen[row[j]]; j++; continue; }
    const hh = hash3(row, j);
    let cand = head[hh];
    let bestLen = 0, bestDist = 0;
    let walked = 0;
    while (cand >= 0 && walked < 6) {
      const next = cand < dictLimit ? prevDict[cand] : prevRow[cand - dictLimit];
      let dist;
      if (cand < dictLimit) {
        dist = dictLimit + j - cand;
        if (dist > 32768) break;
      } else {
        const cp = cand - dictLimit;
        dist = j - cp;
        if (dist <= 0) break;
      }
      const maxLen = Math.min(258, rowBytes - j + 1);
      let ok = true;
      if (bestLen > 0) {
        if (bestLen + 4 > maxLen) break;
        const w1 = (cand < dictLimit ? dict[cand + bestLen] : row[cand - dictLimit + bestLen])
          | ((cand < dictLimit ? dict[cand + bestLen + 1] : row[cand - dictLimit + bestLen + 1]) << 8)
          | ((cand < dictLimit ? dict[cand + bestLen + 2] : row[cand - dictLimit + bestLen + 2]) << 16)
          | ((cand < dictLimit ? dict[cand + bestLen + 3] : row[cand - dictLimit + bestLen + 3]) << 24);
        const w2 = row[j + bestLen] | (row[j + bestLen + 1] << 8) | (row[j + bestLen + 2] << 16) | (row[j + bestLen + 3] << 24);
        if (w1 !== w2) ok = false;
      }
      if (ok) {
        let len = 0;
        if (cand < dictLimit) {
          while (len < maxLen && dict[cand + len] === row[j + len]) len++;
        } else {
          const cp = cand - dictLimit;
          while (len < maxLen && row[cp + len] === row[j + len]) len++;
        }
        if (len >= 3 && len > bestLen) {
          bestLen = len; bestDist = dist;
          if (len >= 64) break;
        }
      }
      cand = next; walked++;
    }
    if (bestLen >= 3) {
      cost += lenCodeBits[bestLen] + distCodeBits[bestDist];
      for (let k = j; k < j + bestLen; k += Math.max(1, bestLen - 1)) {
        if (k + 2 <= rowBytes) {
          const h2 = hash3(row, k);
          prevRow[k] = head[h2]; head[h2] = dictLimit + k;
        }
      }
      j += bestLen;
    } else {
      cost += litLen[row[j]];
      if (j + 2 <= rowBytes) {
        const h2 = hash3(row, j);
        prevRow[j] = head[h2]; head[h2] = dictLimit + j;
      }
      j++;
    }
  }
  return cost;
}
function wordMatches(a, b) {
  const aw = new Uint32Array(a.buffer, a.byteOffset, (a.length >> 2));
  const bw = new Uint32Array(b.buffer, b.byteOffset, (b.length >> 2));
  let m = 0;
  for (let i = 0; i < aw.length; i++) if (aw[i] === bw[i]) m++;
  return m;
}
function viterbiFilters(rep, filt, litLen, distLen, baselineChoice, avgByteBits) {
  const { w, h, bpp } = rep;
  const rb = w * bpp, rowLen = rb + 1;
  const baseStream = assemble(filt, baselineChoice, h, rb);
  const prevDict = new Int32Array(baseStream.length).fill(-1);
  const headSweep = new Int32Array(HASH_SIZE).fill(-1);
  const headAtRow = new Array(h);
  for (let y = 0; y < h; y++) {
    headAtRow[y] = new Int32Array(headSweep);
    const start = y * rowLen;
    for (let p = start; p < start + rowLen - 2; p++) {
      const hh = hash3(baseStream, p);
      prevDict[p] = headSweep[hh]; headSweep[hh] = p;
    }
  }
  const { lenCodeBits, distCodeBits } = makeTokenCosts(litLen, distLen);
  const perWordCredit = 4 * avgByteBits * 0.85;
  const rowBitBudget = rb * avgByteBits;
  const C = new Float64Array(h * 5);
  for (let y = 0; y < h; y++) {
    const dictLimit = y * rowLen;
    for (let f = 0; f < 5; f++) {
      C[y * 5 + f] = greedyRowCost(filt[f][y], baseStream, dictLimit, headAtRow[y], prevDict, litLen, distLen, lenCodeBits, distCodeBits);
    }
  }
  const dp = new Float64Array(h * 5).fill(Infinity);
  const back = new Int8Array(h * 5).fill(-1);
  for (let f = 0; f < 5; f++) dp[f] = C[f];
  for (let y = 1; y < h; y++) {
    const wm = new Float64Array(25);
    for (let p = 0; p < 5; p++) {
      for (let f = 0; f < 5; f++) {
        wm[p * 5 + f] = wordMatches(filt[f][y], filt[p][y - 1]);
      }
    }
    const baseP = baselineChoice[y - 1];
    for (let f = 0; f < 5; f++) {
      const cFrac = Math.min(1, C[y * 5 + f] / Math.max(1, rowBitBudget));
      let best = Infinity, bestP = 0;
      for (let p = 0; p < 5; p++) {
        let corr = (wm[p * 5 + f] - wm[baseP * 5 + f]) * perWordCredit * cFrac;
        const cap = C[y * 5 + f] * 0.9;
        if (corr > cap) corr = cap;
        if (corr < -cap) corr = -cap;
        const v = dp[(y - 1) * 5 + p] + C[y * 5 + f] - corr;
        if (v < best) { best = v; bestP = p; }
      }
      dp[y * 5 + f] = best; back[y * 5 + f] = bestP;
    }
  }
  let bf = 0;
  for (let f = 1; f < 5; f++) if (dp[(h - 1) * 5 + f] < dp[(h - 1) * 5 + bf]) bf = f;
  const choice = new Array(h);
  choice[h - 1] = bf;
  for (let y = h - 1; y > 0; y--) choice[y - 1] = back[y * 5 + choice[y]];
  return choice;
}

// ---------- matcher: Pareto (length, smallest distance) knees ----------
// For each position, the list of knees: knee k is the closest (smallest
// distance) match achieving lengths (prevKnee, kneeLen]. A 4-byte hash keeps
// chains short on small alphabets (bpp <= 2) at the cost of length-3
// matches; a 3-byte hash keeps length-3 matches when the alphabet is large
// (bpp >= 3). When `adaptive` is set, the chain walk stops early once a good
// match is in hand; for bpp <= 2 the full walk is kept (palette data loses
// ~7% size to early stops — the long match hides deep in the chain there).
function findKnees(data, mc, adaptive, hashBytes) {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const kneeOff = new Int32Array(n + 1);
  let cap = Math.max(1024, n * 2);
  let tmpLen = new Uint16Array(cap), tmpDist = new Uint16Array(cap);
  let total = 0;
  const pushKnee = (len, dist) => {
    if (total >= cap) {
      cap *= 2;
      const nl = new Uint16Array(cap), nd = new Uint16Array(cap);
      nl.set(tmpLen); nd.set(tmpDist); tmpLen = nl; tmpDist = nd;
    }
    tmpLen[total] = len; tmpDist[total] = dist; total++;
  };
  for (let pos = 0; pos < n; pos++) {
    kneeOff[pos] = total;
    if (pos + hashBytes < n) {
      const hh = hashBytes === 4 ? hash4(data, pos) : hash3(data, pos);
      let cand = head[hh];
      let best = 0;
      let walked = 0;
      let limit = mc;
      while (cand >= 0 && walked < limit) {
        const dist = pos - cand;
        if (dist > 32768) break;
        const maxLen = Math.min(258, n - pos);
        if (best > 0) {
          if (best + 4 > maxLen) break;
          const w1 = data[cand + best] | (data[cand + best + 1] << 8) | (data[cand + best + 2] << 16) | (data[cand + best + 3] << 24);
          const w2 = data[pos + best] | (data[pos + best + 1] << 8) | (data[pos + best + 2] << 16) | (data[pos + best + 3] << 24);
          if (w1 !== w2) { cand = prev[cand]; walked++; continue; }
        }
        let len = 0;
        while (len < maxLen && data[cand + len] === data[pos + len]) len++;
        if (len > best) {
          pushKnee(len, dist);
          best = len;
          if (len >= 258) break;
          if (adaptive) {
            if (len >= 16) limit = Math.min(limit, walked + 32);
            else if (len >= 8) limit = Math.min(limit, walked + 128);
          }
        }
        cand = prev[cand];
        walked++;
      }
      prev[pos] = head[hh]; head[hh] = pos;
      kneeOff[pos + 1] = total;
    } else {
      kneeOff[pos + 1] = total;
    }
  }
  return { kneeOff, kneeLen: tmpLen.subarray(0, total), kneeDist: tmpDist.subarray(0, total) };
}

// ---------- optimal parse (shortest path over knees) ----------
// Token costs come from litLen/distLen (bits, float). Candidate match
// lengths per knee: every LEN_BASE inside the knee's range plus the knee end
// itself (bases-only: ~30% faster DP for +0.02-0.8% size; a shorter match can
// align the parse better, and cost only changes at length-code boundaries).
// Returns the token list for data[start..end) as flat arrays:
// kinds 0 = literal (vals = byte), 1 = match (vals = length, dists = dist).
function optimalParse(data, knees, start, end, litLen, distLen) {
  const n = end - start;
  const { kneeOff, kneeLen, kneeDist } = knees;
  const cost = new Float64Array(n + 1).fill(Infinity);
  const prevPos = new Int32Array(n + 1).fill(-1);
  const prevLen = new Int16Array(n + 1);
  const prevDist = new Int32Array(n + 1);
  cost[0] = 0;
  const cands = new Int16Array(32);
  for (let i = 0; i < n; i++) {
    const c0 = cost[i];
    if (c0 === Infinity) continue;
    const pos = start + i;
    const lc = c0 + litLen[data[pos]];
    if (lc < cost[i + 1]) { cost[i + 1] = lc; prevPos[i + 1] = i; prevLen[i + 1] = 0; prevDist[i + 1] = 0; }
    const k0 = kneeOff[pos], k1 = kneeOff[pos + 1];
    let lo = 3;
    for (let k = k0; k < k1; k++) {
      const hi = kneeLen[k], dist = kneeDist[k];
      if (hi < 3 || dist === 0) { lo = Math.max(lo, hi + 1); continue; }
      const dc = distLen[DIST_CODE[dist]] + DIST_EXTRA[DIST_CODE[dist]];
      let nc = 0;
      for (let L = lo; L < hi; L++) if (IS_LEN_BASE[L]) cands[nc++] = L;
      if (nc === 0 || cands[nc - 1] !== hi) cands[nc++] = hi;
      for (let ci = 0; ci < nc; ci++) {
        const L = cands[ci];
        if (L < 3 || i + L > n) continue;
        const mc = c0 + litLen[257 + LEN_CODE[L]] + LEN_EXTRA[LEN_CODE[L]] + dc;
        if (mc < cost[i + L]) { cost[i + L] = mc; prevPos[i + L] = i; prevLen[i + L] = L; prevDist[i + L] = dist; }
      }
      lo = hi + 1;
    }
  }
  const kinds = [], vals = [], dists = [];
  let i = n;
  while (i > 0) {
    const p = prevPos[i];
    if (prevLen[i] === 0) { kinds.push(0); vals.push(data[start + p]); dists.push(0); }
    else { kinds.push(1); vals.push(prevLen[i]); dists.push(prevDist[i]); }
    i = p;
  }
  kinds.reverse(); vals.reverse(); dists.reverse();
  return { kinds, vals, dists, cost: cost[n] };
}
function parseFreqs(parse) {
  const lf = new Uint32Array(288), df = new Uint32Array(32);
  for (let t = 0; t < parse.kinds.length; t++) {
    if (parse.kinds[t] === 0) lf[parse.vals[t]]++;
    else { lf[257 + LEN_CODE[parse.vals[t]]]++; df[DIST_CODE[parse.dists[t]]]++; }
  }
  lf[256] = 1; // end of block
  return { lf, df };
}

// ---------- bit writer ----------
class BitWriter {
  constructor() { this.bytes = []; this.bitbuf = 0; this.bitcnt = 0; }
  write(code, len) {
    this.bitbuf |= code << this.bitcnt;
    this.bitcnt += len;
    while (this.bitcnt >= 8) { this.bytes.push(this.bitbuf & 255); this.bitbuf >>>= 8; this.bitcnt -= 8; }
  }
  writeRev(code, len) {
    // Huffman codes are written MSB-first.
    let rev = 0;
    for (let i = 0; i < len; i++) { rev = (rev << 1) | ((code >> i) & 1); }
    this.write(rev, len);
  }
  align() {
    if (this.bitcnt > 0) { this.bytes.push(this.bitbuf & 255); this.bitbuf = 0; this.bitcnt = 0; }
  }
  result() { return Uint8Array.from(this.bytes); }
}

// RLE-encode the code-length sequence (lit 288 + dist 32, trailing zeros
// trimmed) and build its Huffman code (max 7 bits).
function rleCodeLengths(lens) {
  let end = lens.length;
  while (end > 0 && lens[end - 1] === 0) end--;
  const trimmed = lens.subarray(0, Math.max(end, 1));
  const syms = [], extraVals = [];
  let i = 0;
  while (i < trimmed.length) {
    const v = trimmed[i];
    let run = 1;
    while (i + run < trimmed.length && trimmed[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); syms.push(18); extraVals.push(take - 11); r -= take; }
      if (r >= 3) { syms.push(17); extraVals.push(r - 3); r = 0; }
      while (r-- > 0) { syms.push(0); extraVals.push(0); }
    } else {
      syms.push(v); extraVals.push(0);
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); syms.push(16); extraVals.push(take - 3); r -= take; }
      while (r-- > 0) { syms.push(v); extraVals.push(0); }
    }
    i += run;
  }
  return { trimmed, syms, extraVals };
}
function dynamicHeaderBits(litLens, distLens) {
  const all = new Uint8Array(288 + 32);
  all.set(litLens.subarray(0, 288)); all.set(distLens.subarray(0, 32), 288);
  const { syms } = rleCodeLengths(all);
  const freq = new Uint32Array(19);
  for (const s of syms) freq[s]++;
  const clLens = buildLengths(freq, 7);
  let bits = 5 + 5 + 4 + 3 * 19; // HLIT, HDIST, HCLEN, code-length code
  for (let t = 0; t < syms.length; t++) bits += clLens[syms[t]] + (syms[t] === 16 ? 2 : syms[t] === 17 ? 3 : syms[t] === 18 ? 7 : 0);
  return bits;
}
function writeDynamicHeader(w, litLens, distLens) {
  let nLit = 288;
  while (nLit > 257 && litLens[nLit - 1] === 0) nLit--;
  let nDist = 32;
  while (nDist > 1 && distLens[nDist - 1] === 0) nDist--;
  const all = new Uint8Array(nLit + nDist);
  all.set(litLens.subarray(0, nLit)); all.set(distLens.subarray(0, nDist), nLit);
  const { syms, extraVals } = rleCodeLengths(all);
  const freq = new Uint32Array(19);
  for (const s of syms) freq[s]++;
  const clLens = buildLengths(freq, 7);
  const clCodes = canonicalCodes(clLens);
  let hclen = 19;
  while (hclen > 4 && clLens[CL_ORDER[hclen - 1]] === 0) hclen--;
  // BFINAL + BTYPE were already written by the caller.
  w.write(nLit - 257, 5);
  w.write(nDist - 1, 5);
  w.write(hclen - 4, 4);
  for (let i = 0; i < hclen; i++) w.write(clLens[CL_ORDER[i]], 3);
  for (let t = 0; t < syms.length; t++) {
    const s = syms[t];
    w.writeRev(clCodes[s], clLens[s]);
    if (s === 16) w.write(extraVals[t], 2);
    else if (s === 17) w.write(extraVals[t], 3);
    else if (s === 18) w.write(extraVals[t], 7);
  }
}

// Encode one block's tokens with the given Huffman lengths/codes.
function writeBlockTokens(w, parse, litCodes, litLens, distCodes, distLens) {
  for (let t = 0; t < parse.kinds.length; t++) {
    if (parse.kinds[t] === 0) {
      const v = parse.vals[t];
      w.writeRev(litCodes[v], litLens[v]);
    } else {
      const L = parse.vals[t], D = parse.dists[t];
      const lc = LEN_CODE[L], dc = DIST_CODE[D];
      w.writeRev(litCodes[257 + lc], litLens[257 + lc]);
      if (LEN_EXTRA[lc]) w.write(L - LEN_BASE[lc], LEN_EXTRA[lc]);
      w.writeRev(distCodes[dc], distLens[dc]);
      if (DIST_EXTRA[dc]) w.write(D - DIST_BASE[dc], DIST_EXTRA[dc]);
    }
  }
  w.writeRev(litCodes[256], litLens[256]);
}

// Encode a whole filtered stream as one zlib stream (dynamic or fixed
// blocks). Returns the zlib bytes plus ONE global Huffman length model built
// from the shipped parses' frequencies (used as the Viterbi cost model).
function deflateStream(data, mc, adaptive, hashBytes, initModel) {
  const BLOCK = 131072;
  const knees = findKnees(data, mc, adaptive, hashBytes);
  const w = new BitWriter();
  const glf = new Uint32Array(288), gdf = new Uint32Array(32);
  // Carry the converged model across blocks: blocks of one image have
  // similar content, so the previous block's final model is a far better
  // initial model than FIXED (which needed ~12 iterations to converge).
  // Costs nothing — just reuse.
  let carryLit = initModel ? initModel.litLen : FIXED_LIT_LEN;
  let carryDist = initModel ? initModel.distLen : FIXED_DIST_LEN;
  for (let bs = 0; bs < data.length; bs += BLOCK) {
    const be = Math.min(data.length, bs + BLOCK);
    const last = be === data.length;
    let litLen = carryLit;
    let distLen = carryDist;
    let parse = null;
    for (let it = 0; it < DP_ITERS; it++) {
      parse = optimalParse(data, knees, bs, be, litLen, distLen);
      const { lf, df } = parseFreqs(parse);
      let nd = 0;
      for (let i = 0; i < 32; i++) if (df[i] > 0) nd++;
      if (nd === 0) { df[0] = 1; df[1] = 1; }
      else if (nd === 1) { for (let i = 0; i < 32; i++) if (df[i] === 0) { df[i] = 1; break; } }
      // Laplace smoothing (+1) for the NEXT iteration's cost model: without
      // it, a byte covered only by matches in this parse gets literal cost 0
      // and the next DP collapses to (free) literals. The shipped header
      // below still uses the raw frequencies.
      const lfS = new Uint32Array(288), dfS = new Uint32Array(32);
      for (let i = 0; i < 288; i++) lfS[i] = lf[i] + 1;
      for (let i = 0; i < 30; i++) dfS[i] = df[i] + 1;
      litLen = buildLengths(lfS, 15);
      distLen = buildLengths(dfS, 15);
    }
    carryLit = litLen; carryDist = distLen;
    const { lf, df } = parseFreqs(parse);
    for (let i = 0; i < 288; i++) glf[i] += lf[i];
    for (let i = 0; i < 32; i++) gdf[i] += df[i];
    let nd3 = 0;
    for (let i = 0; i < 32; i++) if (df[i] > 0) nd3++;
    if (nd3 === 0) { df[0] = 1; df[1] = 1; }
    else if (nd3 === 1) { for (let i = 0; i < 32; i++) if (df[i] === 0) { df[i] = 1; break; } }
    const shipLit = buildLengths(lf, 15), shipDist = buildLengths(df, 15);
    const dynHdr = dynamicHeaderBits(shipLit, shipDist);
    let dynData = 0;
    for (let t = 0; t < parse.kinds.length; t++) {
      if (parse.kinds[t] === 0) dynData += shipLit[parse.vals[t]];
      else {
        const L = parse.vals[t], D = parse.dists[t];
        dynData += shipLit[257 + LEN_CODE[L]] + LEN_EXTRA[LEN_CODE[L]] + shipDist[DIST_CODE[D]] + DIST_EXTRA[DIST_CODE[D]];
      }
    }
    dynData += shipLit[256];
    let fixData = 0;
    for (let t = 0; t < parse.kinds.length; t++) {
      if (parse.kinds[t] === 0) fixData += FIXED_LIT_LEN[parse.vals[t]];
      else {
        const L = parse.vals[t], D = parse.dists[t];
        fixData += FIXED_LIT_LEN[257 + LEN_CODE[L]] + LEN_EXTRA[LEN_CODE[L]] + FIXED_DIST_LEN[DIST_CODE[D]] + DIST_EXTRA[DIST_CODE[D]];
      }
    }
    fixData += FIXED_LIT_LEN[256];
    const dynTotal = 3 + dynHdr + dynData;
    const fixTotal = 3 + fixData;
    if (dynTotal <= fixTotal) {
      const litCodes = canonicalCodes(shipLit), distCodes = canonicalCodes(shipDist);
      w.write(last ? 1 : 0, 1);
      w.write(2, 2); // BTYPE = 10 dynamic
      writeDynamicHeader(w, shipLit, shipDist);
      writeBlockTokens(w, parse, litCodes, shipLit, distCodes, shipDist);
    } else {
      const litCodes = canonicalCodes(FIXED_LIT_LEN), distCodes = canonicalCodes(FIXED_DIST_LEN);
      w.write(last ? 1 : 0, 1);
      w.write(1, 2); // BTYPE = 01 fixed
      writeBlockTokens(w, parse, litCodes, FIXED_LIT_LEN, distCodes, FIXED_DIST_LEN);
    }
  }
  w.align();
  const body = w.result();
  const out = new Uint8Array(body.length + 6);
  out[0] = 0x78; out[1] = 0xda; // zlib header (deflate, max compression)
  out.set(body, 2);
  const ad = adler32(data);
  const dv = new DataView(out.buffer);
  dv.setUint32(out.length - 4, ad);
  if (gdf[0] === 0 && gdf[1] === 0) { gdf[0] = 1; gdf[1] = 1; }
  const mlf = new Uint32Array(288), mdf = new Uint32Array(32);
  for (let i = 0; i < 288; i++) mlf[i] = glf[i] + 1;
  for (let i = 0; i < 30; i++) mdf[i] = gdf[i] + 1;
  return { bytes: out, litLen: buildLengths(mlf, 15), distLen: buildLengths(mdf, 15) };
}

// ---------- Zopfli-WASM (vendored @gfx/zopfli 1.0.15, Apache-2.0) ----------
// The Emscripten glue is CommonJS, so it is loaded through createRequire;
// its own queue holds calls until the wasm runtime is ready, so the first
// compress call simply resolves a little later. The returned value is a
// complete zlib stream, ready to use as IDAT.
const require = createRequire(import.meta.url);
const zopfli = require('./zopfli-index.js');
const ZOPFLI_OPTS_FULL = { numiterations: 1, blocksplitting: true, blocksplittingmax: 15 };
const ZOPFLI_OPTS_FAST = { numiterations: 1, blocksplitting: true, blocksplittingmax: 5 };
function zopfliZlib(buf, opts) {
  return new Promise((resolve, reject) => {
    zopfli.zlib(buf, opts, (err, out) => err ? reject(err) : resolve(out));
  });
}

// ---------- PNG encode ----------
function encodePng(rep, zlibBytes) {
  const parts = [new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])];
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, rep.w); dv.setUint32(4, rep.h);
  ihdr[8] = 8; ihdr[9] = rep.type; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  parts.push(chunk(T('IHDR'), ihdr));
  if (rep.type === 3) {
    parts.push(chunk(T('PLTE'), rep.palette));
    if (rep.trns) parts.push(chunk(T('tRNS'), rep.trns));
  } else if (rep.type === 0 && rep.trns) parts.push(chunk(T('tRNS'), rep.trns));
  parts.push(chunk(T('IDAT'), zlibBytes));
  parts.push(chunk(T('IEND'), new Uint8Array(0)));
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
function pngOverhead(rep) {
  // Fixed chunk overhead (signature + IHDR + IDAT + IEND + PLTE/tRNS).
  let n = 8 + 25 + 12 + 12;
  if (rep.type === 3) n += 12 + rep.palette.length + (rep.trns ? 12 + rep.trns.length : 0);
  return n;
}

// Final-encoder routing, by representation theme + (for rich RGB) the
// cheap zlib-9 probe. Returns { zopfli: 0|1, opts } — opts is null for JS.
// Zopfli wins on small-alphabet streams (palette and opaque grey), where
// its exhaustive block splitting pays; the optimal-parse JS encoder wins
// on rich data with a high zlib-9 ratio and is far faster on large alpha
// streams. Alpha themes always use JS: the evidence for routing them to
// zopfli is too thin (n=2) and a misroute could push the total past the
// 60 s wall on the final set.
function routeEncoder(rep, stream) {
  if (rep.type === 3 || rep.type === 0) return { zopfli: 1, opts: ZOPFLI_OPTS_FULL };
  if (rep.type === 2) {
    const z9 = deflateSync(stream, { level: 9 }).length;
    if (z9 / stream.length < Z9_RATIO_CUT) return { zopfli: 1, opts: ZOPFLI_OPTS_FAST };
  }
  return { zopfli: 0, opts: null };
}

// ---------- per-instance pipeline ----------
async function processInstance(id) {
  const buf = readFileSync(join(INPUT_DIR, id, 'image.png'));
  const { w, h, px } = decodePng(buf);
  const rep = represent(px, w, h);
  const filt = filterAll(rep);
  const rb = w * rep.bpp;
  // Palette-vs-other choice, only when a second representation exists:
  // compare each representation's best fixed filter (zlib level-1 proxy),
  // including PLTE/tRNS chunk overhead.
  let bestRep = rep, bestFilt = filt;
  if (rep.type === 3) {
    const alt = representPlain(px, w, h);
    const bestFixedSize = (fl, rbb) => {
      let m = Infinity;
      for (let f = 0; f < 5; f++) {
        const s = assemble(fl, new Array(h).fill(f), h, rbb);
        const z = deflateSync(s, { level: 1 }).length;
        if (z < m) m = z;
      }
      return m;
    };
    const altFilt = filterAll(alt);
    const sa = bestFixedSize(filt, rb) + pngOverhead(rep);
    const sb = bestFixedSize(altFilt, w * alt.bpp) + pngOverhead(alt);
    if (sb < sa) { bestRep = alt; bestFilt = altFilt; }
  }
  const rep2 = bestRep, filt2 = bestFilt;
  const rb2 = w * rep2.bpp;
  const mc2 = rep2.bpp <= 2 ? MC_SMALL : MC_BIG;
  const adaptive = rep2.bpp >= 3;
  const hashBytes = rep2.bpp >= 3 ? 3 : 4;
  // Baseline = best fixed filter by a cheap zlib level-1 proxy on the FULL
  // stream. (A strided-sample proxy misranks some baselines; zlib-6 and
  // greedy-est proxies pick worse baselines for some images. No cheap proxy
  // reliably predicts the optimal encoder's ranking; the zlib-1 baseline +
  // the greedy-est gate below is the best known combination.)
  let bestFixed = 0, bestFixedSize = Infinity;
  for (let f = 0; f < 5; f++) {
    const s = assemble(filt2, new Array(h).fill(f), h, rb2);
    const z = deflateSync(s, { level: 1 }).length;
    if (z < bestFixedSize) { bestFixedSize = z; bestFixed = f; }
  }
  const fixedBase = new Array(h).fill(bestFixed);
  // Round 0: cheap greedy model of the baseline stream (no optimal parse:
  // the baseline's only jobs are the Viterbi cost model and a fallback).
  const baseStream = assemble(filt2, fixedBase, h, rb2);
  const model = greedyModel(baseStream, mc2, adaptive, hashBytes);
  // Frequency-weighted mean literal cost of the baseline stream's bytes
  // (for the Viterbi vertical-credit scale).
  const hist = new Float64Array(256);
  for (let i = 0; i < baseStream.length; i++) hist[baseStream[i]]++;
  let avgByteBits = 0;
  for (let b = 0; b < 256; b++) avgByteBits += hist[b] * model.litLen[b];
  avgByteBits /= Math.max(1, baseStream.length);
  let chosenStream = baseStream;
  if (USE_VITERBI && VITERBI_ROUNDS >= 1 && h > 0) {
    const choice = viterbiFilters(rep2, filt2, model.litLen, model.distLen, fixedBase, avgByteBits);
    const stream = assemble(filt2, choice, h, rb2);
    // Gate: the greedy cost model misprices some images badly, so the
    // Viterbi stream can be far worse than the baseline. Compare the greedy
    // estimated bits of the Viterbi stream with the baseline's: if the
    // Viterbi stream looks worse, encode the baseline instead — one final
    // encode per image, always.
    const vitEst = greedyModel(stream, mc2, adaptive, hashBytes).estBits;
    if (vitEst <= model.estBits) chosenStream = stream;
  }
  const route = routeEncoder(rep2, chosenStream);
  let zlibBytes;
  if (route.zopfli) {
    zlibBytes = await zopfliZlib(chosenStream, route.opts);
  } else {
    zlibBytes = deflateStream(chosenStream, mc2, adaptive, hashBytes, model).bytes;
  }
  const png = encodePng(rep2, zlibBytes);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), png);
  const nPal = rep2.type === 3 ? rep2.palSize : 0;
  console.log(`${id} type=${rep2.type} pal=${nPal} zopfli=${route.zopfli} bytes=${png.length}`);
  return png.length;
}

async function main() {
  let ids;
  try { ids = readdirSync(INPUT_DIR).sort(); } catch { return; }
  for (const id of ids) {
    try { await processInstance(id); } catch (e) { console.error(`${id} FAILED: ${e.message}`); }
  }
}
main();
