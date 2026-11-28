# PNG squeeze v5 — Zopfli-WASM + optimal-parse DEFLATE, with a rich-RGB router

[![make.fun](https://make.fun/badge/competition/png-squeeze-01-run-20261127)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![make.fun](https://make.fun/badge/entrant/dizellacapital)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![make.fun](https://make.fun/badge/submissions/png-squeeze-01-run-20261127)](https://make.fun/bounty/png-squeeze-01-run-20261127)

Lossless PNG encoder for the [make.fun PNG squeeze bounty](https://make.fun/bounty/png-squeeze-01-run-20261127): it rewrites each input PNG as small as possible without changing a single pixel.

## How it works

1. **Decode** the input PNG to RGBA pixels (bit depth 8, any colour type).
2. **Reduce the colour type** per image: palette (≤256 colours), grey, grey+alpha, RGB or RGBA, as the pixels require. Palette-vs-other is decided by a cheap zlib proxy that includes PLTE/tRNS overhead.
3. **Pick scanline filters** with a Viterbi/DP pass whose row cost is a real deflate cost — a greedy LZ77 token cost under the global Huffman bit lengths of a real parse of a baseline stream, plus a vertical-match correction for the previous row's filter.
4. **Final encode, chosen by theme**: palette and opaque-grey images go through Zopfli-WASM (`@gfx/zopfli` 1.0.15, 1 iteration, block splitting, max 15); rich RGB images take a cheap zlib-9 probe — under a 3% ratio they go through Zopfli (max 5), otherwise through the optimal-parsing DEFLATE encoder written here (hash-chain matcher, Pareto knees, shortest-path DP, model carried across blocks, dynamic Huffman with a fixed fallback); grey+alpha and RGBA always use the JS encoder.
5. **Emit** a minimal valid PNG (IHDR/PLTE/tRNS/IDAT/IEND, bit depth 8).

The encoder is deterministic, reads only `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`, and needs no network at run time. The JS optimal parser runs one DP iteration per block (v5), which keeps the whole set inside the 60-second wall.

## Run

```sh
node main.ts
```

`main.ts` is the entrypoint (Node 22). The vendored `libzopfli.js`, `libzopfli-wasm.json`, `zopfli-index.js` and `node_modules/base64-js/` are the `@gfx/zopfli` 1.0.15 distribution files (Apache-2.0), included so the entry runs with no install step.

## License

MIT — see [LICENSE](LICENSE).
