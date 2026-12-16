// A tiny GPT, run from scratch in plain JavaScript. No libraries.
// Same parts as GPT-2: token + position embeddings, masked multi-head attention, feed-forward layers, tied output.
const NN = (() => {
  const { vocab, cfg, shapes } = MODEL, { d, h, l: L, ctx } = cfg, dh = d / h;
  const ID = Object.fromEntries(vocab.map((w, i) => [w, i]));
  const loaded = {};
  const half = x => { const s = x >> 15 ? -1 : 1, e = x >> 10 & 31, f = x & 1023; return s * (e ? 2 ** (e - 15) * (1 + f / 1024) : 2 ** -14 * f / 1024); };
  function weights(name) {
    if (loaded[name]) return loaded[name];
    const bin = atob(WEIGHTS[name]), P = {}; let p = 0;
    for (const [n, s] of shapes) {
      const a = new Float32Array(s.reduce((x, y) => x * y));
      for (let i = 0; i < a.length; i++, p += 2) a[i] = half(bin.charCodeAt(p) | bin.charCodeAt(p + 1) << 8);
      P[n] = a;
    }
    return loaded[name] = P;
  }
  const softmax = (x, t = 1) => { const m = Math.max(...x), e = Array.from(x, v => Math.exp((v - m) / t)), s = e.reduce((a, b) => a + b); return e.map(v => v / s); };
  // x: T rows of n numbers, W: n by m matrix
  function mul(x, T, W, n, m) {
    const y = new Float32Array(T * m);
    for (let t = 0; t < T; t++) for (let i = 0; i < n; i++) { const v = x[t * n + i]; if (v) for (let j = 0; j < m; j++) y[t * m + j] += v * W[i * m + j]; }
    return y;
  }
  function norm(x, T, g, b) {
    const y = new Float32Array(T * d);
    for (let t = 0; t < T; t++) {
      let m = 0, s = 0; for (let i = 0; i < d; i++) m += x[t * d + i]; m /= d;
      for (let i = 0; i < d; i++) s += (x[t * d + i] - m) ** 2; s = Math.sqrt(s / d + 1e-5);
      for (let i = 0; i < d; i++) y[t * d + i] = (x[t * d + i] - m) / s * g[i] + b[i];
    }
    return y;
  }
  const add = (x, y) => { for (let i = 0; i < x.length; i++) x[i] += y[i]; };
  function read(P, x, T, t) { // turn one position's numbers into a score for every word
    const z = norm(x.slice(t * d, t * d + d), 1, P.ng, P.nb), out = new Float32Array(vocab.length);
    for (let w = 0; w < vocab.length; w++) for (let i = 0; i < d; i++) out[w] += z[i] * P.tok[w * d + i];
    return out;
  }
  function run(name, ids) {
    const P = weights(name), T = ids.length, x = new Float32Array(T * d), attn = [], score = [], lens = [];
    ids.forEach((w, t) => { for (let i = 0; i < d; i++) x[t * d + i] = P.tok[w * d + i] + P.pos[t * d + i]; });
    lens.push(read(P, x, T, T - 1));
    for (let l = 0; l < L; l++) {
      const n = norm(x, T, P['ag' + l], P['ab' + l]);
      const q = mul(n, T, P['q' + l], d, d), k = mul(n, T, P['k' + l], d, d), v = mul(n, T, P['v' + l], d, d), mix = new Float32Array(T * d);
      attn.push([]); score.push([]);
      for (let c = 0; c < h; c++) {
        const A = [], R = [];
        for (let t = 0; t < T; t++) {
          const s = [];
          for (let u = 0; u <= t; u++) { let z = 0; for (let i = 0; i < dh; i++) z += q[t * d + c * dh + i] * k[u * d + c * dh + i]; s.push(z / Math.sqrt(dh)); }
          const a = softmax(s); A.push(a); R.push(s);
          a.forEach((w, u) => { for (let i = 0; i < dh; i++) mix[t * d + c * dh + i] += w * v[u * d + c * dh + i]; });
        }
        attn[l].push(A); score[l].push(R);
      }
      add(x, mul(mix, T, P['o' + l], d, d));
      const f = mul(norm(x, T, P['mg' + l], P['mb' + l]), T, P['f' + l], d, 4 * d);
      for (let i = 0; i < f.length; i++) f[i] = Math.max(0, f[i] + P['fb' + l][i % (4 * d)]);
      const g = mul(f, T, P['g' + l], 4 * d, d);
      for (let i = 0; i < g.length; i++) g[i] += P['gb' + l][i % d];
      add(x, g); lens.push(read(P, x, T, T - 1));
    }
    return { logits: lens[L], attn, score, lens };
  }
  // The KV cache: saved keys and values for every word so far, in every block.
  const newCache = () => ({ t: 0, ops: 0, k: Array.from({ length: L }, () => []), v: Array.from({ length: L }, () => []) });
  // Process ONE new word. Only its own query, key and value are computed; everything older is read from the cache.
  function extend(name, c, id) {
    const P = weights(name), t = c.t, x = new Float32Array(d);
    for (let i = 0; i < d; i++) x[i] = P.tok[id * d + i] + P.pos[t * d + i];
    for (let l = 0; l < L; l++) {
      const n = norm(x, 1, P['ag' + l], P['ab' + l]), q = mul(n, 1, P['q' + l], d, d), mix = new Float32Array(d);
      c.k[l].push(mul(n, 1, P['k' + l], d, d)); c.v[l].push(mul(n, 1, P['v' + l], d, d));
      for (let j = 0; j < h; j++) {
        const s = c.k[l].map(k => { let z = 0; for (let i = j * dh; i < (j + 1) * dh; i++) z += q[i] * k[i]; return z / Math.sqrt(dh); });
        softmax(s).forEach((w, u) => { for (let i = j * dh; i < (j + 1) * dh; i++) mix[i] += w * c.v[l][u][i]; });
      }
      add(x, mul(mix, 1, P['o' + l], d, d));
      const f = mul(norm(x, 1, P['mg' + l], P['mb' + l]), 1, P['f' + l], d, 4 * d);
      for (let i = 0; i < f.length; i++) f[i] = Math.max(0, f[i] + P['fb' + l][i]);
      const g = mul(f, 1, P['g' + l], 4 * d, d);
      for (let i = 0; i < d; i++) g[i] += P['gb' + l][i];
      add(x, g);
      c.ops += 12 * d * d + 2 * (t + 1) * d; // multiplications: 4 square matrices, 2 feed-forward, scores and mixing
    }
    c.t++; c.ops += vocab.length * d;
    return read(P, x, 1, 0);
  }
  const encode = s => s.trim().split(/\s+/).map(w => ID[w]);
  const top = (p, n) => p.map((v, i) => [vocab[i], v, i]).sort((a, b) => b[1] - a[1]).slice(0, n);
  function write(name, ids, n, pick = p => p.indexOf(Math.max(...p)), t = 1) {
    ids = [...ids]; const out = [];
    while (out.length < n && ids.length < ctx) { const w = pick(softmax(run(name, ids).logits, t)); out.push(vocab[w]); if (!w) break; ids.push(w); }
    return out;
  }
  const sample = p => { let r = Math.random(); for (let i = 0; i < p.length; i++) if ((r -= p[i]) < 0) return i; return 0; };
  return { vocab, ID, cfg, weights, run, newCache, extend, encode, softmax, top, write, sample };
})();
