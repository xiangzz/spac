/* Pure-JS SHA-256 / HMAC-SHA256 + SPAC protocol & attack simulator engine */
(function (global) {
  'use strict';

  const K256 = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
  ];

  function rotr(x, n) { return (x >>> n) | (x << (32 - n)); }

  function toBytes(input) {
    if (input instanceof Uint8Array) return input;
    if (typeof TextEncoder !== 'undefined') return new TextEncoder().encode(String(input));
    const s = unescape(encodeURIComponent(String(input)));
    const out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }

  function sha256Bytes(bytes) {
    const H = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    const bitLen = bytes.length * 8;
    const paddedLen = (((bytes.length + 9) + 63) >> 6) << 6;
    const buf = new Uint8Array(paddedLen);
    buf.set(bytes);
    buf[bytes.length] = 0x80;
    const dv = new DataView(buf.buffer);
    dv.setUint32(paddedLen - 4, bitLen >>> 0, false);
    dv.setUint32(paddedLen - 8, Math.floor(bitLen / 4294967296), false);
    const w = new Uint32Array(64);
    for (let off = 0; off < paddedLen; off += 64) {
      for (let i = 0; i < 16; i++) w[i] = dv.getUint32(off + i * 4, false);
      for (let i = 16; i < 64; i++) {
        const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3);
        const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
        w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
      }
      let [a, b, c, d, e, f, g, h] = H;
      for (let i = 0; i < 64; i++) {
        const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const ch = (e & f) ^ (~e & g);
        const t1 = (h + S1 + ch + K256[i] + w[i]) >>> 0;
        const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const maj = (a & b) ^ (a & c) ^ (b & c);
        const t2 = (S0 + maj) >>> 0;
        h = g; g = f; f = e; e = (d + t1) >>> 0;
        d = c; c = b; b = a; a = (t1 + t2) >>> 0;
      }
      H[0] = (H[0] + a) >>> 0; H[1] = (H[1] + b) >>> 0; H[2] = (H[2] + c) >>> 0; H[3] = (H[3] + d) >>> 0;
      H[4] = (H[4] + e) >>> 0; H[5] = (H[5] + f) >>> 0; H[6] = (H[6] + g) >>> 0; H[7] = (H[7] + h) >>> 0;
    }
    const out = new Uint8Array(32);
    for (let i = 0; i < 8; i++) {
      out[i * 4] = H[i] >>> 24; out[i * 4 + 1] = (H[i] >>> 16) & 255;
      out[i * 4 + 2] = (H[i] >>> 8) & 255; out[i * 4 + 3] = H[i] & 255;
    }
    return out;
  }

  function hexOf(bytes) {
    let s = '';
    for (let i = 0; i < bytes.length; i++) s += bytes[i].toString(16).padStart(2, '0');
    return s;
  }

  function hexToBytes(hex) {
    const out = new Uint8Array(hex.length / 2);
    for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.substr(i * 2, 2), 16);
    return out;
  }

  function H(str) { return hexOf(sha256Bytes(toBytes(str))); }

  function HMAC(keyStr, msgStr) {
    let key = toBytes(keyStr);
    if (key.length > 64) key = sha256Bytes(key);
    const kPad = new Uint8Array(64);
    kPad.set(key);
    const ipad = new Uint8Array(64), opad = new Uint8Array(64);
    for (let i = 0; i < 64; i++) { ipad[i] = kPad[i] ^ 0x36; opad[i] = kPad[i] ^ 0x5c; }
    const inner = new Uint8Array(64 + toBytes(msgStr).length);
    inner.set(ipad, 0); inner.set(toBytes(msgStr), 64);
    const innerHash = sha256Bytes(inner);
    const outer = new Uint8Array(64 + 32);
    outer.set(opad, 0); outer.set(innerHash, 64);
    return hexOf(sha256Bytes(outer));
  }

  // Unambiguous canonical serialization (length-prefixed fields)
  function canon(parts) {
    return parts.map(p => {
      const s = String(p);
      return toBytes(s).length + ':' + s;
    }).join('|');
  }

  // Deterministic PRNG for reproducible toy weights & nonces
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const DIM = 8;
  const Q_SCALE = 8; // step Δ = 1/16 = 0.0625

  function makeMat(rows, cols, seed, scale) {
    const rng = mulberry32(seed);
    const m = [];
    for (let i = 0; i < rows; i++) {
      const r = [];
      for (let j = 0; j < cols; j++) r.push((rng() * 2 - 1) * scale);
      m.push(r);
    }
    return m;
  }

  const M1 = makeMat(DIM, DIM, 101, 0.35);
  const M2 = makeMat(DIM, DIM, 202, 0.35);
  const M3 = makeMat(DIM, DIM, 303, 0.35);
  const B1 = makeMat(1, DIM, 104, 0.2)[0];
  const B2 = makeMat(1, DIM, 204, 0.2)[0];
  const B3 = makeMat(1, DIM, 304, 0.2)[0];
  const HEAD = [[0, 0, 0, 0, 0, 0, 0, 0], [-66.60771481, 27.39918717, 8.19826615, -16.77485567, -76.00612951, 59.71386222, 111.81776193, -6.03306383]];
  const HB = [0.5, -28.48726284];

  function matVec(M, x, b) {
    return M.map((row, i) => Math.tanh(row.reduce((s, w, j) => s + w * x[j], 0) + b[i]));
  }

  function matVecLin(M, x, b) {
    return M.map((row, i) => row.reduce((s, w, j) => s + w * x[j], 0) + b[i]);
  }
  function F1(a0) { return matVecLin(M1, a0, B1); }
  function F2(a1) { return matVecLin(M2, a1, B2); }
  function F2Modified(a1) {
    const out = matVec(M2, a1, B2);
    return out.map((v, j) => Math.tanh(v * 1.0 + (j % 2 === 0 ? 0.55 : -0.55)));
  }
  function F3(a2) { return matVecLin(M3, a2, B3); }

  function encodeInput(a0) { return 'E_x:' + a0.map(v => v.toFixed(4)).join(','); }
  function encodeCodes(x) { return x.map(v => Math.max(-128, Math.min(127, Math.round(v * Q_SCALE)))); }
  function decodeCodes(w) { return w.map(v => v / Q_SCALE); }
  function E_a(x) { return '[' + encodeCodes(x).join(',') + ']'; }
  function wireCodesStr(w) { return '[' + w.join(',') + ']'; }

  function classify(y) {
    const logits = HEAD.map((w, k) => w.reduce((s, v, j) => s + v * y[j], 0) + HB[k]);
    return { logits, label: logits[0] >= logits[1] ? 'Car' : 'Truck', cls: logits[0] >= logits[1] ? 0 : 1 };
  }

  // Exact box-constrained optimum inside each quantization cell (linear downstream shards)
  function craftSameBin(a1Clean, wantTargetCls) {
    const codes = encodeCodes(a1Clean);
    const step = 1 / Q_SCALE;
    const half = 0.46 * step; // strictly inside [q - Δ/2, q + Δ/2]
    const zeros = new Array(DIM).fill(0);
    const lgAt = (vec) => {
      const y = F3(F2(vec));
      return HEAD.map(w => w.reduce((s, v, j) => s + v * y[j], 0));
    };
    const l0 = lgAt(zeros);
    const coeff = new Array(DIM).fill(0);
    for (let j = 0; j < DIM; j++) {
      const u = new Array(DIM).fill(0); u[j] = 1;
      const lj = lgAt(u);
      coeff[j] = lj[1] - l0[1] - (lj[0] - l0[0]); // gradient of (logit_1 - logit_0)
    }
    // Maximize margin for wantTargetCls by placing each coordinate at optimal bin corner
    return codes.map((q, j) => {
      const center = q * step;
      const sign = (coeff[j] * (wantTargetCls === 1 ? 1 : -1)) >= 0 ? 1 : -1;
      return center + sign * half;
    });
  }

  const ROUTE_ID = 'route-split-r18';
  const MODEL_VER = 'shard-v1.4';
  const IDS = ['', 'D1-GPU', 'D2-CPU', 'D3-Cloud'];
  const KEYS = { 1: 'SPAC-demo-key-D1', 2: 'SPAC-demo-key-D2', 3: 'SPAC-demo-key-D3' };
  const MUS = {
    1: H(canon([ROUTE_ID, 1, 'E_theta(theta_1)', 'img-d1:v2', 'INT8-qcfg'])),
    2: H(canon([ROUTE_ID, 2, 'E_theta(theta_2)', 'img-d2:v2', 'INT8-qcfg'])),
    3: H(canon([ROUTE_ID, 3, 'E_theta(theta_3)', 'img-d3:v2', 'INT8-qcfg']))
  };

  function randHex(nBytes) {
    const arr = new Uint8Array(nBytes);
    if (global.crypto && global.crypto.getRandomValues) global.crypto.getRandomValues(arr);
    else for (let i = 0; i < nBytes; i++) arr[i] = Math.floor(Math.random() * 256);
    return hexOf(arr);
  }

  function makeCtx(nu, a0) {
    const xHash = H(encodeInput(a0));
    const tExp = '1893456000'; // fixed logical expiry (2030-01-01 UTC), verifier local clock t_now = 1893455100
    const tNow = '1893455100';
    const sid = H(canon([nu, tExp, ROUTE_ID, MODEL_VER, xHash]));
    return { sid, nu, tExp, tNow, routeId: ROUTE_ID, modelVer: MODEL_VER, xHash };
  }

  function makeM(ctx, pos, id, mu, u, v, zPrev) {
    return canon([ctx.sid, ctx.routeId, pos, id, mu, u, v, zPrev]);
  }

  function initialZ(ctx) { return H(canon([ctx.sid, ctx.routeId, ctx.xHash])); }

  // Simulate an honest run on an ordered list of device indices, with optional hooks for adversarial behavior
  // hookOpts: { hopDeviceAtPos: {pos: devIdx}, onBeforeHop(pos, devIdx, state) -> mutate state, omitPositions: [] }
  function simulateChain(ctx, contract, a0, options = {}) {
    const skipSet = new Set(options.skipPositions || []);
    const swaps = options.swaps || null;
    const tamperWireAtHop = options.tamperWireAtHop || null; // device index at which input wire payload gets modified in transit
    const maliciousFloatAtHop1 = options.maliciousFloatAtHop1 || null;
    const modelSwapAtHop2 = !!options.modelSwapAtHop2;
    const contiguousCompromise = !!options.contiguousCompromise; // D1, D2 compromised and collude

    let zPrev = initialZ(ctx);
    let prevFloat = a0.slice();
    let prevCodes = null; // w_{i-1} bytes string
    let prevV = null;
    const records = [];
    const hopViews = [];
    let lastY = null;

    for (let pos = 1; pos <= 3; pos++) {
      if (skipSet.has(pos)) continue;
      let dev = pos;
      let localPos = pos;
      if (swaps) dev = swaps[pos]; // device executing at logical position pos (for swap attack)
      const compromised = contiguousCompromise ? (dev === 1 || dev === 2) : false;

      let aInFloat;
      if (pos === 1) {
        aInFloat = a0.slice();
      } else if (contract === 'tc') {
        aInFloat = decodeCodes(prevCodes.map(Number));
      } else {
        aInFloat = prevFloat.slice();
      }

      // Input digest computed by receiver (honest behavior of hashing received object)
      let u = pos === 1 ? ctx.xHash : (contract === 'tc' ? H(prevCodesStrVal(prevCodes)) : H(E_a(prevFloat)));
      if (prevV !== null) {
        // Note: honest receiver computes digest of what it actually received; for honest relay u equals prevV
      }

      // Local shard computation
      let aOut;
      if (contiguousCompromise && dev === 1) {
        aOut = F1(aInFloat).map(v => Math.tanh(v + 0.42)); // compromised D1 computes wrong function
      } else if (modelSwapAtHop2 && dev === 2) {
        aOut = F2Modified(aInFloat); // swapped model weights at D2
      } else {
        aOut = dev === 1 ? F1(aInFloat) : dev === 2 ? F2(aInFloat) : F3(aInFloat);
      }

      let wireObjStr, wCodes = null, v;
      if (contract === 'tc') {
        wCodes = encodeCodes(aOut);
        wireObjStr = wireCodesStr(wCodes);
        v = H(wireObjStr);
      } else {
        wireObjStr = 'float:[' + aOut.map(n => n.toFixed(4)).join(',') + ']';
        v = H(E_a(aOut));
      }

      // In-transit MITM tampering between hop and next hop is modeled at receiver's input below
      const rec = {
        pos, dev, ID: IDS[dev], mu: MUS[dev], u, v, t: '',
        m: '', zPrev, zNext: '', keyHolder: KEYS[dev], forgedTag: false
      };
      rec.m = makeM(ctx, pos, rec.ID, rec.mu, u, v, zPrev);
      rec.t = HMAC(KEYS[dev], rec.m);
      rec.zPrev = zPrev;
      rec.zNext = H(zPrev + '|' + rec.t);
      records.push(rec);

      hopViews.push({
        dev, pos, u, v, t: rec.t, z: rec.zNext, zPrev, wireObjStr,
        status: (contiguousCompromise && dev <= 2) || (modelSwapAtHop2 && dev === 2) ? 'comp' : 'ok',
        note: compromised ? 'compromised' : 'honest'
      });

      zPrev = rec.zNext;
      prevV = v;
      prevFloat = aOut;
      prevCodes = wCodes ? wCodes.slice() : null;
      if (dev === 3 || pos === 3) lastY = aOut;

      // Simulate wire in-transit tampering right after hop 1 (between D1 and D2) for AIA
      if (tamperWireAtHop && dev === tamperWireAtHop && tamperWireAtHop === 1) {
        if (contract === 'tc') {
          prevCodes = prevCodes.map((c, j) => (j % 2 === 0 ? Math.max(-128, Math.min(127, c + 9)) : c));
        } else {
          prevFloat = prevFloat.map((f, j) => f + (j % 2 === 0 ? 0.21 : -0.17));
        }
      }
    }

    if (options.applySameBin) {
      // Rebuild chain where D1 output float was perturbed within same bin after D1 computed v1
      return simulateSameBinChain(ctx, contract, a0, maliciousFloatAtHop1);
    }

    if (!lastY) lastY = prevFloat;
    return { proof: { y: lastY, zNClaim: zPrev, records }, hopViews, lastY };
  }

  function prevCodesStrVal(codes) { return wireCodesStr(codes); }

  function simulateSameBinChain(ctx, contract, a0, perturbedA1) {
    const a1Clean = F1(a0);
    const codesClean = encodeCodes(a1Clean);
    let zPrev = initialZ(ctx);
    const records = [];
    const hopViews = [];

    // Hop 1 (honest sender encodes/signs clean a1, then within-cell float perturbation occurs before F2 consumes it)
    const u1 = ctx.xHash, v1 = contract === 'tc' ? H(wireCodesStr(codesClean)) : H(E_a(a1Clean));
    const m1 = makeM(ctx, 1, IDS[1], MUS[1], u1, v1, zPrev);
    const t1 = HMAC(KEYS[1], m1);
    const z1 = H(zPrev + '|' + t1);
    records.push({ pos: 1, dev: 1, ID: IDS[1], mu: MUS[1], u: u1, v: v1, t: t1, m: m1, zPrev, zNext: z1 });
    hopViews.push({ dev: 1, pos: 1, u: u1, v: v1, t: t1, z: z1, zPrev, wireObjStr: contract === 'tc' ? wireCodesStr(codesClean) : 'float:[' + a1Clean.map(n => n.toFixed(3)).join(',') + ']', status: 'ok', note: 'honest' });

    // Hop 2 receives wire object: under FF wire float is perturbedA1, under TC wire codes are codesClean
    const u2 = contract === 'tc' ? H(wireCodesStr(codesClean)) : H(E_a(perturbedA1));
    const a2 = contract === 'tc' ? F2(decodeCodes(codesClean)) : F2(perturbedA1);
    const w2 = encodeCodes(a2);
    const v2 = contract === 'tc' ? H(wireCodesStr(w2)) : H(E_a(a2));
    const m2 = makeM(ctx, 2, IDS[2], MUS[2], u2, v2, z1);
    const t2 = HMAC(KEYS[2], m2);
    const z2 = H(z1 + '|' + t2);
    records.push({ pos: 2, dev: 2, ID: IDS[2], mu: MUS[2], u: u2, v: v2, t: t2, m: m2, zPrev: z1, zNext: z2 });
    hopViews.push({ dev: 2, pos: 2, u: u2, v: v2, t: t2, z: z2, zPrev: z1, wireObjStr: contract === 'tc' ? wireCodesStr(w2) : 'float:[' + a2.map(n => n.toFixed(3)).join(',') + ']', status: 'ok', note: 'honest' });

    // Hop 3
    const u3 = contract === 'tc' ? H(wireCodesStr(w2)) : H(E_a(a2));
    const a3 = F3(a2);
    const y = a3;
    const v3 = H(E_a(y)); // final output always bound through E_a(y)
    const m3 = makeM(ctx, 3, IDS[3], MUS[3], u3, v3, z2);
    const t3 = HMAC(KEYS[3], m3);
    const z3 = H(z2 + '|' + t3);
    records.push({ pos: 3, dev: 3, ID: IDS[3], mu: MUS[3], u: u3, v: v3, t: t3, m: m3, zPrev: z2, zNext: z3 });
    hopViews.push({ dev: 3, pos: 3, u: u3, v: v3, t: t3, z: z3, zPrev: z2, wireObjStr: 'y:[' + y.map(n => n.toFixed(3)).join(',') + ']', status: 'ok', note: 'honest' });

    return { proof: { y, zNClaim: z3, records }, hopViews, lastY: y, codesClean, codesPerturbed: encodeCodes(perturbedA1) };
  }

  // Actual Algorithm 1 implementation on verifier side
  function verifyAlgorithm1(proof, ctx, registry, opts = {}) {
    const trace = [];
    const add = (ok, msg, tag, kind) => trace.push({ ok, msg, tag, kind: kind || (ok ? 'ok' : 'fail') });

    const recomputedSid = H(canon([ctx.nu, ctx.tExp, ctx.routeId, ctx.modelVer, ctx.xHash]));
    const sidOk = recomputedSid === ctx.sid;
    const timeOk = Number(ctx.tNow) < Number(ctx.tExp);
    const countOk = proof.records.length === 3;
    add(sidOk && timeOk && countOk,
      `Line 2 · 前置检查：重算 sid = H(ν‖t_exp‖route_id‖model_ver‖x_hash) ${sidOk ? '=' : '≠'} ctx.sid；t_now (${ctx.tNow}) &lt; t_exp (${ctx.tExp})：${timeOk}；元组数 ${proof.records.length} / N = 3`,
      sidOk && timeOk && countOk ? 'PASS' : 'REJECT',
      sidOk && timeOk && countOk ? 'ok' : 'fail');
    if (!(sidOk && timeOk && countOk)) return { accept: false, trace, failedLine: 2 };

    let zPrev = initialZ(ctx);
    add(true, `Line 3 · 初始化链状态 z₀ = H(sid‖route_id‖x_hash) = ${zPrev.slice(0, 16)}…`, 'z₀', 'ok');

    let prevV = null;
    for (let i = 1; i <= 3; i++) {
      const idx = i - 1;
      const R = registry[i];
      const rec = proof.records[idx];
      if (!rec) {
        add(false, `Line 6 · 第 ${i} 个位置缺少记录 Π_${i}`, 'REJECT', 'fail');
        return { accept: false, trace, failedLine: 6 };
      }
      const idMuOk = rec.ID === R.ID && rec.mu === R.mu;
      add(idMuOk, `Line 6 [i=${i}] · 核对注册身份与声明：(ID, μ) = (${rec.ID}, ${rec.mu.slice(0, 10)}…) ${idMuOk ? '=' : '≠'} registry[${i}] = (${R.ID}, ${R.mu.slice(0, 10)}…)`, idMuOk ? 'PASS' : 'REJECT', idMuOk ? 'ok' : 'fail');
      if (!idMuOk) return { accept: false, trace, failedLine: 6, failedHop: i };

      if (i === 1) {
        const u1Ok = rec.u === ctx.xHash;
        add(u1Ok, `Line 7 [i=1] · 输入钉死：u₁ = x_hash (${u1Ok ? '一致' : '不一致：输入被替换'})`, u1Ok ? 'PASS' : 'REJECT', u1Ok ? 'ok' : 'fail');
        if (!u1Ok) return { accept: false, trace, failedLine: 7, failedHop: 1 };
      }

      const mRebuilt = makeM(ctx, i, rec.ID, rec.mu, rec.u, rec.v, zPrev);
      const tRebuilt = HMAC(R.K, mRebuilt);
      const macOk = tRebuilt === rec.t;
      add(macOk, `Line 8–9 [i=${i}] · 重构 m_${i}（用验证者 ctx.sid 与本地链状态 z_${i - 1}）并重算 HMAC_${rec.ID}(m_${i}) ${macOk ? '=' : '≠'} t_${i}`, macOk ? 'PASS' : 'REJECT', macOk ? 'ok' : 'fail');
      if (!macOk) return { accept: false, trace, failedLine: 9, failedHop: i };

      if (i > 1) {
        const adjOk = prevV === rec.u;
        add(adjOk, `Line 10 [i=${i}] · 相邻摘要连续性：v_${i - 1} ${adjOk ? '=' : '≠'} u_${i}（前跳签名承诺的输出编码 vs 本跳实际收到的编码摘要）`, adjOk ? 'PASS' : 'REJECT', adjOk ? 'ok' : 'fail');
        if (!adjOk) return { accept: false, trace, failedLine: 10, failedHop: i };
      }

      zPrev = H(zPrev + '|' + rec.t);
      add(true, `Line 11 [i=${i}] · 递推链状态 z_${i} = H(z_${i - 1}‖t_${i}) = ${zPrev.slice(0, 16)}…`, 'CHAIN OK', 'ok');
      prevV = rec.v;
    }

    // Final checks
    const zClaimOk = proof.zNClaim === zPrev;
    add(zClaimOk, `Line 13a · 终态链值核对：z_N^claim ${zClaimOk ? '=' : '≠'} 本地递推 z_N`, zClaimOk ? 'PASS' : 'REJECT', zClaimOk ? 'ok' : 'fail');
    const yBound = H(E_a(proof.y));
    const yOk = yBound === prevV;
    add(yOk, `Line 13b · 输出绑定：H(E_a(y)) ${yOk ? '=' : '≠'} v_N`, yOk ? 'PASS' : 'REJECT', yOk ? 'ok' : 'fail');
    if (!zClaimOk || !yOk) return { accept: false, trace, failedLine: 13 };

    return { accept: true, trace, failedLine: null };
  }

  function registryMap() {
    return {
      1: { ID: IDS[1], mu: MUS[1], K: KEYS[1] },
      2: { ID: IDS[2], mu: MUS[2], K: KEYS[2] },
      3: { ID: IDS[3], mu: MUS[3], K: KEYS[3] }
    };
  }

  // Run a full scenario and package everything for UI
  function runScenario({ scenario, contract, tier, frameHonest, nonceHex }) {
    const nu = nonceHex || randHex(16);
    const a0 = [0.31, -0.42, 0.55, 0.18, -0.27, 0.63, 0.44, -0.15];
    const a0CleanRun = contract === 'tc' ? F3(F2(decodeCodes(encodeCodes(F1(a0))))) : F3(F2(F1(a0)));
    const cleanCls = classify(a0CleanRun);
    const ctx = makeCtx(nu, a0);
    const registry = registryMap();
    const R = registry;

    let proof, hopViews, trace = [], verdict = 'Accept', tone = 'accept', title = '', desc = '';
    let notesHtml = '', baselines = {}, failedLineLabel = '';
    let verifierCtx = ctx;
    let stdVerify = null;
    const cleanAccText = `干净输出分类：<strong>${cleanCls.label}</strong>（logits: [${cleanCls.logits.map(v => v.toFixed(3)).join(', ')}]）`;

    if (scenario === 'honest') {
      ({ proof, hopViews } = simulateChain(ctx, contract, a0));
      stdVerify = verifyAlgorithm1(proof, ctx, R); trace = stdVerify.trace;
      verdict = 'Accept'; tone = 'accept';
      title = '验证通过（Accept）——良性基线';
      desc = '新鲜 sid、注册声明 μᵢ、逐跳 HMAC 标签、相邻编码摘要 vᵢ₋₁ = uᵢ、链状态 zᵢ 与最终输出编码 H(E_a(y)) = v_N 全部一致。';
      notesHtml = `<p>同一套流程在诚实执行下开销仅为每跳一次 HMAC 与少量哈希。点击右上角「↻ 抽取新鲜 ν 并重跑」可观察：ν 改变后 sid、z₀ 与所有下游标签 tᵢ 全部刷新，旧证明无法复用。</p><p>${cleanAccText}。当前契约下模型输出编码与签名承诺一致。</p>`;
      baselines = { B: ['Accept', '末端 HMAC 与输出匹配均通过'], 'C-1': ['Accept', '独立标签与相邻摘要一致'], 'C-2': ['Accept', '独立标签合法'], E: ['Accept', '设备注册状态合法'], SPAC: ['Accept', '完整协议检查通过'] };
    }

    else if (scenario === 'proxy') {
      // Proxy node runs substitute model on one machine, tries to forge hop records for D1 & D2 without their keys
      const res = simulateChain(ctx, contract, a0);
      proof = JSON.parse(JSON.stringify(res.proof));
      hopViews = res.hopViews.map(h => ({ ...h }));
      // Adversary replaces actual compute path by proxy: keeps real D1 record, but fabricates D2 participation tag (no K2)
      proof.records[1].t = HMAC('attacker-guessed-key', 'forged-tag-' + nu);
      proof.records[1].m = '(attacker cannot construct valid HMAC under K2)';
      // Note: verifier reconstructs m2 with its own fields; tag fails check
      hopViews[1].status = 'bad';
      hopViews[1].note = 'proxy fabricated tag (no K₂)';
      stdVerify = verifyAlgorithm1(proof, ctx, R); trace = stdVerify.trace;
      verdict = 'Reject'; tone = 'reject'; failedLineLabel = 'Algorithm 1 Line 9（HMAC 标签不匹配）';
      title = '拒绝（Reject）——代理节点被识破';
      desc = '代理复制了公开的 ID₂ 与注册声明 μ₂（这些字段验证通过！），但没有共享密钥 K₂，无法为伪造的消息生成合法 HMAC，在第 2 跳标签校验处断链。';
      notesHtml = `<p><strong>对应保证：</strong>PPA-1（不可伪造参与标签）与 Theorem 1。论文实测中，full-model oracle 代理在 Baseline A 上 ASR = 1.0（完全骗过输出阈值检查），而 SPAC 在主网格 FAR = 0/1000（UB 0.30%）。</p><p><em>若代理进一步“完全不走原链、只拿末端结果”并试图持有末端密钥绕过 B，只要中间 honest 节点未参与，SPAC 依然因其缺失合法链式标签而拒绝（对比 Table XII Oracle proxy 行）。</em></p>`;
      baselines = { B: ['Accept (320/320)', 'Table XII：同输出代理+末端钥可骗过 B'], 'C-1': ['Reject (0/320)', '无 K₂ 伪造标签不合法'], 'C-2': ['Reject (0/320)', '无 K₂ 伪造标签不合法'], E: ['Reject (0/320)', 'CRA 设备清单不符（Table XII）'], SPAC: ['Reject (0/320)', 'Line 9 HMAC 校验失败'] };
    }

    else if (scenario === 'skip') {
      // Physically skip D2: D1 -> D3 directly, D3 signs at logical position 2 (or keeps ID_3)
      const sim = simulateChain(ctx, contract, a0, { skipPositions: [2] });
      // Recompute D3's hop as position 2 with u_3 = digest of wire from D1
      proof = sim.proof;
      hopViews = sim.hopViews;
      // Re-sign hop 2 honestly by D3 at its position (so only 2 tuples exist, u at record 2 equals v_1 because no MITM)
      const rec1 = proof.records[0];
      const z1 = rec1.zNext;
      const u2 = rec1.v;
      // Build record 2 cleanly with actual F3 output
      const aInD3 = contract === 'tc' ? decodeCodes(encodeCodes(F1(a0))) : F1(a0);
      const ySkip = F3(aInD3);
      const wSkip = encodeCodes(ySkip);
      const v2Skip = H(wireCodesStr(wSkip));
      const m2Skip = makeM(ctx, 2, IDS[3], MUS[3], u2, v2Skip, z1);
      const t2Skip = HMAC(KEYS[3], m2Skip);
      proof = { y: ySkip, zNClaim: H(z1 + '|' + t2Skip), records: [rec1, { pos: 2, dev: 3, ID: IDS[3], mu: MUS[3], u: u2, v: v2Skip, t: t2Skip, m: m2Skip, zPrev: z1, zNext: H(z1 + '|' + t2Skip) }] };
      hopViews = [
        hopViews[0],
        { dev: 2, pos: 2, status: 'skip', note: 'skipped (bypassed)', u: '—', v: '—', t: '—', z: '—', wireObjStr: '被跳过' },
        { dev: 3, pos: 3, u: u2, v: v2Skip, t: t2Skip, z: proof.zNClaim, zPrev: z1, wireObjStr: 'y:[' + ySkip.map(n => n.toFixed(3)).join(',') + ']', status: 'warn', note: 'executed out of position (pos 2, ID₃)' }
      ];
      stdVerify = verifyAlgorithm1(proof, ctx, R); trace = stdVerify.trace;
      verdict = 'Reject'; tone = 'reject'; failedLineLabel = 'Algorithm 1 Line 2（元组数量 ≠ N）';
      title = '拒绝（Reject）——跳过 D₂ 被检测';
      desc = '链上只产生了 2 条逐跳记录（D₁ 与 D₃），验证者在 Line 2 前置检查即发现 #tuples(P) = 2 ≠ N = 3。即便攻击者填充伪造第 3 条记录，Line 6 的注册位置核对与 Line 9 的 HMAC 也会将其拦截。';
      notesHtml = `<p><strong>为什么末端 HMAC（Baseline B）挡不住？</strong>只要末端 D₃ 真实运行并签了自己的 HMAC，只看末端标签的审计就会放行；而 SPAC 要求从位置 1 到 N 的完整有序证明。</p><p>${cleanAccText}；跳过 D₂ 后输出变为 logits [${classify(ySkip).logits.map(v => v.toFixed(3)).join(', ')}]（分类：${classify(ySkip).label}）。</p>`;
      baselines = { B: ['放行', 'D₃ 用真钥签了自己的输出（机制对照）'], 'C-1': ['视位置绑定而定', 'SPAC 额外强制 (ID,μ) 与注册位置 i 一致'], 'C-2': ['易漏检', '缺少完整会话与位置链绑定'], E: ['可检部分注册异常', 'CRA 不审计会话内逐跳执行顺序'], SPAC: ['Reject', 'Line 2：元组数 ≠ N'] };
    }

    else if (scenario === 'swap') {
      // Compromised D2, D3 swap logical signing order with real keys (each record signed with own key at claimed position)
      // Build records for pos 1 (D1), pos 2 signed by D3's identity/key, pos 3 signed by D2's identity/key
      const z0 = initialZ(ctx);
      const u1 = ctx.xHash;
      const a1 = F1(a0);
      const w1 = encodeCodes(a1);
      const v1 = contract === 'tc' ? H(wireCodesStr(w1)) : H(E_a(a1));
      const m1 = makeM(ctx, 1, IDS[1], MUS[1], u1, v1, z0), t1 = HMAC(KEYS[1], m1), z1 = H(z0 + '|' + t1);
      const r1 = { pos: 1, dev: 1, ID: IDS[1], mu: MUS[1], u: u1, v: v1, t: t1, m: m1, zPrev: z0, zNext: z1 };

      // Order [D1, D3, D2] with 3 records so it fails specifically at Line 6 position binding.
      const a2actual = F3(contract === 'tc' ? decodeCodes(w1) : a1);
      const u2s = v1, v2s = H(wireCodesStr(encodeCodes(a2actual)));
      const m2s = makeM(ctx, 2, IDS[3], MUS[3], u2s, v2s, z1), t2s = HMAC(KEYS[3], m2s), z2s = H(z1 + '|' + t2s);
      const r2s = { pos: 2, dev: 3, ID: IDS[3], mu: MUS[3], u: u2s, v: v2s, t: t2s, m: m2s, zPrev: z1, zNext: z2s };
      const m3s = makeM(ctx, 3, IDS[2], MUS[2], v2s, v2s, z2s), t3s = HMAC(KEYS[2], m3s), z3s = H(z2s + '|' + t3s);
      const r3s = { pos: 3, dev: 2, ID: IDS[2], mu: MUS[2], u: v2s, v: v2s, t: t3s, m: m3s, zPrev: z2s, zNext: z3s };
      proof = { y: a2actual, zNClaim: z3s, records: [r1, r2s, r3s] };
      hopViews = [
        { dev: 1, pos: 1, u: u1, v: v1, t: t1, z: z1, zPrev: z0, wireObjStr: contract === 'tc' ? wireCodesStr(w1) : 'float a₁', status: 'ok', note: 'honest pos 1' },
        { dev: 3, pos: 2, u: u2s, v: v2s, t: t2s, z: z2s, zPrev: z1, wireObjStr: '由 D₃ 提前执行并签 pos=2', status: 'bad', note: 'D₃ 出现在位置 2（期望 ID₂）' },
        { dev: 2, pos: 3, u: v2s, v: v2s, t: t3s, z: z3s, zPrev: z2s, wireObjStr: '由 D₂ 延后执行并签 pos=3', status: 'bad', note: 'D₂ 出现在位置 3（期望 ID₃）' }
      ];
      stdVerify = verifyAlgorithm1(proof, ctx, R); trace = stdVerify.trace;
      verdict = 'Reject'; tone = 'reject'; failedLineLabel = 'Algorithm 1 Line 6（位置 i 的 (ID_i, μ_i) 与注册库不符）';
      title = '拒绝（Reject）——逻辑顺序重签被位置绑定拦截';
      desc = '攻击者使用 D₂、D₃ 的真实密钥，按新顺序构造了自洽的 mᵢ 与 HMAC（甚至链状态 zᵢ 也是连续递推的），但 mᵢ 中绑定的位置 i 与记录里的 ID 暴露了顺序：位置 2 出现 ID₃ ≠ R[2].ID。';
      notesHtml = `<p><strong>这正是 Table XII「逻辑顺序重签（恒等链）」一行揭示的差异：</strong>Baseline C-1 没有位置与链式绑定（放行 320/320），Baseline B 只看末端（放行 320/320）；SPAC 通过位置注册核对（Line 6）与前驱链状态拒绝全部重排（0/320，UB 0.009）。</p>`;
      baselines = { B: ['320/320 放行', 'Table XII 第 5 行'], 'C-1': ['320/320 放行', 'Table XII：无 zᵢ 时恒等链重排放行'], 'C-2': ['320/320 放行', 'Table XII 第 5 行'], E: ['0/320 拒绝', 'Table XII：CRA 核对设备声明清单'], SPAC: ['0/320 拒绝', 'Table XII + Line 6 位置绑定'] };
    }

    else if (scenario === 'replay') {
      // Honest proof generated under old nonce nu_old; verifier issues fresh ctx with new nonce for this run
      const oldCtx = makeCtx('old-nonce-' + nu.slice(0, 24), a0);
      const oldSim = simulateChain(oldCtx, contract, a0);
      proof = oldSim.proof;
      verifierCtx = ctx; // fresh session context!
      hopViews = oldSim.hopViews.map(h => ({ ...h, note: '来自旧会话 sid_old 的签名记录' }));
      stdVerify = verifyAlgorithm1(proof, verifierCtx, R); trace = stdVerify.trace;
      verdict = 'Reject'; tone = 'reject'; failedLineLabel = 'Algorithm 1 Line 9（用新会话 sid 重构 mᵢ 导致 HMAC 失配）';
      title = '拒绝（Reject）——跨会话重放失效';
      desc = '提交的证明 P_old 在旧会话里完全合法，但验证者本次会话的 ctx 携带了新鲜随机数 ν_new 与新的 sid_new。Algorithm 1 用验证者本地 ctx.sid 与 z₀ 重构 mᵢ 并重算 zᵢ，旧标签自然对不上。';
      notesHtml = `<p><strong>细节：</strong>Line 2 首先确认 ctx 自身的 sid 与其字段 (ν, t_exp, route_id, model_ver, x_hash) 一致（防止伪造上下文），Line 3 用该新鲜 sid 初始化 z₀，Line 8–9 用该 sid 重构 mᵢ。因为 sid 嵌入 mᵢ，即便攻击者保持原证明的所有 uᵢ、vᵢ 不变，也无法复用旧 tᵢ。</p><p class="tag tag-info" style="margin-top:4px;">旧会话 sid_old = ${oldCtx.sid.slice(0, 24)}…</p> <p class="tag tag-indigo" style="margin-top:4px;">新会话 sid_new = ${ctx.sid.slice(0, 24)}…</p>`;
      baselines = { B: ['拒绝跨会话重放', 'B 同样包含 sid（但绑不住中间跳）'], 'C-1': ['若消息含 sid 可挡跨会话', '但不绑前驱链，易受同会话内拼接'], 'C-2': ['若消息无会话绑定则放行', 'Table XII 揭示同会话拼接风险'], E: ['不防会话级激活重放', 'CRA 只管设备注册状态'], SPAC: ['Reject', 'sid + ν + t_exp 会话绑定'] };
    }

    else if (scenario === 'aia') {
      // MITM tampers activation between D1 and D2; D2 & D3 honest (sign what they actually receive!)
      ({ proof, hopViews } = simulateChain(ctx, contract, a0, { tamperWireAtHop: 1 }));
      hopViews[1].status = 'bad';
      hopViews[1].note = '收到被注入的激活并诚实签名';
      stdVerify = verifyAlgorithm1(proof, ctx, R); trace = stdVerify.trace;
      verdict = 'Reject'; tone = 'reject'; failedLineLabel = 'Algorithm 1 Line 10（相邻摘要 v₁ ≠ u₂ 不连续）';
      title = '拒绝（Reject）——所有 HMAC 都合法，但 v₁ ≠ u₂ 抓住了注入！';
      desc = '网络中间人篡改了 D₁ → D₂ 之间的线上载荷。D₂ 是 honest 节点，它对“实际收到的字节”计算 u₂ 并用真密钥 K₂ 签名——所以 t₂ 是合法 HMAC、z₂ 也正确链接！唯一不一致的是 D₁ 承诺的 v₁ 与 D₂ 报告的 u₂。';
      notesHtml = `<p><strong>为什么这条轨迹如此重要？</strong>它说明仅靠“每跳 HMAC 合法 + z 链递推”不足以阻止传输途中的载荷替换：还必须显式强制相邻摘要等式 $v_{i-1} = u_i$。这正是 Table XII 中 Baseline C-2（无连续性，AIA-1 放行 320/320）与 C-1（保留连续性，0/320）的分水岭；CRA（Baseline E）同样放行全部注入（AIR = 1.0）。</p><p>点击「↻ 抽取新鲜 ν」上方契约切换为 <code>float forwarding</code> 或 <code>transmitted codes</code>，可看到无论哪种契约，D₂ 都对收到的对象算 u₂，因此都会触发 Line 10。</p>`;
      baselines = { B: ['0/320 拦截', 'Table XII AIA-1 行（B 比对 y_ref）'], 'C-1': ['0/320 拦截', 'Table XII：保留 v_{i−1}=u_i 可挡注入'], 'C-2': ['320/320 放行', 'Table XII：去掉连续性后注入全部放行'], E: ['320/320 放行', 'Table XII：CRA 完全看不见激活注入'], SPAC: ['0/320 拒绝', 'Line 10：v₁ ≠ u₂'] };
    }

    else if (scenario === 'samecell') {
      const a1Clean = F1(a0);
      const targetCls = cleanCls.cls === 0 ? 1 : 0;
      const perturbedA1 = craftSameBin(a1Clean, targetCls);
      const sim = simulateSameBinChain(ctx, contract, a0, perturbedA1);
      proof = sim.proof; hopViews = sim.hopViews;
      stdVerify = verifyAlgorithm1(proof, ctx, R); trace = stdVerify.trace;
      const attackedCls = classify(proof.y);
      const codesSame = JSON.stringify(sim.codesClean) === JSON.stringify(sim.codesPerturbed);
      if (contract === 'ff') {
        tone = 'warn-accept'; verdict = 'Accept';
        hopViews[1].status = 'bad';
        hopViews[1].note = 'F₂ 吃进了同格扰动浮点！';
        title = `验证通过（Accept），但预测被翻转：${cleanCls.label} → ${attackedCls.label}！`;
        desc = `虽然 a₁' 与 a₁ 落在完全相同的量化格里（E_a(a₁') = E_a(a₁)：成立，因此 v₁ = u₂ 成立、全部 HMAC 合法），但 float forwarding 模式下 F₂ 直接消费“未量化的受扰浮点”计算，导致输出翻转。`;
        notesHtml = `<p><strong>论文实证对应（Sec. 5.4）：</strong>在 Split ResNet-18 的 boundary 1 上，PGD 10 步造成 67/96（69.8%）有害事件，50/200 步达 69/96（71.9%）；boundary 2 为 19.8% / 20.8%。<em>Lossy-encoding equality cannot guarantee semantic equivalence under float forwarding.</em></p>
        <div class="table-wrap"><table class="booktabs"><thead><tr><th>对比项</th><th>干净输入</th><th>same-bin 扰动后</th><th>是否变化</th></tr></thead><tbody>
        <tr><td>整数码 E_a 编码（前 5 维）</td><td><code>[${sim.codesClean.slice(0, 5).join(',')}…]</code></td><td><code>[${sim.codesPerturbed.slice(0, 5).join(',')}…]</code></td><td><span class="tag tag-ok">完全一致</span></td></tr>
        <tr><td>送入 F₂ 的浮点前 3 维</td><td><code>[${a1Clean.slice(0, 3).map(n => n.toFixed(4)).join(', ')}]</code></td><td><code>[${perturbedA1.slice(0, 3).map(n => n.toFixed(4)).join(', ')}]</code></td><td><span class="tag tag-bad">已被修改</span></td></tr>
        <tr><td>最终分类 / logits</td><td>${cleanCls.label} [${cleanCls.logits.map(n => n.toFixed(3)).join(', ')}]</td><td>${attackedCls.label} [${attackedCls.logits.map(n => n.toFixed(3)).join(', ')}]</td><td><span class="tag tag-bad">翻转</span></td></tr>
        </tbody></table></div>
        <p style="font-size:12.5px;color:var(--muted);">注：模拟器将 E_a 按 round(x·8) 整数量化（步长 Δ = 1/8），区间中心 q·Δ 加减 0.46·Δ 严格不跨格。</p>`;
        baselines = { B: ['无法区分同格语义翻转', 'B 只验末端 HMAC 与 y_ref'], 'C-1': ['放行（摘要链一致）', 'E_a 编码相等 → 摘要相等'], 'C-2': ['放行', 'E_a 编码相等 → 摘要相等'], E: ['放行', 'CRA 不感知激活内容'], SPAC: ['Accept（FF 残余风险）', '论文明确承认：FF 下 same-bin 为残余风险'] };
      } else {
        tone = 'accept'; verdict = 'Accept';
        title = `验证通过（Accept）且预测保持正确：${attackedCls.label}（0 有害翻转）`;
        desc = `同样做了 same-bin 浮点扰动，但在 transmitted codes 下线上传输的对象是整数码 w₁ = E_a(a₁') = E_a(a₁)，字节与干净输入一模一样！D₂ 解码 w₁ 后得到的也是干净的规范量化张量，扰动根本进不了 F₂。`;
        notesHtml = `<p><strong>为什么验证依然 Accept，而论文称之为“缓解成功”？</strong>因为被扰动的是进入编码器前的浮点；线上传输的字节没有改变（网络中间人也改不了字节，否则 H(w₁^recv) ≠ v₁ 会在 Line 10 被拒）。所以 96/96 输入全部验证通过、且分类保持干净结果——这就是论文原文 “verification accepts and preserves correctness on 96/96 inputs” 的精确含义。</p>
        <div class="table-wrap"><table class="booktabs"><thead><tr><th>对比项</th><th>干净输入</th><th>same-bin 扰动后（TC）</th><th>结果</th></tr></thead><tbody>
        <tr><td>线上整数码 w₁（前 5 维）</td><td><code>[${sim.codesClean.slice(0, 5).join(',')}…]</code></td><td><code>[${sim.codesClean.slice(0, 5).join(',')}…]</code></td><td><span class="tag tag-ok">字节完全相同</span></td></tr>
        <tr><td>D₂ 实际计算输入（Decode(w₁) 前 3 维）</td><td><code>[${decodeCodes(sim.codesClean).slice(0, 3).map(n => n.toFixed(4)).join(', ')}]</code></td><td><code>[${decodeCodes(sim.codesClean).slice(0, 3).map(n => n.toFixed(4)).join(', ')}]</code></td><td><span class="tag tag-ok">完全相同</span></td></tr>
        <tr><td>最终分类 / logits</td><td>${cleanCls.label} [${cleanCls.logits.map(n => n.toFixed(3)).join(', ')}]</td><td>${attackedCls.label} [${attackedCls.logits.map(n => n.toFixed(3)).join(', ')}]</td><td><span class="tag tag-ok">保持正确</span></td></tr>
        </tbody></table></div>
        <p style="margin-top:8px;">切换到上方 <strong>float forwarding</strong> 对比同一攻击：在相同扰动下输出翻转！论文在完整 10,000 张 CIFAR-10 测试集上验证传整数码准确率仅从 84.17% 变为 84.16%（差 0.01 pp）。</p>`;
        baselines = { B: ['末端机制无法消除链路语义歧义', '依赖参考输出比对'], 'C-1': ['TC 契约下同样保持正确', '因编码与解码输入规范一致'], 'C-2': ['TC 契约下同样保持正确', '同上'], E: ['不涉及数值契约', 'CRA 不处理激活编码'], SPAC: ['Accept + 预测不变', '96/96 验证通过且正确，0 有害事件'] };
      }
    }

    else if (scenario === 'aia4') {
      // D1 and D2 compromised contiguous sub-chain; recompute self-consistent (u,v,t) with own keys
      ({ proof, hopViews } = simulateChain(ctx, contract, a0, { contiguousCompromise: true }));
      if (frameHonest) {
        // Additionally try to frame honest D3 by fabricating its hop-3 record without participation / without K3
        proof.records[2] = {
          ...proof.records[2],
          t: HMAC('attacker-no-K3-key', 'fabricate-honest-D3'),
          u: proof.records[1].v, v: proof.records[1].v
        };
        hopViews[2].status = 'bad';
        hopViews[2].note = '伪造未参与 honest 节点 D₃ 的标签';
      }
      stdVerify = verifyAlgorithm1(proof, ctx, R); trace = stdVerify.trace;
      if (!frameHonest) {
        tone = 'warn-accept'; verdict = 'Accept';
        title = '验证通过（Accept）——这是预期的负面对照结果（OOS-1）';
        desc = 'D₁ 与 D₂ 被攻陷后用各自真密钥对篡改后的激活重新计算了自洽的 (uᵢ, vᵢ, tᵢ, zᵢ)，相邻摘要 v₁ = u₂ 吻合、HMAC 全对。SPAC 按设计接受——被控跳“算得对不对”属于 OOS-1。';
        notesHtml = `<p><strong>与 Theorem 1 是否矛盾？完全不矛盾。</strong>Theorem 1 保护的是<strong>未实际参与的 honest 节点不被诬陷</strong>。在 AIA-4 中，所有签名节点都是真参与签名的被控节点，它们对自己密钥签名的行为是合法的；下游 honest 节点 D₃ 收到了自洽的输入摘要并诚实执行。</p><p><strong>互补方案：</strong>若需保证被控跳的 $a_i = F_i(\theta_i, a_{i-1})$ 计算正确，需叠加零知识证明（ZKML）或轻量可验证计算。勾选上方「同时尝试诬陷未参与的 honest 节点 D₃」可立即看到同一攻击在越出 OOS 边界时被 Line 9 拒绝。</p>`;
        baselines = { B: ['可能放行（若末端配合/比对失效）', '取决于输出是否改变'], 'C-1': ['放行（被控跳重签自洽）', '同样不验证计算正确性'], 'C-2': ['放行', '同上'], E: ['若设备状态已被骗则放行', 'CRA 同样不管单次计算正确性'], SPAC: ['Accept（OOS-1 负对照）', '论文 Sec. 5.6 确认的预期行为'] };
      } else {
        verdict = 'Reject'; tone = 'reject'; failedLineLabel = 'Algorithm 1 Line 9（伪造 honest 节点 D₃ 的 HMAC）';
        title = '拒绝（Reject）——一旦越界诬陷未参与 honest 节点，立即回到 PPA 保护范围！';
        desc = '当攻击者不止在被控子链内自洽重签，还试图让未参与的 honest 节点 D₃ “被算作参与了本次会话”时，由于攻击者没有 K₃，伪造的 t₃ 在 Line 9 立即失败。这就是 Theorem 1 的 EUF-CMA 归约！';
        notesHtml = `<p><strong>一张图看懂 PPA 与 OOS 的分界：</strong>攻击者拥有 <code>C = {D₁, D₂}</code> 的真密钥，它可以任意替 D₁、D₂ 产生合法标签（它们本来就可作恶）；但诚实集合 <code>U = [N] \\ C = {D₃}</code> 中的未参与节点绝不可能被无代价地诬陷。勾选框清空即可回到纯 AIA-4 负对照。</p>`;
        baselines = { B: ['取决于末端签名', '无法为缺失的 D₃ 签名提供通用保护'], 'C-1': ['拦截无 K₃ 伪造', '独立 HMAC 也不可伪造'], 'C-2': ['拦截无 K₃ 伪造', '同上'], E: ['拦截设备身份伪造', 'CRA 验证设备身份'], SPAC: ['Reject（PPA-1 生效）', 'Theorem 1：诬陷 honest 需伪造 MAC'] };
      }
    }

    else if (scenario === 'tamu') {
      ({ proof, hopViews } = simulateChain(ctx, contract, a0, { modelSwapAtHop2: true }));
      const baseVerify = verifyAlgorithm1(proof, ctx, R);
      if (tier === 'ta3') {
        trace = baseVerify.trace.slice();
        trace.splice(7, 0, { ok: true, kind: 'warn', tag: 'TA-3 声明核对', msg: `TA-3 声明层检查：D₂ 提交的 μ₂ = ${MUS[2].slice(0, 16)}… 与注册库完全一致（攻击者照报了注册 μ₂）。但 D₂ 本地实际执行的模型分片已被偷换为 θ₂'！` });
        ({ trace } = { trace });
        verdict = 'Accept'; tone = 'warn-accept';
        title = '验证通过（Accept）——TA-3 只保证“申报一致”，不保证实际运行模型（OOS-2）';
        desc = '被攻陷节点持有合法密钥 K₂，它对真实的输入和真实的（篡改后的）输出摘要计算了合法 HMAC，并如实填写了注册时的 μ₂。所有 Line 1–14 检查全部通过。';
        notesHtml = `<p><strong>负面对照意义：</strong>这精确演示了论文 Sec. 3.4 与 Sec. 5.6 的声明——在 TA-3 基线下，验证建立的是<strong>与注册声明的一致性</strong>，而非正在执行的二进制或模型权重本身。请切换上方 <strong>TA-4 硬件测量</strong> 观察同一攻击如何被拒绝。</p><p style="font-size:13px;color:var(--muted);">${cleanAccText}；D₂ 偷换模型后最终 logits 变为 [${classify(proof.y).logits.map(v => v.toFixed(3)).join(', ')}]（${classify(proof.y).label}），而证明链依然自洽。</p>`;
        baselines = { B: ['取决于 y 是否匹配 y_ref', '若模型差异未改变末端比对结果则放行'], 'C-1': ['放行', '自洽 HMAC 与连续摘要全部成立'], 'C-2': ['放行', '同上'], E: ['若未做运行时测量同样放行', '纯静态注册信息不感知运行时换模型'], SPAC: [`Accept（${tier.toUpperCase()} · OOS-2）`, '需升级 TA-4 解决'] };
      } else {
        // TA-4: simulated trusted measurement prior to signing binds actual shard to hardware evidence
        const actualShardDigest = H('E_theta(theta_2_PRIME_SWAPPED)');
        const measuredMu = H(canon([ctx.routeId, 2, actualShardDigest, 'img-d2:v2', 'INT8-qcfg']));
        trace = baseVerify.trace.map(item => item); // underlying cryptographic chain still valid
        const muLineIdx = trace.findIndex(t => t.msg.indexOf('Line 6 [i=2]') === 0);
        const ta4Trace = trace.slice(0, muLineIdx + 1);
        ta4Trace.push({
          ok: false, kind: 'fail', tag: 'REJECT (TA-4)',
          msg: `TA-4 硬件测量背书检查：验证者校验 D₂ 的 TEE quote / measured boot 证据，解出当前实测分片承诺 μ₂^measured = H(route‖2‖E_θ(θ₂')‖…) = ${measuredMu.slice(0, 16)}… ≠ 注册库 μ₂ = ${MUS[2].slice(0, 16)}…（与 sim 中声明绑定对应的密码学标签一样不可伪造）`
        });
        trace = ta4Trace;
        verdict = 'Reject'; tone = 'reject'; failedLineLabel = 'TA-4 硬件测量背书核对（扩展 Line 6 的声明一致性）';
        title = '拒绝（Reject）——TA-4 用硬件测量识破了“偷换模型却照报 μᵢ”';
        desc = '开启签名前的可信测量组件（模拟 measured boot / TEE quote）后，硬件证据承诺的是当前实际加载的模型分片摘要 E_θ(θ₂\')，而非节点自报的字符串。实测承诺与注册 μ₂ 不一致，证明被拒绝。';
        notesHtml = `<p><strong>注意对比：</strong>在上方的「实时密码学字段」页签中，HMAC 与链状态本身在密码学上仍然是自洽的——TA-4 增加的是<strong>声明来源的可信度</strong>（由硬件背书而非自我声明），这正是 Sec. 5.6 “enabling a simulated trusted-measurement component prior to signing rejects the mismatch” 的含义。</p>`;
        baselines = { B: ['无硬件声明保护', '不核对模型测量值'], 'C-1': ['仍放行', '无硬件测量绑定'], 'C-2': ['仍放行', '无硬件测量绑定'], E: ['取决于 CRA 是否含运行时测量', '基础 CRA 校验注册声明'], SPAC: [`Reject（${tier.toUpperCase()}）`, '硬件测量 μ₂^measured ≠ μ₂ 注册值'] };
      }
      if (tier === 'ta4') {
        // remove hop trace items after failure for clean presentation
        trace = trace.filter((t, idx) => idx <= trace.findIndex(x => !x.ok));
      }
      hopViews[1].status = 'comp';
      hopViews[1].note = tier === 'ta4' ? 'D₂ 偷换模型 θ₂′ → TA-4 检出' : 'D₂ 偷换模型 θ₂′ 但照报 μ₂';
    }

    if (stdVerify && scenario !== 'tamu') {
      verdict = stdVerify.accept ? 'Accept' : 'Reject';
      failedLineLabel = stdVerify.failedLine ? `Algorithm 1 Line ${stdVerify.failedLine} 校验失败` : '';
    }

    // Attach verifier context info for UI
    return {
      scenario, contract, tier, frameHonest, ctx, verifierCtx, proof, hopViews, trace,
      verdict, tone, title, desc, notesHtml, baselines, failedLineLabel,
      registry: R,
      encodeInputStr: encodeInput(a0), a0,
      cleanOutput: a0CleanRun
    };
  }

  global.SPACCrypto = { H, HMAC, hexToBytes, canon, runScenario };
})(typeof window !== 'undefined' ? window : globalThis);
