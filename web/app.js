"use strict";
(async () => {
const css = getComputedStyle(document.documentElement), col = n => css.getPropertyValue(n).trim();
const INK = col("--ink"), BLUE = col("--blue"), CORAL = col("--coral"), OVER = col("--over"), SOFT = col("--soft"), RULE = col("--rule"), PAPER = col("--paper");
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = id => document.getElementById(id);

// ------------------------------------------------------------------ engine
const get = async n => window.ASSETS ? Uint8Array.from(atob(window.ASSETS[n]), c => c.charCodeAt(0)).buffer : (await fetch(n)).arrayBuffer();
const [wasm, model, rowsBuf, labelsBuf] = await Promise.all(["pretick.wasm", "model.bin", "rows.f32", "labels.u8"].map(get));
const w = (await WebAssembly.instantiate(wasm, {})).instance.exports;
const mem = new Float32Array(w.memory.buffer), eng = w.pt_engine(), buf = w.pt_buffer(), IN = buf >> 2, OUT = IN + 4096;
mem.set(new Float32Array(model), w.pt_weights(eng) >> 2);
const X = new Float32Array(rowsBuf), Y = new Uint8Array(labelsBuf), N = Y.length;
w.pt_reset(eng);

// Browser clocks are coarse, but the average of many coarse readings is still right.
const time = { tick: [0, 0], prep: [0, 0], full: [0, 0] };
const add = (k, a, b) => { time[k][0] += b - a; time[k][1]++; };
const us = k => time[k][1] ? Math.max(.1, 1000 * time[k][0] / time[k][1]) : 0;
let at = 0, seen = 0, checked = 0, differ = 0;
const pred = new Float32Array(N * 3).fill(-1);
function step(check) {
  if (at >= N) { at = 0; seen = 0; w.pt_reset(eng); }
  const i = at++; seen++;
  mem.set(X.subarray(i * 40, i * 40 + 40), IN);
  const a = performance.now(), ok = w.pt_tick(eng, buf, buf + 16384), b = performance.now();
  w.pt_prepare(eng, 1 << 30);
  const c = performance.now();
  if (seen > 150) { add("tick", a, b); add("prep", b, c); }
  if (!ok) return;
  const y = [mem[OUT], mem[OUT + 1], mem[OUT + 2]], top = Math.max(...y), e = y.map(v => Math.exp(v - top)), s = e[0] + e[1] + e[2];
  // labels in the data: 1 up, 2 flat, 3 down
  pred.set(e.map(v => v / s), i * 3);
  if (check) {
    mem.set(X.subarray((i - 99) * 40, (i + 1) * 40), IN);
    const f = performance.now(); w.pt_full(eng, buf, buf + 16384); add("full", f, performance.now());
    checked++;
    if (y.some((v, k) => v !== mem[OUT + k])) differ++;
  }
}

// ------------------------------------------------------------------ order book
const TICK = 1e-4, book = $("book"), px = v => Math.round(v / TICK);
const mids = new Float32Array(N); for (let i = 0; i < N; i++) mids[i] = (X[i * 40] + X[i * 40 + 2]) / 2 / TICK;
const sizes = []; for (let i = 0; i < N; i += 7) for (let l = 0; l < 20; l++) sizes.push(X[i * 40 + l * 2 + 1]);
sizes.sort((a, b) => a - b); const big = sizes[Math.floor(sizes.length * .97)];
const fit = c => { const r = Math.min(2, devicePixelRatio || 1), W = c.clientWidth, H = c.clientHeight; if (c.width !== Math.round(W * r)) { c.width = Math.round(W * r); c.height = Math.round(H * r); } const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H); return [g, W, H]; };
const font = (g, s, wt = 500) => { g.font = `${wt} ${s}px Archivo, sans-serif`; };
let centre = 0;
function drawBook() {
  const [g, W, H] = fit(book), now = at - 1, small = W < 640;
  const side = small ? 104 : Math.max(210, W * .2), right = W - side, cw = small ? 3 : 4, cols = Math.min(now + 1, Math.ceil(right / cw));
  const strip = small ? 36 : 44, h = H - strip - 6, rows = 30, rh = h / rows;
  centre = centre && Math.abs(centre - mids[now]) < 12 ? centre + (mids[now] - centre) * .06 : mids[now];
  const y = p => h / 2 - (p - centre) * rh;
  g.save(); g.beginPath(); g.rect(0, 0, W, h); g.clip(); g.globalCompositeOperation = "multiply";
  for (let c = 0; c < cols; c++) {
    const i = now - c, x = right - (c + 1) * cw, o = i * 40;
    for (let l = 0; l < 10; l++) for (let s = 0; s < 2; s++) {
      const p = px(X[o + l * 4 + s * 2]), v = Math.min(1, Math.sqrt(X[o + l * 4 + s * 2 + 1] / big));
      g.globalAlpha = .07 + .88 * v; g.fillStyle = s ? BLUE : CORAL;
      g.fillRect(x, y(p) - rh / 2, cw, rh - 1);
    }
  }
  g.globalAlpha = 1; g.globalCompositeOperation = "source-over";
  g.beginPath(); for (let c = 0; c < cols; c++) { const x = right - (c + .5) * cw, v = y(mids[now - c]); c ? g.lineTo(x, v) : g.moveTo(x, v); }
  g.strokeStyle = PAPER; g.lineWidth = 5; g.stroke(); g.strokeStyle = INK; g.lineWidth = 2; g.stroke();
  g.restore();
  // what the model said, and what then happened over the next 100 updates
  const said = H - strip, hh = strip / 2 - 3, shade = [BLUE, RULE, CORAL];
  for (let c = 0; c < cols; c++) {
    const i = now - c, x = right - (c + 1) * cw;
    if (pred[i * 3] >= 0) { const p = pred.subarray(i * 3, i * 3 + 3), k = p[0] > p[1] ? (p[0] > p[2] ? 0 : 2) : (p[1] > p[2] ? 1 : 2); g.fillStyle = shade[k]; g.fillRect(x, said, cw, hh); }
    if (c >= 100) { g.fillStyle = shade[Y[i] - 1]; g.fillRect(x, said + hh + 2, cw, hh); }
  }
  g.fillStyle = INK; g.fillRect(right, 0, 2, H);
  font(g, small ? 11 : 13); g.fillStyle = SOFT; g.textBaseline = "middle"; g.textAlign = "left";
  g.fillText(small ? "Model said" : "What the model said", right + 12, said + hh / 2 + 1); g.fillText(small ? "Happened" : "What happened next", right + 12, said + hh * 1.5 + 3);
  // live prediction
  if (pred[now * 3] >= 0) {
    const names = ["Up", "Flat", "Down"], c3 = [BLUE, SOFT, CORAL], gap = Math.min(96, h / 3.4), bw = side - (small ? 24 : 48);
    for (let k = 0; k < 3; k++) {
      const cy = h / 2 + (k - 1) * gap, v = pred[now * 3 + k];
      g.fillStyle = INK; font(g, small ? 13 : 16, 600); g.fillText(names[k], right + (small ? 12 : 24), cy - 12);
      g.textAlign = "right"; g.fillText(Math.round(v * 100) + "%", right + (small ? 12 : 24) + bw, cy - 12); g.textAlign = "left";
      g.fillStyle = RULE; g.fillRect(right + (small ? 12 : 24), cy + 3, bw, small ? 8 : 12);
      g.fillStyle = c3[k]; g.fillRect(right + (small ? 12 : 24), cy + 3, bw * v, small ? 8 : 12);
    }
  }
}

// ------------------------------------------------------------------ slow motion
const race = $("race"), show = v => v >= 1000 ? (v / 1000).toFixed(1) + " ms" : v >= 100 ? Math.round(v) + " µs" : v.toFixed(v < 10 ? 1 : 0) + " µs";
let clock0 = performance.now();
function drawRace(t) {
  const [g, W, H] = fit(race), T = us("tick"), P = us("prep"), F = us("full");
  if (time.full[1] < 20) return;
  const small = W < 640, x0 = small ? W * .16 : W * .2, span = F * 1.12, sx = (W - x0 - 4) / span, cycle = F + 900;
  let u = still ? F : ((t - clock0) % (cycle + P * 1)) - P;                    // 1 ms on screen is 1 µs of real time
  const lane = [46, 150], bh = 46;
  const px0 = Math.max(0, x0 - P * sx), pw = x0 - px0;
  g.textBaseline = "alphabetic"; g.textAlign = "left";
  // pretick
  g.fillStyle = BLUE; g.globalAlpha = .28; g.fillRect(px0, lane[0], pw, bh); g.globalAlpha = 1;
  g.fillRect(px0, lane[0], pw * Math.min(1, Math.max(0, (u + P) / P)), bh);
  if (u > 0) { g.fillStyle = CORAL; g.fillRect(x0, lane[0], Math.max(3, Math.min(u, T) * sx), bh); }
  // full
  g.fillStyle = CORAL; g.globalAlpha = .14; g.fillRect(x0, lane[1], F * sx, bh); g.globalAlpha = 1;
  if (u > 0) g.fillRect(x0, lane[1], Math.min(u, F) * sx, bh);
  g.fillStyle = INK; g.fillRect(x0 - 1, 22, 2, H - 40);
  font(g, small ? 13 : 15, 650); g.fillText("Tick arrives", x0 + 8, 34);
  g.fillText(u >= T ? `pretick answers after ${show(T)}` : "pretick", x0 + Math.max(3, T * sx) + 12, lane[0] + bh / 2 + 5);
  const lbl = u >= F ? `The usual way answers after ${show(F)}` : "The usual way, re-reading all 100 updates";
  g.fillText(lbl, x0 + 8, lane[1] + bh + 22);
  font(g, 13); g.fillStyle = SOFT; g.fillText(small ? "Gap work" : `Done in the gap: ${show(P)}`, 0, lane[0] + bh + 20);
}
function score() {
  if (time.full[1] < 20) return;
  $("ratio").textContent = Math.round(us("full") / us("tick")) + " times";
  $("checked").textContent = checked.toLocaleString("en-GB"); $("differ").textContent = differ;
}

// ------------------------------------------------------------------ which cells need the new tick
(function cone() {
  const L = 178, CW = 7.6, RH = 17, G = 9, R = L + 100 * CW, S = [["Order book", 100, 1], ["Convolutions, block 1", 94, 1], ["Convolutions, block 2", 88, 1], ["Convolutions, block 3", 82, 1], ["Inception", 82, 3], ["LSTM", 82, 3], ["Answer", 1, 1]];
  let s = `<svg viewBox="0 0 ${R + 92} ${S.length * (RH + G) + 26}" role="img" aria-label="Seven stages of the network. In each, only the newest one to three cells depend on the new tick." font-family="Archivo" font-size="12.5">`;
  S.forEach(([n, c, hot], r) => {
    const y = r * (RH + G);
    s += `<text x="0" y="${y + 13}" fill="${INK}">${n}</text>`;
    if (c > hot) s += `<path d="${Array.from({ length: c - hot }, (_, i) => `M${(R - (i + hot + 1) * CW).toFixed(1)} ${y}h${CW - 1.4}v${RH}h-${CW - 1.4}z`).join("")}" fill="${BLUE}" opacity=".32"/>`;
    s += `<path d="${Array.from({ length: hot }, (_, i) => `M${(R - (i + 1) * CW).toFixed(1)} ${y}h${CW - 1.4}v${RH}h-${CW - 1.4}z`).join("")}" fill="${CORAL}"/>`;
    s += `<text x="${R + 10}" y="${y + 13}" fill="${SOFT}">${hot} of ${c}</text>`;
  });
  const y = S.length * (RH + G) + 12;
  s += `<text x="${L}" y="${y}" fill="${SOFT}">100 updates ago</text><text x="${R}" y="${y}" fill="${SOFT}" text-anchor="end">now</text></svg>`;
  $("cone").innerHTML = s;
})();
if (window.RESULTS) {
  const R = window.RESULTS, base = R.rows[0].p50;
  $("hw").textContent = `${R.cpu}, one core, one tick at a time, same weights. Your browser's own numbers are above.`;
  $("table").tBodies[0].innerHTML = R.rows.map((r, i) => `<tr${i ? "" : ' class="us"'}><td>${r.name}</td><td>${show(r.p50)}</td><td>${show(r.p99)}</td><td>${i ? Math.round(r.p50 / base) : ""}</td></tr>`).join("");
}

// ------------------------------------------------------------------ run
for (let i = 0; i < 420; i++) step(i > 160 && i % 6 === 0);
score();
let paused = still, last = 0, k = 0;
$("pause").textContent = paused ? "Play" : "Pause";
$("pause").onclick = () => { paused = !paused; $("pause").textContent = paused ? "Play" : "Pause"; };
await document.fonts.ready; drawBook(); drawRace(performance.now());
addEventListener("resize", () => { drawBook(); drawRace(performance.now()); });
const visible = c => { const r = c.getBoundingClientRect(); return r.bottom > 0 && r.top < innerHeight; };
requestAnimationFrame(function loop(t) {
  if (!paused && !document.hidden && t - last > 55) { last = t; step(++k % 4 === 0); if (visible(book)) drawBook(); if (k % 8 === 0) score(); }
  if (visible(race) && !still) drawRace(t);
  requestAnimationFrame(loop);
});
window.pretickState = () => ({ tick: us("tick"), prep: us("prep"), full: us("full"), checked, differ });
})();
