{
const D = window.DATA, $ = s => document.querySelector(s), NS = "http://www.w3.org/2000/svg";
const C = {pi0: "#8b929b", noise: "#2e5394", residual: "#d94a86", frs: "#7f93b8"};
const NAME = {pi0: "π0 alone", noise: "Noise", residual: "Action offset"};
const still = matchMedia("(prefers-reduced-motion:reduce)").matches;
const f2 = v => v.toFixed(2);
const h = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) k === "text" ? e.textContent = v : k.startsWith("on") ? e.addEventListener(k.slice(2), v) : v != null && e.setAttribute(k, v);
  e.append(...kids.filter(k => k != null)); return e;
};
const s = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) k === "text" ? e.textContent = v : e.setAttribute(k, v);
  e.append(...kids); return e;
};
const tip = $("#tip");
const hover = (e, text) => {
  const show = ev => { tip.textContent = text; tip.hidden = false; tip.style.left = Math.min(innerWidth - 292, ev.clientX + 14) + "px"; tip.style.top = ev.clientY + 16 + "px"; };
  e.addEventListener("pointermove", show); e.addEventListener("pointerleave", () => tip.hidden = true); return e;
};
const choice = (host, items, pick, start) => {          // one-of-many buttons
  const bs = items.map(([k, label]) => h("button", {type: "button", "data-k": k, "aria-pressed": k === start, text: label, onclick: () => set(k)}));
  const set = k => { bs.forEach(b => b.setAttribute("aria-pressed", b.dataset.k === String(k))); pick(k); };
  host.replaceChildren(...bs); set(start);
};

/* ---------- opening figure ---------- */
{
  const svg = $("#scene"), arms = ["pi0", "residual", "noise"], col = {pi0: "#e9ecef", residual: "#ff5fa0", noise: "#4d8bff"};
  svg.append(s("image", {href: "img/scene_soup.jpg", x: 0, y: 190, width: 896, height: 600}));
  const tag = (x, y, t) => svg.append(s("text", {x, y, text: t, fill: "#fff", "font-size": 21, "font-weight": 600, "text-anchor": "middle", stroke: "#1b1411", "stroke-width": 5, "paint-order": "stroke"}));
  tag(520, 672, "alphabet soup"); tag(716, 706, "tomato sauce"); tag(108, 632, "basket");
  const G = {};
  for (const a of arms) {
    const r = D.hero[a];
    G[a] = {back: s("polyline", {fill: "none", stroke: "#1b1411", "stroke-width": 11, "stroke-linejoin": "round", "stroke-linecap": "round", opacity: .75}),
      line: s("polyline", {fill: "none", stroke: col[a], "stroke-width": 6, "stroke-linejoin": "round", "stroke-linecap": "round"}),
      dot: s("circle", {r: 11, fill: col[a], stroke: "#1b1411", "stroke-width": 3}), len: r.t.at(-1)};
    svg.append(G[a].back, G[a].line);
  }
  for (const a of arms) svg.append(G[a].dot);
  const li = {};
  $("#runs").append(...["noise", "residual", "pi0"].map(a => {
    const r = D.hero[a], code = h("code");
    li[a] = {code, out: h("span", {class: "out"})};
    return h("li", {}, h("i", {style: `background:${{pi0: C.pi0, noise: C.noise, residual: C.residual}[a]}`}),
      h("b", {text: {noise: "Astra, through the noise", residual: "Astra, onto the action", pi0: "π0 alone"}[a]}), li[a].out, a === "pi0" ? null : code);
  }));
  const at = (r, t) => {                                 // path up to step t, linear between re-plans
    const p = []; let i = 0;
    while (i < r.t.length && r.t[i] <= t) p.push(r.pts[i++]);
    if (i < r.t.length && i) { const u = (t - r.t[i - 1]) / (r.t[i] - r.t[i - 1]), [a, b] = [r.pts[i - 1], r.pts[i]]; p.push([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]); }
    return p;
  };
  const draw = t => {
    for (const a of arms) {
      const r = D.hero[a], p = at(r, t), pts = p.map(q => q.join()).join(" "), e = p.at(-1);
      G[a].back.setAttribute("points", pts); G[a].line.setAttribute("points", pts);
      G[a].dot.setAttribute("cx", e[0]); G[a].dot.setAttribute("cy", e[1]);
      const end = t >= r.steps;
      li[a].out.textContent = end ? (r.success ? `done in ${r.steps} steps` : `fails after ${r.steps} steps`) : `step ${Math.round(t)}`;
      if (a !== "pi0") { const c = r.cmds.filter(c => c.t <= t).at(-1); li[a].code.textContent = end ? `${r.cmds.length} commands in total` : c.c; li[a].code.title = c.why; }
    }
    $("#time").value = t; $("#step").textContent = `step ${Math.round(t)}`;
  };
  let on = false, t = 400, last = 0;
  const tick = now => {
    if (!on) return;
    const dt = Math.max(0, Math.min(.1, (now - last) / 1000)); last = now;
    t += dt * (t < 104 ? 16 : 80);                       // slow while the steered runs move, then fast
    if (t >= 400) { t = 400; stop(); }
    draw(t); if (on) requestAnimationFrame(tick);
  };
  const btn = $("#play"), stop = () => { on = false; btn.classList.remove("on"); btn.setAttribute("aria-label", "Play the three runs"); };
  btn.onclick = () => { if (on) return stop(); if (t >= 400) t = 0; on = true; last = performance.now(); btn.classList.add("on"); btn.setAttribute("aria-label", "Pause"); requestAnimationFrame(tick); };
  $("#time").oninput = e => { stop(); draw(t = +e.target.value); };
  draw(400);
  if (!still) setTimeout(() => { if (!on && t === 400) btn.click(); }, 900);
}

/* ---------- videos that start together, hold their last frame and restart together ---------- */
const groups = new Set();
const seen = new IntersectionObserver(es => es.forEach(e => { const g = e.target._g; if (!g) return; g.vis = e.isIntersecting; g.vis ? g.play() : g.pause(); }), {threshold: .2});
const group = (host, rate, frame) => {
  const g = {vis: false, vs: [], timer: 0,
    set(vs) { clearTimeout(g.timer); g.vs = vs; g.done = 0; vs.forEach(v => { v.playbackRate = v.defaultPlaybackRate = rate; v.addEventListener("ended", g.end); }); if (g.vis) g.play(); },
    end() { if (g.vs.every(v => v.ended)) g.timer = setTimeout(() => { g.vs.forEach(v => v.currentTime = 0); if (g.vis) g.play(); }, 1400); },
    play() { if (!still) g.vs.forEach(v => { if (!v.ended) v.play().catch(() => {}); }); }, pause() { g.vs.forEach(v => v.pause()); },
    toggle() { const p = g.vs.some(v => !v.paused); if (p) return g.pause(); if (g.vs.every(v => v.ended)) g.vs.forEach(v => v.currentTime = 0); g.vs.forEach(v => { if (!v.ended) v.play(); }); }};
  host._g = g; seen.observe(host);
  if (frame) setInterval(() => g.vis && g.vs.forEach(frame), 120);
  return g;
};
const clip = (g, {src, poster, color, name, out, cmd}) => {
  const v = h("video", {src: `media/${src}.mp4`, poster: `media/${poster}.jpg`, playsinline: "", preload: "auto", "aria-label": `${name}: ${out}`, onclick: () => g.toggle()});
  v.muted = true;
  const box = h("div", {class: "vid"}, h("p", {class: "cap"}, h("b", {style: `--c:${color}`, text: name}), h("span", {text: out})), v);
  if (cmd) { v._cmd = h("p", {class: "cmd"}); v._why = h("p", {class: "why"}); v._caps = cmd; box.append(v._cmd, v._why); }
  return [box, v];
};

/* ---------- noise pad ---------- */
{
  const v = $("#padv"); v.muted = true;
  const g = group(v.parentElement, 1), items = [[null], ["xm", "↑", "away"], ["zp", "Lift", "up"], ["yp", "←", "left"], ["none", "0", "no push"], ["ym", "→", "right"], [null], ["xp", "↓", "closer"], [null]];
  const place = {xm: "1/2", yp: "2/1", none: "2/2", ym: "2/3", xp: "3/2", zp: "1/4"}, words = {xm: "away from the camera", xp: "towards the camera", yp: "to the left", ym: "to the right", zp: "up"};
  const bs = items.filter(i => i[0]).map(([k, big, small]) => h("button", {type: "button", "data-k": k, onclick: () => set(k)}, big, h("small", {text: small})));
  bs.forEach(b => { const [r, c] = place[b.dataset.k].split("/"); b.style.gridArea = `${r}/${c}`; });
  const set = k => {
    bs.forEach(b => b.setAttribute("aria-pressed", b.dataset.k === k));
    v.src = `media/pad_${k}.mp4`; v.load(); g.set([v]);
    const m = D.pad[k], i = {x: 0, y: 1, z: 2}[m.arm[1]], r = $("#padread");
    if (k === "none") r.textContent = "π0’s own motion, with ordinary noise.";
    else r.replaceChildren("The hand ends ", h("b", {text: `${Math.abs(m.delta[i]).toFixed(0)} cm further ${words[k]}`}), " than without the push, after 40 steps.");
  };
  $("#dpad").append(...bs); set("yp");
}

/* ---------- noise -> action matrix: row = action dimension, column = noise dimension, rows sum to 1 ---------- */
{
  const L = ["x", "y", "z", "rx", "ry", "rz", "grip"], long = ["forward (x)", "sideways (y)", "up (z)", "roll (rx)", "pitch (ry)", "yaw (rz)", "gripper"], host = $("#matrix");
  let model = "pi0", row = 0;
  const draw = () => {
    const M = D.matrix[model];
    host.replaceChildren(h("span", {class: "h", text: "action"}), ...L.map(l => h("span", {class: "h", text: l})),
      ...M.flatMap((r, i) => [h("button", {type: "button", class: i === row ? "sel" : "", text: L[i], "aria-label": `Action dimension ${long[i]}`, onclick: () => { row = i; draw(); }}),
        ...r.map((v, j) => { const c = h("span", {class: "c" + (i === row ? " on" : ""), text: v >= .05 || i === row ? Math.round(v * 100) + (i === j ? "%" : "") : "", style: `background:color-mix(in oklab,#2e5394 ${Math.round(Math.pow(v, .7) * 100)}%,#eef2f8);color:${v > .4 ? "#fff" : "#17202b"}`});
          c.onclick = () => { row = i; draw(); }; return hover(c, `${(v * 100).toFixed(1)}% of the change in action ${L[i]} comes from noise ${L[j]}`); })]),
      h("span", {class: "ax", text: "noise dimension it comes from"}));
    const r = M[row], o = r.map((v, j) => [v, j]).filter(q => q[1] !== row).sort((a, b) => b[0] - a[0])[0];
    $("#mread").replaceChildren("Of the change in the ", h("b", {text: long[row]}), " action, ", h("b", {text: Math.round(r[row] * 100) + "%"}), ` comes from the noise on the same dimension. The next largest source, ${long[o[1]]} noise, gives ${Math.round(o[0] * 100)}%.`);
  };
  choice($("#mtoggle"), [["pi0", "π0-LIBERO"], ["pi05", "π0.5-LIBERO"]], k => { model = k; draw(); }, "pi0");
}

/* ---------- bar helpers ---------- */
const bar = ({label, sub, v, max = 1, color, ci, text, title}) => {
  const t = h("div", {class: "t"}, h("div", {class: "f", style: `width:${v / max * 100}%;background:${color}`}), ci ? h("div", {class: "w", style: `left:${ci[0] / max * 100}%;width:${(ci[1] - ci[0]) / max * 100}%`}) : null);
  return hover(h("div", {class: "bar"}, h("div", {}, label, sub ? h("small", {text: sub}) : null), t, h("div", {class: "v", text: text ?? f2(v)})), title ?? `${label}: ${text ?? f2(v)}`);
};
const key = items => h("p", {class: "key"}, ...items.map(([c, t]) => h("span", {style: `--c:${c}`, text: t})));

$("#compose").append(key([[C.noise, "its own two pushes"], ["#a9b1bb", "one push swapped"]]), ...D.compose.map(r => hover(h("div", {class: "bar"}, h("div", {text: r.name.replace(/-/g, "−")}),
  h("div", {class: "t pair"}, h("div", {class: "ln", style: `left:${r.swap * 100}%;width:${(r.own - r.swap) * 100}%`}), h("div", {class: "d", style: `left:${r.swap * 100}%;background:#a9b1bb`}), h("div", {class: "d", style: `left:${r.own * 100}%;background:${C.noise}`})),
  h("div", {class: "v", text: f2(r.own)})), `${r.name}: ${f2(r.own)} with its own two pushes, ${f2(r.swap)} with one swapped`)));
$("#spread").append(...D.spread.map(([n, v, sub], i) => bar({label: n, sub, v, max: 3, color: i ? C.frs : C.noise, text: v.toFixed(2)})));

/* ---------- mapper vs FRS ---------- */
{
  const R = D.frs.rate;
  $("#frsbars").append(...[["base", "π0.5 alone", "", C.pi0], ["direct", "Action offset", "full strength", C.residual], ["blend", "Action offset", "scaled to FRS strength", C.residual],
    ["frs_paper", "FRS", "recipe of the paper", C.frs], ["frs", "FRS", "keeps π0.5’s rotation, gripper", C.frs], ["map", "Mapper", "full strength", C.noise], ["map_lam", "Mapper", "scaled to FRS strength", C.noise]]
    .map(([k, label, sub, color]) => bar({label, sub, color, v: R[k].p, max: .6, ci: R[k].ci, title: `${label}${sub ? ", " + sub : ""}: ${R[k].k} of ${R[k].n}, 95% interval ${f2(R[k].ci[0])}–${f2(R[k].ci[1])}`})));
  const g = group($("#vids22"), 2), sel = $("#task22"), cap = t => t[0].toUpperCase() + t.slice(1);
  sel.append(...D.frs.tasks.map(t => h("option", {value: t.id, text: cap(t.lang) + (t.main ? "" : "  (π0.5 often solves it)")})));
  sel.onchange = () => {
    const t = D.frs.tasks.find(t => t.id === +sel.value);
    const cs = [["base", "π0.5 alone", C.pi0], ["blend", "Action offset", C.residual], ["frs_paper", "FRS", C.frs], ["map_lam", "Mapper", C.noise]]
      .map(([k, name, color]) => clip(g, {src: t.arms[k].src, poster: t.arms.base.src, color, name, out: `${t.arms[k].ok ? "success here" : "fails here"}, ${Math.round(t.arms[k].p * 10)}/10 overall`}));
    $("#vids22").replaceChildren(...cs.map(c => c[0])); g.set(cs.map(c => c[1]));
  };
  sel.value = 59; sel.onchange();
}

/* ---------- RL curves ---------- */
{
  const host = $("#rl"), R = D.rl, lines = [["pmap_dsrl", "Mapper + DSRL", C.noise], ["pfrs_dsrl", "FRS + DSRL", C.frs], ["pplain_dsrl", "Plain DSRL", "#55606e"]];
  const draw = () => {
    const W = Math.max(300, host.clientWidth), H = 330, l = 40, r = W < 460 ? 12 : 186, t = 14, b = 44, x = e => l + e / 800 * (W - l - r), y = v => t + (1 - v) * (H - t - b);
    const svg = s("svg", {viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": "Success over training episodes"});
    const T = (X, Y, text, o = {}) => s("text", {x: X, y: Y, text, "font-size": 14, fill: "#55606e", ...o});
    for (const v of [0, .5, 1]) svg.append(s("line", {x1: l, x2: W - r, y1: y(v), y2: y(v), stroke: "#e3e7ec"}), T(l - 8, y(v) + 5, v.toFixed(1), {"text-anchor": "end"}));
    for (const e of R.ep) svg.append(T(x(e), H - b + 22, e, {"text-anchor": "middle"}));
    svg.append(T((l + W - r) / 2, H - 4, "training episodes", {"text-anchor": "middle"}));
    const dash = (v, color) => svg.append(s("line", {x1: l, x2: W - r, y1: y(v), y2: y(v), stroke: color, "stroke-width": 2.2, "stroke-dasharray": "7 6"}));
    dash(R.final.residual.p, C.residual); dash(R.final.pfrs_center.p, C.frs); dash(R.final.pmap_center.p, C.noise);
    for (const [k, name, color] of lines) {
      const c = R.curves[k];
      svg.append(s("polyline", {points: c.map((v, i) => `${x(R.ep[i])},${y(v)}`).join(" "), fill: "none", stroke: color, "stroke-width": 2.6, "stroke-linejoin": "round"}));
      c.forEach((v, i) => svg.append(hover(s("circle", {cx: x(R.ep[i]), cy: y(v), r: 5.5, fill: color, stroke: "#fff", "stroke-width": 2}), `${name}, episode ${R.ep[i]}: ${f2(v)}`)));
    }
    if (r > 100) {                                       // end labels, spread so they never touch
      const labs = [[R.final.pmap_center.p, "Mapper, no RL", C.noise], [R.final.pfrs_center.p, "FRS, no RL", C.frs], ...lines.map(([k, n, c]) => [R.curves[k].at(-1), n, c]), [R.final.residual.p, "Action offset, no RL", C.residual]].map(q => [y(q[0]), ...q]).sort((a, b) => a[0] - b[0]);
      let p = -99; for (const q of labs) { q[0] = p = Math.max(q[0], p + 18); }
      for (const [Y, , n, c] of labs) svg.append(n.endsWith("no RL") ? s("line", {x1: W - r + 6, x2: W - r + 20, y1: Y, y2: Y, stroke: c, "stroke-width": 2.4, "stroke-dasharray": "5 4"}) : s("circle", {cx: W - r + 13, cy: Y, r: 4.5, fill: c}), T(W - r + 23, Y + 5, n, {fill: "#17202b", "font-size": 13}));
      host.replaceChildren(svg);
    } else host.replaceChildren(key([...lines.map(q => [q[2], q[1]]), [C.residual, "Action offset (all dashed lines: no RL)"]]), svg);
  };
  const ro = new ResizeObserver(draw); ro.observe(host);
}

/* ---------- live VLM viewer ---------- */
{
  const frame = v => { if (!v._caps?.length) return; const f = v.currentTime * 10, c = v._caps.filter(c => c.f <= f).at(-1) ?? v._caps[0]; if (v._now !== c) { v._now = c; v._cmd.textContent = c.c; v._why.textContent = c.why; } };
  const g = group($("#vidsLive"), 1.5, frame);
  const notes = {soup: "π0 was never trained on this task. Alone it keeps reaching for the tomato sauce.", ketchup: "π0 alone fails all 50 starts. With commands both knobs solve 45 of 50.", drawer: "An early run with three starts: both knobs 3 of 3, π0 alone 0 of 3.",
    bowl: "A task π0 was trained on and already solves. Here the commands get in the way: the bowl is wider than the gripper, and both knobs make it worse."};
  choice($("#vtabs"), D.view.map(t => [t.key, t.title]), k => {
    const t = D.view.find(t => t.key === k);
    const cs = ["pi0", "noise", "residual"].map(a => { const r = t.arms[a]; return clip(g, {src: r.src, poster: t.arms.pi0.src, color: {pi0: "#aab2bd", noise: "#5f93f5", residual: "#f0659d"}[a], name: NAME[a], out: r.ok ? `success, ${r.steps} steps` : `fails, ${r.steps} steps`, cmd: a === "pi0" ? null : r.caps}); });
    $("#vidsLive").replaceChildren(...cs.map(c => c[0])); g.set(cs.map(c => c[1])); cs.forEach(c => frame(c[1]));
    $("#vnote").textContent = notes[k];
  }, "soup");
  $("#livekey").append(h("h3", {text: "Success over all start states"}), key([["#aab2bd", NAME.pi0], ["#5f93f5", NAME.noise], ["#f0659d", NAME.residual]]));
  $("#live").append(...D.live.map(t => h("div", {}, h("h3", {text: t.name}), h("small", {text: `${t.seen ? "seen in training" : "unseen"}, n = ${t.noise.n} starts`}),
    ...["pi0", "noise", "residual"].map(a => hover(h("div", {class: "row"}, h("div", {class: "t"}, h("div", {class: "f", style: `width:${t[a].p * 100}%;background:${{pi0: "#aab2bd", noise: "#5f93f5", residual: "#f0659d"}[a]}`})), h("span", {text: f2(t[a].p)})), `${NAME[a]}: ${t[a].k} of ${t[a].n}`)))));
}

/* ---------- scoreboard ---------- */
{
  const host = $("#forest"), pos = v => 50 + v / .7 * 50;
  host.append(h("div", {class: "fr head"}, h("div", {class: "c0", text: "Command"}), h("div", {class: "t"}, h("span", {text: "← action offset better"}), h("span", {text: "noise better →"})), h("div", {class: "num", text: "Policy alone"}), h("div", {class: "num", text: "Noise"}), h("div", {class: "num", text: "Offset"})));
  let g = "";
  for (const r of D.forest) {
    if (r.group !== g) host.append(h("div", {class: "g", text: g = r.group}));
    const sure = r.ci[0] > 0 ? "noise" : r.ci[1] < 0 ? "residual" : "", c = sure ? C[sure] : C.pi0;
    host.append(hover(h("div", {class: "fr"}, h("div", {}, r.label, r.vlm ? h("em", {text: "VLM"}) : null),
      h("div", {class: "t"}, h("div", {class: "z"}), h("div", {class: "w", style: `left:${pos(r.ci[0])}%;width:${pos(r.ci[1]) - pos(r.ci[0])}%;background:${c}`}), h("div", {class: "d", style: `left:${pos(r.d)}%;background:${c}`})),
      h("div", {class: "num", text: f2(r.policy)}), h("div", {class: "num" + (sure === "noise" ? " b" : ""), text: f2(r.noise)}), h("div", {class: "num" + (sure === "residual" ? " b" : ""), text: f2(r.residual)})),
      `${r.exp ?? "Exp 10"}, n = ${r.n}. Noise − offset: ${(r.d * 100).toFixed(0)} points (${(r.ci[0] * 100).toFixed(0)} to ${(r.ci[1] * 100).toFixed(0)})`));
  }
}

/* ---------- close too early ---------- */
{
  const g = group($("#vidsGrip"), .8); let H = "10";
  const nm = {pi0: "No command", noise: "Noise", residual: "Action offset"};
  const draw = () => {
    const q = D.grip.soup[H];
    $("#gripbars").replaceChildren(...["pi0", "noise", "residual"].map(a => bar({label: nm[a], v: q[a].p, ci: q[a].ci, color: C[a], title: `${nm[a]}: ${q[a].k} of ${q[a].n} grasps`})));
    const d = q.noise.k - q.residual.k;
    $("#gripread").textContent = `Soup can, “close” from ${H} cm: ` + (d > 3 ? "the offset closes in the air, the noise lets π0 go down first." : "no real difference.");
    const cs = ["pi0", "noise", "residual"].map(a => clip(g, {src: q[a].src, poster: q.pi0.src, color: C[a], name: nm[a], out: q[a].ok ? "lifts it" : "misses"}));
    $("#vidsGrip").replaceChildren(...cs.map(c => c[0])); g.set(cs.map(c => c[1]));
  };
  choice($("#gheight"), [["2", "2 cm"], ["5", "5 cm"], ["10", "10 cm"]], k => { H = k; draw(); }, "10");
}
}
