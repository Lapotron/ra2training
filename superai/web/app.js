"use strict";
const $ = (id) => document.getElementById(id);
function timeoutSignal(ms) {
  if (typeof AbortSignal !== "undefined" && AbortSignal.timeout) return AbortSignal.timeout(ms);
  if (typeof AbortController === "undefined") return undefined;
  const controller = new AbortController();
  setTimeout(() => controller.abort(), ms);
  return controller.signal;
}
const esc = (x) =>
  String(x).replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const fmt = (x) => (x == null ? "—" : Math.round(x).toLocaleString("en-US"));
const pct = (x) => (x == null ? "—" : (100 * x).toFixed(1) + "%");
const sec = (x) => !Number.isFinite(x) ? "—" : x < 60 ? x.toFixed(2) + " s" : x < 3600 ?
  Math.floor(x / 60) + "m " + Math.floor(x % 60) + "s" : Math.floor(x / 3600) + "h " + Math.floor(x % 3600 / 60) + "m";
const stamp = t => t > 0 ? new Date(t * 1000).toLocaleTimeString([], {hourCycle:"h23"}) : "—";
const {help} = Manual;
const version = (n) => "v" + String(n).padStart(4, "0");
const mapNames = { dune: "Dune", ice: "Ice", "hail-mary": "Hail Mary" };
const opponents = {
  "brutal-america": "Brutal America",
  "brutal-iraq": "Brutal Iraq",
  "brutal-yuri": "Brutal Yuri",
  baseline: "Scripted Iraq",
};
const colors = { green: "#9cde7a", accent: "#f4c54a", blue: "#80c9e5", gold: "#ff9559", red: "#f46552" };
const headings = {
  training: "Training overview",
  evaluation: "Qualification results",
  replays: "Verified replays",
};
const rooms = {
  ...mapNames,
  egypt: "Tour of Egypt",
  patrol: "Dune Patrol",
  urban: "Urban Rush",
  "ice-cross": "Ice · alternate",
  "ice-diagonal": "Ice · diagonal",
  "ice-north": "Ice · north",
  "blood-feud": "Blood Feud",
  alamo: "The Alamo",
  ridge: "Deadman's Ridge",
};
const rivals = {
  ...opponents, "brutal-france": "Brutal France", "brutal-libya": "Brutal Libya",
  "brutal-korea": "Brutal Korea", "brutal-britain": "Brutal Britain", "brutal-germany": "Brutal Germany",
  "native-brutal": "Native Brutal", "native-medium": "Native Medium",
  "brutal-team": "Brutal team · 1v7",
  "brutal-cuba": "Brutal Cuba", "brutal-russia": "Brutal Russia",
};
const measures = { ice_rate: "Ice win rate", train_score: "Training score", value_loss: "Value loss", entropy: "Policy entropy", fps: "Verified simulation speed" };
const icons = {
  games: "M4 5h16v12H4zM8 21h8M12 17v4M8 9l3 2-3 2M14 13h2",
  steps: "M3 12h5l3-9 3 18 3-9h4",
  speed: "M3 18a10 10 0 1 1 18 0M12 14l5-6M11 14a1 1 0 1 0 2 0 1 1 0 0 0-2 0",
  gpu: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3",
};
const sum = (rows, key) => rows.reduce((v, r) => v + r[key], 0);
const pill = (label, c = "green") => `<span class="pill ${c}"><i></i>${esc(label)}</span>`;
const outcome = (r) =>
  r.score == null
    ? '<span class="muted">In play</span>'
    : r.score === 1
      ? '<span class="green">Win</span>'
      : r.score === 0
        ? '<span class="red">Loss</span>'
        : r.frame_limit && r.frames_played === r.frame_limit
          ? `<span class="gold">Draw · ${fmt(r.frame_limit)} cap</span>`
          : '<span class="gold">Draw</span>';
const table = (headers, rows) =>
  `<div class="scroll table-responsive"><table class="table table-hover align-middle mb-0"><thead><tr>${headers.map((h) => `<th scope="col">${Manual.heading(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((x) => `<td>${x}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
let data,
  active,
  metric = "train_score",
  chart,
  usage,
  loading = false,
  watchKey = "",
  userRun = false;
const hasWideRun = () => data.runs.some(r => r.wide);
const trainingLabels = {"training":"Legacy campaign","training-8m":"Ice 8M","training-local":"Ice vs Brutal 8M",
  "training-battle":"Ice Battle 8M","training-rapid":"Ice Rapid 8M","training-selfplay":"Ice Self-play 8M",
  "training-pairs":"Ice Paired Self-play 8M","training-map":"Ice Map Memory 8M","training-remote":"Ice Remote Self-play 8M (v0030)","training-remote36":"Ice Remote Self-play 8M (v0036)",
  "training-remote46":"Ice Remote Self-play 8M (v0046)","training-remote47":"Ice Remote Self-play 8M (v0047)",
  "training-tactics":"Ice Tactical Self-play 8M"};
const trainingSources = {"ice-8m":"training-8m","local-ice":"training-local","ice-battle":"training-battle","ice-rapid":"training-rapid",
  "ice-selfplay":"training-selfplay","ice-pairs":"training-pairs","ice-map":"training-map","ice-remote":"training-remote","ice-remote-v0036":"training-remote36",
  "ice-remote-v0046":"training-remote46","ice-remote-v0047":"training-remote47",
  "ice-remote-tactics":"training-tactics"};
const isSelfplay = source => ["training-selfplay","training-pairs","training-map","training-remote","training-remote36","training-remote46","training-remote47","training-tactics"].includes(source);
const wideName = run => trainingLabels[trainingSources[run.name]] || "Ice 8M";
Chart.defaults.color = "#b7bbae";
Chart.defaults.font.family = '"Segoe UI", system-ui, sans-serif';
Chart.defaults.animation = false;
function spark(values, c) {
  if (values.length < 2) return "";
  const low = Math.min(...values),
    span = Math.max(0.001, Math.max(...values) - low);
  const points = values
    .map((y, i) => `${(i * 100) / (values.length - 1)},${30 - (26 * (y - low)) / span}`)
    .join(" ");
  return `<svg aria-hidden="true" class="spark" viewBox="0 0 100 35" preserveAspectRatio="none"><polygon points="0,35 ${points} 100,35" fill="${colors[c]}" fill-opacity=".085"/><polyline points="${points}" stroke="${colors[c]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>`;
}
function card(icon, title, color, value, unit, sub, points) {
  const topic = title === "Self-play wins" ? "selfplay" : title === "Ice wins" ? "ice_rate" : title === "Combined collection" ? "combined" :
    icon === "steps" ? "decisions" : icon;
  return `<div class="col"><article class="card metric h-100"><div class="label"><svg class="glyph ${color}" viewBox="0 0 24 24"><path d="${icons[icon]}"/></svg>${title}${help(topic)}</div><div class="flex"><div class="value">${value}<span class="unit">${unit}</span></div>${spark(points, color)}</div><small>${sub}</small></article></div>`;
}
function bar(x, c) {
  return `<div class="progress meter" aria-label="Utilization" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(x || 0)}"><div class="progress-bar" style="width:${Math.max(0, Math.min(100, x || 0))}%;background:${colors[c]}"></div></div>`;
}
function plot(rows) {
  const v2 = active.name === "ice-v2";
  const selfplay = isSelfplay(trainingSources[active.name]);
  const iceOnly = active.name === "campaign" && (active.ice_only || data.campaign?.ice_only);
  if (v2) rows = rows.filter(x => x.stage === "ppo");
  const omitted = rows.filter(x => x.speed_exclusion || x.resumed || x.mixed).length;
  if (metric === "ice_rate") rows = rows.filter(x => x.ice_games).map(x => ({...x, ice_rate:x.ice_wins / x.ice_games, episodes:x.ice_games}));
  rows = rows.filter(x => Number.isFinite(x[metric]));
  const label = metric === "fps" && !v2 ? "Match collection speed" :
    selfplay && metric === "ice_rate" ? "Self-play win rate" : selfplay && metric === "train_score" ? "Self-play score" :
    v2 && metric === "train_score" ? "Win rate" : v2 && metric === "value_loss" ? "Loss" : measures[metric],
    isScore = metric === "train_score" || metric === "ice_rate";
  const old = $("plot").querySelector(".empty");
  if (old) old.remove();
  $("policy").hidden = !rows.length;
  if (!rows.length) {
    $("plot").insertAdjacentHTML(
      "beforeend",
      '<div class="empty muted">No saved rounds for this metric yet.</div>',
    );
    $("caption").textContent = "Game workers are listed below.";
    return;
  }
  const key = [active.name, metric, rows.length, rows.slice(-1)[0].version, rows.slice(-1)[0][metric], omitted, iceOnly?.version].join(":");
  if (chart?.key === key) return;
  chart?.destroy();
  const color = colors[{ ice_rate: "blue", train_score: "accent", value_loss: "blue", entropy: "green", fps: "gold" }[metric]];
  const unit = metric === "entropy" ? "nats" : metric === "fps" ? "frames/s" : isScore ? "%" : v2 ? "objective" : "squared error";
  const display = (x) => (isScore ? pct(x) : metric === "fps" ? fmt(x) + " fps" : x.toFixed(3) + " " + unit);
  chart = new Chart($("policy"), {
    type: "line",
    data: {
      labels: rows.map((r) => version(r.version)),
      datasets: [
        {
          label,
          data: rows.map((r) => r[metric]),
          borderColor: color,
          pointBackgroundColor: color,
          pointBorderColor: "#0c1317",
          borderWidth: 2.5,
          pointBorderWidth: 2,
          pointRadius: rows.length > 50 ? 1 : 4.8,
          pointHoverRadius: 6,
          tension: 0.22,
          cubicInterpolationMode: "monotone",
          fill: true,
          backgroundColor: ({ chart }) => {
            const g = chart.ctx.createLinearGradient(0, 0, 0, chart.height);
            g.addColorStop(0, color + "55");
            g.addColorStop(1, color + "02");
            return g;
          },
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      layout: { padding: { top: 12, right: 8 } },
      plugins: {
        legend: { display: false },
        tooltip: {
          padding: 12,
          displayColors: false,
          callbacks: {
            label: (ctx) => label + "  " + display(ctx.raw),
            afterLabel: (ctx) =>
              rows[ctx.dataIndex].episodes + " games  ·  " + rows[ctx.dataIndex].stage.toUpperCase() +
              (rows[ctx.dataIndex].ice_only_sha256 ? "  ·  Standard Ice only" : ""),
          },
        },
      },
      scales: {
        x: {
          grid: { display: false },
          border: { display: false },
          ticks: { maxTicksLimit: 8, maxRotation: 0, padding: 6 },
        },
        y: {
          title: {display:true, text:unit, color:"#b7bbae", font:{size:11}},
          min: v2 && metric === "value_loss" ? undefined : 0,
          max: isScore ? 1 : undefined,
          border: { display: false, dash: [4, 4] },
          grid: { color: "#263739" },
          ticks: {
            maxTicksLimit: 6,
            padding: 8,
            callback: (x) => (isScore ? Math.round(x * 100) + "%" : Number(x.toFixed(4))),
          },
        },
      },
    },
  });
  chart.key = key;
  $("policy").setAttribute("aria-label", label + " by checkpoint. Latest " + display(rows.slice(-1)[0][metric]));
  const explanation = selfplay && isScore ? "selfplay" : metric === "value_loss" && v2 ? "loss" : metric === "train_score" && v2 ? "win" : metric;
  $("caption").innerHTML = help(explanation, label) + " · ";
  if (selfplay && isScore) {
    $("caption").append((metric === "ice_rate" ? "Learner wins divided by games." : "A win earns one point and a draw earns half.") +
      " Opposing checkpoints vary. Self-play is scored separately from Brutal.");
    return;
  }
  if (metric === "fps") {
    $("caption").append("Frames per second across all workers for each completed batch, including any replay checks and waiting for the last game." +
      (omitted ? ` Excluded ${omitted} resumed or mixed round${omitted === 1 ? "" : "s"}.` : ""));
    return;
  }
  $("caption").append(metric === "ice_rate" ? (v2 || active.wide ? "Standard Ice training wins per round." : iceOnly ?
    `Standard Ice only from ${version(iceOnly.version)}. Earlier rounds also include Ice north when scheduled.` :
    "Wins per training round on standard Ice and Ice north. Evaluation checks standard Ice separately.") :
    metric === "entropy" ? "Higher entropy means less predictable choices. Compare win rates on the same opponents to judge strength." :
    isScore ? (v2 ? "Wins divided by games in each PPO round. Demonstrations are excluded." :
    "Wins count as one point and draws as half. Opponents vary by round. Evaluation compares fixed matchups.") :
    v2 ? "Combined training objective. Compare the same training stage and check wins separately." :
    "Lower values mean smaller reward prediction errors on comparable games. A loss can also be predicted accurately.");
}
function hardware(hw) {
  const a = hw.slice(-1)[0] || {};
  const samples = hw.filter((s) => a.time - s.time <= 240);
  const historyData = {
    labels: samples.map((s) => new Date(s.time * 1000).toLocaleTimeString([], { hour12: false })),
    datasets: ["cpu", "gpu"].map((key, i) => ({
      label: key.toUpperCase(),
      data: samples.map((s) => s[key] ?? null),
      borderColor: i ? colors.green : colors.blue,
      backgroundColor: i ? colors.green : colors.blue,
      pointRadius: samples.length > 1 ? 0 : 3,
      pointHoverRadius: 4,
      borderWidth: 2,
    })),
  };
  if (!usage)
    usage = new Chart($("usage"), {
      type: "line",
      data: historyData,
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            position: "top",
            align: "end",
            labels: { usePointStyle: true, pointStyle: "circle", boxHeight: 6 },
          },
          tooltip: { callbacks: { label: (c) => c.dataset.label + "  " + c.raw + "%" } },
        },
        scales: {
          x: { ticks: { maxTicksLimit: 6, maxRotation: 0 }, grid: { display: false } },
          y: {
            min: 0,
            max: 100,
            grid: { color: "#263739" },
            ticks: { maxTicksLimit: 5, callback: (y) => y + "%" },
          },
        },
      },
    });
  else {
    usage.data.labels = historyData.labels;
    usage.data.datasets.forEach((d, i) => {
      d.data = historyData.datasets[i].data;
      d.pointRadius = historyData.datasets[i].pointRadius;
    });
    usage.update("none");
  }
  const row = (name, value, ratio, c) =>
    `<div class="device"><div class="flex"><span class="muted">${help(({"GPU load":"gpu","GPU memory":"vram","CPU load":"cpu","System RAM":"ram"})[name],name)}</span><b>${value}</b></div>${bar(ratio, c)}</div>`;
  $("devices").innerHTML =
    `<div class="section"><h2>Hardware</h2><small>System-wide</small></div>
 <p>${esc(a.name || "Reading hardware")}</p>` +
    row("GPU load", a.gpu == null ? "—" : fmt(a.gpu) + "%", a.gpu, "green") +
    row(
      "GPU memory",
      a.total && Number.isFinite(a.used) ? `${(a.used / 1024).toFixed(1)} / ${(a.total / 1024).toFixed(1)} GiB` : "—",
      (100 * a.used) / a.total,
      "accent",
    ) +
    row("CPU load", a.cpu == null ? "—" : fmt(a.cpu) + "%", a.cpu, "blue") +
    row(
      "System RAM",
      a.ram_gib ? `${((a.ram * a.ram_gib) / 100).toFixed(1)} / ${a.ram_gib.toFixed(1)} GiB` : "—",
      a.ram,
      "gold",
    ) +
    `<div class="timer sensors"><span>${help("temp","GPU temp")}<b>${fmt(a.temp)} °C</b></span><span>${help("power","GPU power")}<b>${fmt(a.power)} W</b></span><span>${help("disk","Free disk")}<b>${fmt(a.free_gib)} GiB</b></span></div>`;
}
const campaignLabels = {
  setup: "Preparing workers", demonstrations: "Collecting demonstrations", imitation: "Imitation learning",
  comparing: "Comparing players", retained: "Incumbent retained", complete: "Complete",
  testing: "Testing checkpoint", qualifying: "Full test", paused: "Paused", pausing: "Pausing",
  ready: "Resuming", training: "Training", passed: "Target met", failed: "Failed",
  low_disk: "Low disk space", interrupted: "Interrupted",
};
function iceRun(v) {
  const history = (v.history || []).map(r => ({
    ...r,
    stage: r.round > 0 ? "ppo" : "demo",
    fps: r.collect_s > 0 && !r.speed_exclusion && !r.resumed && !r.mixed ? r.frames / r.collect_s : null,
    episodes: r.games || 0,
    version: r.round,
    steps: r.metrics?.steps ?? r.steps,
    collect_s: r.collect_s || 0,
    learn_s: r.learn_s || 0,
    train_score: r.games ? r.wins / r.games : null,
    value_loss: r.metrics?.loss,
    entropy: r.metrics?.entropy,
  }));
  return {
    name: "ice-v2",
    phase: v.phase,
    history,
    version: v.round ?? -1,
    pending: v.pending || [],
    frames: sum(history, "frames"),
    sessions: [],
    side: 6,
  };
}
function iceStatus(v) {
  const q = v.qualification;
  const batch = ["demonstrations", "training", "imitation"].includes(v.phase) && v.batch;
  const verified = batch ? (batch.completed + " / " + batch.scheduled + " verified in current batch") : q ? `${q.wins} wins from ${q.completed} games` : "Awaiting 18/18 development wins";
  const comparing = ["setup", "demonstrations", "imitation", "training", "comparing"].includes(v.phase) && !v.promoted;
  const remaining = comparing && v.deadline ? sec(Math.max(0, v.deadline - data.time)) + " left in comparison" : "";
  const tone = ["failed", "low_disk", "interrupted"].includes(v.phase) ? "red" :
    ["paused", "pausing", "retained"].includes(v.phase) ? "gold" : "green";
  return `<div class="status">${pill(campaignLabels[v.phase] || v.phase, tone)}
    <b>Iraq · Ice V2</b><span class="divider"></span>
    <span>${v.round > 0 ? "Checkpoint " + version(v.round) : "Warm start"}</span>
    <span>Up to ${fmt(v.workers)} workers</span>
    ${batch && v.prefetched && comparing ? `<span>Incumbent tests · ${fmt(v.prefetched)} / 72 ready</span>` : ""}
    <span>${remaining}</span></div>
    <div class="objective"><b>Brutal · target 96/96</b><span>${esc(verified)}</span>
      <span>Deployed · ${esc(v.champion || v.incumbent || "Pending")}</span>
      <span>${v.benchmark ? (v.benchmark.amp ? "Mixed precision" : "FP32") : "Precision test pending"}</span>
    </div>${v.error ? `<p role="alert" class="red">${esc(v.error)}</p>` : ""}`;
}
function iceDetails(rows, v) {
  const rounds = rows.filter(r => r.stage === "ppo");
  const last = rounds.slice(-1)[0];
  if (!last) return "";
  const ice = (v.replays || []).filter(r => r.role === "training" && r.round > 0 &&
    r.round <= last.round && r.map === "ice");
  function iceResults(label, native) {
    const games = ice.filter(r => r.enemy?.startsWith("brutal-") === native);
    if (!games.length) return "";
    const wins = games.filter(r => r.score === 1).length;
    const draws = games.filter(r => r.score === 0.5).length;
    return meter(label, `${wins}W · ${draws}D · ${games.length - wins - draws}L`, wins / games.length, native ? "accent" : "blue");
  }
  function meter(label, text, ratio, color) {
    return `<div class="device"><div class="flex"><span>${esc(label)}</span>
      <span class="readout">${esc(text)}</span></div>${bar(100 * ratio, color)}</div>`;
  }
  const starts = ["0", "6"].map(start => {
    const counts = rounds.map(r => r.starts?.[start]).filter(Boolean);
    const wins = sum(counts, "wins"), games = sum(counts, "games");
    return meter("Start " + start, games ? `${wins} / ${games} wins · ${pct(wins / games)}` : "Pending", games ? wins / games : 0, "blue");
  });
  const heads = ["Buildings", "Unit production", "Attack timing", "Squad targets"].map((name, i) => {
    const count = last.metrics?.opportunities?.[i];
    const rate = count === 0 ? null : last.effective?.[i];
    return meter(name, pct(rate), rate || 0, "green");
  });
  const foes = new Map();
  for (const r of rounds)
    for (const [name, count] of Object.entries(r.opponents || {}))
      foes.set(name, (foes.get(name) || 0) + count);
  const total = sum(rounds, "games");
  const opponents = [...foes].sort((a,b) => b[1] - a[1]).map(([name, count]) =>
    meter(rivals[name] || name, `${count} · ${pct(count / total)}`, count / total, "accent"));
  return `<div class="twocol">
    <section class="panel"><div class="section"><h2>Standard Ice</h2><small>Training · all rounds</small></div>
      ${starts.join("")}
      ${iceResults("Native Brutal", true)}
      ${iceResults("Practice opponents", false)}
    <div class="section mt-4"><h2>Opponents ${help("rival")}</h2><small>${fmt(total)} training games</small></div>
      ${opponents.join("")}
    </section>
    <section class="panel"><div class="section"><h2>Decisions affecting orders ${help("effective")}</h2><small>${version(last.round)}</small></div>
      ${heads.join("")}
      <p class="mt-3">Share of choices that influenced issued orders. Only opportunities with more than one legal action count.</p>
      <div class="timer"><span>Collection · ${sec(last.collect_s)}</span><span>Learning · ${sec(last.learn_s)}</span></div>
    </section>
  </div>`;
}
const gpuPanel = document.createElement("section");
gpuPanel.id = "gpu-sim";
gpuPanel.className = "panel mb-3";
gpuPanel.hidden = true;
$("speed").before(gpuPanel);
let gpuPanelKey;
function gpuResearch(info) {
  const key = JSON.stringify(info ?? null);
  if (key === gpuPanelKey) return;
  gpuPanelKey = key;
  const { pilot, bench, search } = info || {};
  gpuPanel.hidden = !pilot && !bench && !search;
  if (gpuPanel.hidden) return;
  const col = pilot && bench ? "col-12 col-lg-6" : "col-12";
  const wdl = (score) => [score.wins, score.draws, score.losses].map(fmt).join(" / ");
  const scores = pilot ? `<div class="${col}">
    <b class="blue">${fmt(pilot.trials)} training skirmishes</b>
    <small> · ${fmt(pilot.imitation)} imitation + ${fmt(pilot.rounds)} PPO updates</small>
    ${pilot.seconds ? `<div class="pilot-stats">
      <span>${fmt(pilot.batch)} worlds at once</span><span>${sec(pilot.seconds)} training</span>
      <span>${fmt(pilot.decisions/pilot.seconds)} decisions/s</span></div>` : ""}
    <p>${pilot.aligned ? "Longer approaches and Ice-based starting forces." : "Short ground engagements."}
      ${pilot.graphs ? "CUDA graphs enabled." : ""} ${pilot.fused ? "Fused CUDA learner." : ""}</p>
    ${table(["Scenarios", "PPO · W / D / L", "Teacher · W / D / L"],
      [["Ice", pilot.scores.ice], ["Transfer", pilot.scores.test]].map(([label, row]) =>
        [label, wdl(row.ppo), wdl(row.teacher)]))}
    <p class="mt-2">Each policy played ${fmt(pilot.pairs)} mirrored pairs (${fmt(pilot.pairs * 2)} games) per row against the same three scripts.</p>
    ${pilot.challenge ? `<div class="challenge"><b>New opponents · PPO win rate</b>
    ${["ice","test"].map(k=>{const x=pilot.challenge[k],n=x.wins+x.losses+x.draws;return `<div class="flex"><span>${k==="ice"?"Ice":"Transfer"}</span><span>${fmt(x.wins)} / ${fmt(n)} · ${pct(x.wins/n)}</span></div>`;}).join("")}
    <p>Three unfamiliar scripts, both seats. Draws count as zero wins.</p></div>` : ""}
  </div>` : "";
  const timings = bench ? `<div class="${col}">
    <b class="blue">Median time for 16 simulation steps</b>
    <small> · ${fmt(bench.workers)} CPU ${bench.workers === 1 ? "worker" : "workers"}</small>
    ${table(["Batch", "CPU ms", "GPU ms", "Faster"], bench.rows.map(({ batch, cpu_ms, gpu_ms }) => {
      const gpu = cpu_ms > gpu_ms;
      const factor = Math.max(cpu_ms, gpu_ms) / Math.min(cpu_ms, gpu_ms);
      const faster = factor === 1 ? "Equal" : `<span class="${gpu ? "green" : "gold"}">${gpu ? "GPU" : "CPU"} ${factor.toFixed(2)}×</span>`;
      return [fmt(batch), cpu_ms.toFixed(2), gpu_ms.toFixed(2), faster];
    }))}
    <p class="mt-2">GPU data stays on device. Timings exclude transfers, learning and replay checks.</p>
  </div>` : "";
  const points = row => pct((row.wins + row.draws * 0.5) / (row.wins + row.draws + row.losses));
  const trials = search ? `<div class="mt-3 border-top pt-3" id="gpu-search">
    <div class="section flex-wrap gap-2"><b class="blue">Tactic search ${help("gpu_search")}</b>
      <small>Completed ${esc(new Date(search.finished * 1000).toLocaleString())}</small></div>
    <div class="pilot-stats"><span>${fmt(search.arms)} tactics</span><span>${fmt(search.games)} skirmishes</span>
      <span>${sec(search.seconds)} total</span><span>${fmt(search.horizon)} frame limit</span></div>
    ${table(["Scenario", "Teacher score", "Selected score", "Selected W / D / L"],
      [["Ice", "ice"], ["Transfer", "transfer"], ["Short approach", "short"]].map(([label, key]) => {
        const row = search.scores[key];
        return [label, points(row.teacher), points(row.selected), wdl(row.selected)];
      }))}
    <p class="mt-2">Each row uses ${fmt(search.layouts)} layouts, both starts and three opponents. A draw earns half a point.</p>
  </div>` : "";
  gpuPanel.innerHTML = `<div class="section flex-wrap gap-2"><h2>GPU simulator research ${help("gpu_sim")}</h2>${pill(pilot ? (pilot.device || "GPU") + " pilot completed" : "Reduced simulation", "gold")}</div>
    <p class="mt-2">The CPU runs full Arena games. The GPU updates the campaign model after collection. These separate GPU battles are excluded from Brutal scores and campaign speed.</p>
    ${pilot?.finished ? `<small>Pilot saved ${esc(new Date(pilot.finished*1000).toLocaleString())}</small>` : ""}
    <div class="row g-3 mt-0">${scores}${timings}</div>${trials}`;
}
function simulatorPanel(sim) {
  const s = sim?.summary;
  if (!sim?.pairs || !s?.accepted || !s.before_fps || !s.after_fps) return "";
  const threads = /^stock(\d+)$/.exec(sim.mode)?.[1];
  const placement = sim.affinity && sim.groups ? ` · each match stays within one of ${fmt(sim.groups)} L3 cache groups` : "";
  return `<section class="panel mb-3" id="sim-proof">
    <div class="section"><h2>Simulator A/B test</h2>${pill("+" + pct(s.after_fps / s.before_fps - 1) + " per worker")}</div>
    <div class="mt-3"><b class="gold">${fmt(s.before_fps)} → ${fmt(s.after_fps)} verified fps per worker</b></div>
    <div class="mt-2">Active · ${threads ? fmt(threads) + " threads per match" : esc(sim.mode)}${placement}</div>
    <p class="mt-2">${fmt(sim.pairs)} paired games · ${fmt(sim.ice_pairs)} on Ice · ${fmt(s.frames)} frames per configuration. Total worker time including replay verification fell from ${s.wall_s.before.toFixed(2)} s to ${s.wall_s.after.toFixed(2)} s. Combined training speed depends on worker load.</p>
  </section>`;
}
function precisionPanel(b) {
  if (!b?.fp32_ms || !b?.bf16_ms) return "";
  const longest = Math.max(b.fp32_ms, b.bf16_ms);
  return `<section class="panel">
    <div class="section"><h2>CUDA precision test</h2>${pill(b.amp ? "BF16 selected" : "FP32 selected", "blue")}</div>
    <div class="flex mt-3"><span>FP32</span><span>${b.fp32_ms.toFixed(2)} ms</span></div>
    ${bar(100*b.fp32_ms/longest, "accent")}
    <div class="flex mt-3"><span>Mixed BF16</span><span>${b.bf16_ms.toFixed(2)} ms</span></div>
    ${bar(100*b.bf16_ms/longest, "green")}
    <p class="mt-3">Median update time on the same batch. ${b.parity ? "Both modes passed the numerical comparison." : "The results differed beyond tolerance."}</p>
  </section>`;
}
function offlinePanel(v) {
  const f = v?.fast;
  if (!f) return "";
  const cpu = f.cpu?.median_seconds;
  return `<div class="twocol" id="offline">
    <section class="panel">
      <div class="section"><h2>Replay training</h2>${pill(f.device.toUpperCase() + " · " + version(f.source_round), "blue")}</div>
      <div class="flex mt-3"><span>Verified games</span><span>${fmt(f.fit_games)} fit · ${fmt(f.holdout_games)} held out</span></div>
      <div class="flex mt-2"><span>${fmt(f.candidates_count)} candidates × ${fmt(f.epochs)} epochs</span><span>${sec(f.train_s)} fitting</span></div>
      <div class="flex mt-2"><span>Candidate decisions/s</span><span>${fmt(f.decisions_per_second)}</span></div>
      <div class="flex mt-2"><span>Held-out loss</span><span>${f.previous.toFixed(4)} → ${f.loss.toFixed(4)}</span></div>
      <p class="mt-3">${f.improves_proxy ? "Lower loss on the held-out training round." : "The starting policy matched or beat every candidate."} Only verified matches decide promotion.</p>
    </section>
    <section class="panel">
      <div class="section"><h2>Ice replay profile</h2>${pill(v.decoder === "reuse" ? "Buffer reuse" : "Reference parser","blue")}</div>
      ${cpu ? `<div class="flex mt-3"><span>2 CPU threads</span><span>${sec(cpu[2])}</span></div>
        ${bar(100*cpu[2]/Math.max(cpu[2],cpu[4]), "accent")}
        <div class="flex mt-2"><span>4 CPU threads</span><span>${sec(cpu[4])}</span></div>
        ${bar(100*cpu[4]/Math.max(cpu[2],cpu[4]), "blue")}
        <p class="mt-3">Median verification time for seed ${fmt(f.cpu.seed)} under live load.</p>` : "<p>CPU timings unavailable.</p>"}
      ${f.path ? `<p>Path batches took ${pct(f.path.fraction)} of replay time, including overlapping work. Active frames averaged ${f.path.active_mean.toFixed(2)} searches.</p>` : ""}
    </section>
  </div>`;
}
function matchedResults(replays) {
  const rows = (replays || []).filter(r => ["incumbent", "challenger"].includes(r.role));
  const games = new Map();
  for (const game of rows) {
    if (game.enemy === "baseline") continue;
    const key = [game.map, game.seed, game.enemy, game.swap].join(":");
    if (!games.has(key)) games.set(key, {});
    const pair = games.get(key);
    pair[game.role] ??= game;
  }
  const groups = new Map();
  for (const {incumbent: a, challenger: b} of games.values()) {
    if (!a || !b) continue;
    const labels = a.map === "ice"
      ? ["Ice · start " + (a.swap ? "6" : "0"), "Ice · " + (rivals[a.enemy] || a.enemy)]
      : [rooms[a.map] || a.map];
    for (const label of labels) {
      if (!groups.has(label)) groups.set(label, {games:0, incumbent:0, challenger:0});
      const g = groups.get(label);
      g.games++;
      g.incumbent += Number(a.score === 1);
      g.challenger += Number(b.score === 1);
    }
  }
  if (!groups.size) return "";
  return `<div class="section mt-4"><h2>Matched results</h2><small>Same opponent, seed and start</small></div>
    <p>Ice games appear under both starting position and opponent. Unmatched games are excluded.</p>
    ${table(["Matchup", "Pairs", "Incumbent wins", "Challenger wins"],
      [...groups].sort(([a],[b]) => a.localeCompare(b)).map(([label, x]) => [esc(label), x.games, x.incumbent, x.challenger]))}`;
}
function comparison(v) {
  if (!v) return "";
  const groups = [["ice", "Standard Ice", 24], ["transfer", "Unfamiliar maps and starts", 24],
    ["familiar", "Dune and Hail Mary", 12], ["script", "Pressure script", 12]];
  let done = 0;
  const body = groups.map(([key, label, n]) => {
    const a = v.evaluation?.incumbent?.[key], b = v.evaluation?.challenger?.[key];
    done += (a?.completed || 0) + (b?.completed || 0);
    const summary = r => r?.completed ? `${r.wins} / ${r.completed}` : "—";
    const delta = (b?.wins || 0) - (a?.wins || 0);
    const both = a?.completed === n && b?.completed === n;
    const ci = v.intervals?.[key];
    const interval = ci ? ci.map(x => (100*x).toFixed(1)).join(" to ") + " pp" : "?";
    return [label, n, summary(a), summary(b),
      both ? `<b class="${delta < 0 ? "red" : delta > 0 ? "green" : "muted"}">${delta > 0 ? "+" : ""}${delta}</b>` : "—", both && ci ? esc(interval) : "—"];
  });
  return `<section class="panel comparison"><div class="section"><h2>Ice V2 · paired comparison</h2>
    ${pill(done + " / 144 verified", done === 144 ? "green" : "blue")}</div>
    <p>Incumbent ${esc(v.incumbent || "pending")} and challenger play the same seeds from both starts. Figures show wins per verified game. Intervals estimate the change in win rate in percentage points, resampling seeds with both starts together.</p>
    ${bar(100 * done / 144, "accent")}
    ${table(["Test", "Games each", "Incumbent", "Challenger", "Win difference", "95% paired interval"], body)}
    <div class="objective"><b>${v.promoted ? "Challenger promoted" : v.phase === "retained" ? "Incumbent retained" : "Promotion criteria"}</b>
      <span>${esc(v.reason || "Gain at least three Ice wins across both starts and two factions. Allow at most one fewer win on transfer maps and one fewer on familiar maps.")}</span>
    </div>
    ${v.qualification ? `<p>Full qualification · ${fmt(v.qualification.wins)} wins from ${fmt(v.qualification.completed)} verified games. Target ${v.qualification.scheduled}/${v.qualification.scheduled}.</p>` : ""}
    ${matchedResults(v.replays)}
  </section>`;
}
function objective(detail = false) {
  const c = data.campaign;
  if (!c) return "";
  const d = c.current || c.last;
  const next = c.next_check || 3;
  const section = c.challenge?.overall;
  const test = d
    ? `Development · ${version(d.version)} · ${d.wins} wins, ${d.draws} draws, ${d.losses} losses (${d.completed}/18)`
    : `First 18-game check at ${version(next)}`;
  const full = section
    ? `Full test · ${section.wins} wins in ${section.verified} verified games`
    : "18 wins unlock the full test";
  const checked = (c.replays || []).filter(x => x.source === "development");
  const ice = checked.filter(x => x.version === d?.version && x.map === "ice");
  function mapScore(x, map) {
    if (x.map_wins) return x.map_wins[map] + " / 6";
    const games = checked.filter(g => g.version === x.version && g.map === map);
    if (!games.length) return "—";
    return games.filter(g => g.score === 1).length + " / " + games.length + (games.length < 6 ? " so far" : "");
  }
  const scope = c.ice_only ? "Standard Ice only" : "Ice";
  const label = c.focus === "ice" ? `<b>${scope} · ${fmt(c.ice_per_batch)}/${fmt(c.games_per_batch || 14)} training games</b><span class="ice-stat">Ice check · ${ice.length ? ice.filter(x => x.score === 1).length + " wins in " + ice.length : "pending"}</span>` : "";
  const schedule = c.ice_only ? `<span>From ${version(c.ice_only.version)} · WP 0 and 6 · 3 factions · Korea excluded</span>` : "";
  const cap = data.frame_limit ? `<span>New games · draw at ${fmt(data.frame_limit)} frames</span>` : "";
  const heading = `<div class="objective">${label}${schedule}<b>${help("development","Brutal · target 96/96")}</b><span>${esc(test)}</span><span>${esc(full)}</span>${cap}</div>`;
  if (!detail) return heading;
  const dev = [c.current,c.last,c.best].filter(Boolean).filter((v,i,a) => a.findIndex(x=>v.version===x.version)===i);
  return `<section class="panel"><div class="section"><h2>${hasWideRun() ? "Legacy campaign" : "Campaign"} · Iraq</h2>${pill(campaignLabels[c.phase],c.phase==="passed"?"green":"blue")}</div>
    <p>Every three rounds, a frozen player faces America, Iraq and Yuri from both starts. A perfect sweep qualifies for 72 new games plus 24 transfer games. Only wins count toward the target.</p>
    ${heading}
    ${dev.length ? table(["Checkpoint","Ice wins","Dune wins","Hail Mary wins","Verified","Wins","Draws","Losses"],dev.map(x=>[
      version(x.version),...["ice","dune","hail-mary"].map(m=>mapScore(x,m)),x.completed + " / 18",x.wins,x.draws,x.losses])) : ""}
    </section>`;
}
// Count increases in written frame numbers for the same games only. A new
// worker or a reused slot cannot contribute frames until a second sample.
let recent = [], samplingKey = "";
function liveAdvance(run, time) {
  const key = [run.name,run.current,run.started].join("/");
  const records = new Map(run.pending.filter(g => !g.verifying && !g.done && Number.isFinite(g.observed?.frame))
    .map(g => [g.slot + "/" + g.seed, g.observed.frame]));
  const previous = recent.slice(-1)[0];
  if (key !== samplingKey || !records.size || run.phase !== "collecting" ||
      previous && (time - previous.time > 7 || time < previous.time)) {
    recent = [];
    samplingKey = key;
  }
  if (!records.size || run.phase !== "collecting") return "";
  if (recent.slice(-1)[0]?.time !== time) {
    let frames = 0;
    const last = recent.slice(-1)[0];
    if (last) for (const [id, frame] of records) {
      if (last.records.has(id)) frames += Math.max(0,frame-last.records.get(id));
    }
    recent.push({time, records, frames});
    recent = recent.filter(s=>time-s.time <= 13);
  }
  const elapsed = time-recent[0].time;
  const value = elapsed >= 2 ? `≈ ${fmt(sum(recent.slice(1),"frames")/elapsed)} fps · ${Math.round(elapsed)} s` : "Sampling…";
  return `<span class="advance">${help("live","Live estimate")} · <b>${value}</b></span>`;
}
const microLabels = {infested:"Infested", repair:"Repair", isolate:"Isolate", finish:"Finish",
  drone:"Drone fire", capture:"Sabotage", control:"Mind control"};
function microSummary(batch) {
  if (!batch.some(g => Object.hasOwn(g,"micro_events"))) return "";
  const logs = batch.filter(g => g.micro_events);
  const events = logs.filter(g => g.micro_events.records);
  const keys = Object.keys(microLabels);
  const head = `<div class="section mt-4"><h3>Tactical responses</h3>
    <small>${fmt(logs.length)} / ${fmt(batch.length)} match logs</small></div>`;
  if (!events.length) return head + `<p>${logs.length ? "No drone or interception events recorded yet." : "Waiting for tactical reports."}</p>`;
  const counts = logs.map(g => g.micro_events);
  const rows = events.map(({slot,micro_events:m}) => [slot, fmt(m.frame),
    ...keys.map(k => m[k] ? `<b class="gold">${fmt(m[k])}</b>` : "0")]);
  if (events.length > 1) rows.unshift(["All logs","—",...keys.map(k => fmt(sum(counts,k)))]);
  return head + `<p>Only slots with events are shown. Each observation counts every infested tank again.
    All other counts are orders issued so far. They cannot confirm a repair, kill or rescue.</p>` +
    table(["Slot","Last event",...Object.values(microLabels)],rows);
}
function matchupStyles(row) {
  const style = {standard:"Standard", bunker:"Bunker", cover:"Cover", tech:"Tech"};
  return row.style && row.enemy_style ? esc(style[row.style]) + " vs " + esc(style[row.enemy_style]) : "—";
}
function poolPanel(pool) {
  if (!pool) return "";
  const pcs = Object.entries(pool.workers).sort(([a,x],[b,y]) => y.done-x.done || a.localeCompare(b));
  const rows = pcs.map(([name,n]) => [
    esc(name), fmt(n.leased), fmt(n.verifying), `<b class="green">${fmt(n.done)}</b>`
  ]);
  return `<section class="panel mb-3">
    <div class="section flex-wrap"><h2>Ice training pool</h2>
      <div class="d-flex flex-wrap gap-2 align-items-center">
        <small>Round ${fmt(pool.round)} &middot; Updated ${stamp(pool.updated)}</small>
        ${pool.stale ? pill("Update overdue","gold") : pill("Collecting")}
      </div>
    </div>
    <div class="d-flex flex-wrap gap-2 mb-2">
      ${pill(fmt(pool.pending) + " pending","gold")}${pill(fmt(pool.leased) + " leased","blue")}
      ${pill(fmt(pool.verifying) + " verifying","gold")}${pill(fmt(pool.done) + " / " + fmt(pool.total) + " done")}
    </div>
    ${bar(100 * pool.done / pool.total, "green")}
    <p class="mt-2">${pool.stale ? "No recent update from the coordinator. Counts show the last report."
      : "Each leased game is assigned to one PC. A game counts as done after the coordinator accepts it."}</p>
    ${rows.length ? table(["PC","Leased","Verifying","Done"],rows) : '<small>Waiting for a PC to claim a game.</small>'}
  </section>`;
}

function currentGames(batch, finished, scheduled, workers, pooled = false) {
  const sampled = batch.some(g => g.observed);
  const incidents = batch.some(g => g.miner_events);
  const columns = ["Slot", "Map", "Opponent", "Result", "Decisions", "Seed"];
  const styles = batch.some(g => g.style);
  if (styles) columns.push("Learner vs opponent");
  if (incidents) columns.push("Miner alerts", "Escorts", "Resumptions", "Injured miners");
  const rows = batch.map(g => [
    g.slot, esc(rooms[g.map] || g.map), esc(rivals[g.enemy] || g.enemy),
    g.done ? outcome(g) : g.verifying ? '<span class="gold">Verifying ' + sec(g.verify_s || 0) + '</span>' : '<span class="green">Playing</span>', fmt(g.steps), g.seed,
    ...(styles ? [matchupStyles(g)] : []),
    ...(incidents ? (g.miner_events ? [
      fmt(g.miner_events.alarms), fmt(g.miner_events.escorts), fmt(g.miner_events.resumes),
      fmt(g.miner_events.injured) + " / " + fmt(g.miner_events.miners)
    ] : Array(4).fill("—")) : [])
  ]);
  const summary = sampled ? `<div class="section mt-4"><h3>Latest forces</h3>${help("sample","Observation timing")}</div>
    <p>Last recorded counts per match. Armor counts tanks. Building totals include factories and labs. Select a heading for its definition.</p>
    ${table(["Slot","Frame","Credits","Power ±","Miners","Armor","Infantry","Air","Buildings","Factories","Lab","Queue","Sample"],
      batch.map(({slot,observed:o,sampled_at:t}) => o ? [
        slot, fmt(o.frame), `<b class="accent">${fmt(o.cash)}</b>`,
        `<span class="${o.power < 0 ? 'red' : 'green'}">${o.power > 0 ? '+' : ''}${fmt(o.power)}</span>`,
        fmt(o.miners),fmt(o.armor),fmt(o.infantry),fmt(o.aircraft),fmt(o.buildings),fmt(o.factories),
        o.lab ? '<span class="blue">Yes</span>' : "No",fmt(o.queues),stamp(t)
      ] : [slot,...Array(12).fill("—")]))}` : "";
  const verifying = batch.filter(g => g.verifying).length;
  const playing = batch.length - finished - verifying;
  return `<section class="panel live-games"><div class="section"><h2>${pooled ? "Game records on this PC" : "Current games"}</h2>
    ${pooled ? "" : `<div class="d-flex flex-wrap gap-2">${pill(playing + " playing" + (workers ? " · " + workers + " workers" : ""),"blue")}
    ${verifying ? pill(verifying + " verifying","gold") : ""}
    ${pill(Math.max(0,scheduled-batch.length) + " queued","gold")}${pill(finished + " / " + scheduled + " finished", "accent")}</div>`}</div>
    ${pooled ? "" : bar((finished * 100) / scheduled, "accent")}
    ${incidents ? '<p class="mt-2">Alerts and orders accumulate per game. Injured miners show the latest count. An escort order does not confirm a rescue.</p>' : ""}
    ${table(columns,rows)}${microSummary(batch)}${summary}</section>`;
}
const elo = {loading:false, version:null, next:0, expanded:false, pools:new Map()};
const eloPreview = 5;
function showEloPool() {
  const rows = elo.pools.get(Number($("elo-pool").value)) || [];
  const latest = rows.reduce((last,r) => r.role !== "opponent" && /^(Paired|Map) v\d+$/.test(r.label) &&
    (!last || r.label > last.label) ? r : last, null);
  const panel = $("elo-latest");
  panel.hidden = !latest;
  panel.innerHTML = latest ? `<b>Latest rated learner · ${esc(latest.label)}</b>
    <span>${esc(latest.country)} · ${esc(latest.style)}</span>
    <strong>${latest.rating.toFixed(2)} Elo</strong>
    <span>${fmt(latest.wins)} W · ${fmt(latest.draws)} D · ${fmt(latest.losses)} L</span>
    ${latest.provisional ? '<small class="elo-provisional">Provisional</small>' : ""}` : "";
  const roles = {learner:"Learner",opponent:"Opponent",both:"Both roles"};
  const show = elo.expanded ? rows : rows.slice(0,eloPreview);
  const scroll = $("elo-list");
  scroll.hidden = !rows.length;
  $("elo-rows").innerHTML = show.map(r => {
    const provisional = r.provisional ? '<small class="elo-provisional" title="Fewer than 12 matched seeds. This rating can change quickly.">Provisional</small>' : "";
    const style = r.style.charAt(0).toUpperCase() + r.style.slice(1);
    return `<tr><td><b>${esc(r.label)}</b> <small class="elo-role">${esc(roles[r.role])}</small>
      <small class="elo-strategy">${esc(r.country)} · ${esc(style)}</small></td>
      <td><strong class="readout">${r.rating.toFixed(1)}</strong>${provisional}</td>
      <td title="${fmt(r.games)} rated games">${fmt(r.wins)} / ${fmt(r.draws)} / ${fmt(r.losses)}</td>
      <td>${fmt(r.pairs)}</td></tr>`;
  }).join("");
  const toggle = $("elo-toggle");
  toggle.hidden = rows.length <= eloPreview;
  toggle.setAttribute("aria-expanded", String(elo.expanded));
  toggle.textContent = elo.expanded ? "Show top " + eloPreview : "Show all " + fmt(rows.length) + " in pool";
}
function showStarts(starts,coverage) {
  $("elo-starts").hidden = starts.length !== 2 || !starts[0].games;
  $("elo-coverage").textContent = coverage+" · Both players swap slots when they swap starts.";
  $("elo-start-rows").innerHTML = starts.map(row => {
    const pct = row.games ? 100*row.wins/row.games : 0;
    return `<div class="col-12 col-sm-6"><div class="elo-start-card">
      <b>Start ${fmt(row.waypoint)}</b> · ${pct.toFixed(1)}% wins
      <small>${fmt(row.wins)} W · ${fmt(row.draws)} D · ${fmt(row.losses)} L</small>
      <div class="progress"><div class="progress-bar" style="width:${pct}%"></div></div>
    </div></div>`;
  }).join("");
}
// A running older monitor may still have the previous read-only Elo API.
// Derive the most recent complete split from its verified replay page.
async function recentStarts(report,branch) {
  if (report.learner_starts || !report.latest || report.invalid_pairs || branch !== "ice-pairs") return;
  try {
    const response = await fetch("/api/training-replays/ice-pairs/"+report.latest,
      {cache:"no-store",signal:timeoutSignal(30000)});
    if (!response.ok) return;
    const data = await response.json();
    if (data.round!==report.latest || data.missing || data.rows.length!==32) return;
    const rated = data.rows.filter(r => r.mirror===false && r.verified && r.map==="ice");
    const seeds = new Set(rated.map(r => r.seed));
    const starts = [0,6].map(waypoint => {
      const games = rated.filter(r => r.waypoint===waypoint && r.swap===(waypoint===6) && [0,0.5,1].includes(r.score));
      return {waypoint,games:games.length,unique:new Set(games.map(r=>r.seed)).size,
        wins:games.filter(r=>r.score===1).length,draws:games.filter(r=>r.score===0.5).length,
        losses:games.filter(r=>r.score===0).length};
    });
    if (seeds.size===8 && rated.length===16 && starts.every(r=>r.games===8 && r.unique===8)
        && active?.name===branch && elo.version===report.latest) {
      showStarts(starts,"Latest rated Iraq round · "+report.latest);
    }
  } catch { /* Keep the verified ratings visible if the extra page is busy. */ }
}
function showElo(report) {
  showStarts(report.learner_starts || [],"All rated Iraq rounds");
  const pools = new Map();
  for (const row of report.rows) {
    if (!pools.has(row.pool)) pools.set(row.pool,[]);
    pools.get(row.pool).push(row);
  }
  elo.pools = pools;
  const select = $("elo-pool"), selected = Number(select.value);
  select.replaceChildren(...Array.from(pools.keys(),pool => new Option("Pool " + pool + " of " + pools.size,String(pool))));
  if (pools.has(selected)) select.value = String(selected);
  $("elo-options").hidden = !pools.size;
  $("elo-status").textContent = pools.size ?
    `${fmt(report.rated_games)} rated games · ${fmt(report.pairs)} pairs · ${fmt(pools.size)} separate pool${pools.size===1 ? "" : "s"}` :
    "Waiting for complete seed pairs against other checkpoints.";
  $("elo-note").textContent = [report.unrated ? report.unrated + " awaits its first rated games" : "",
    report.updated ? "Updated " + new Date(report.updated*1000).toLocaleString() : ""].filter(Boolean).join(" · ");
  $("elo-excluded").textContent = `${fmt(report.skipped_mirrors)} mirror games excluded · ${fmt(report.invalid_pairs)} invalid pairs`;
  showEloPool();
}
async function refreshElo(force = false) {
  const panel = $("ice-elo");
  panel.hidden = !["ice-pairs","ice-map","ice-remote","ice-remote-v0036","ice-remote-v0046","ice-remote-v0047","ice-remote-tactics"].includes(active?.name);
  if (panel.hidden || document.hidden || !$("training").classList.contains("active") || elo.loading) return;
  const current = active.version, branch = active.name;
  if (!force && elo.branch === branch && elo.version === current && Date.now() < elo.next) return;
  if (elo.branch !== branch) {
    $("elo-starts").hidden = $("elo-latest").hidden = $("elo-list").hidden = $("elo-options").hidden = true;
    $("elo-status").textContent = "Checking matches…";
    $("elo-note").textContent = $("elo-excluded").textContent = "";
  }
  elo.branch = branch;
  elo.loading = true;
  $("elo-refresh").disabled = true;
  $("elo-refresh").textContent = "Checking…";
  elo.version = current;
  try {
    const response = await fetch("/api/"+branch+"/elo",{cache:"no-store",signal:timeoutSignal(45000)});
    if (!response.ok) throw new Error("Ratings unavailable");
    const report = await response.json();
    if (!Array.isArray(report.rows) || report.latest < current) throw new Error("Incomplete Elo report");
    if (active?.name !== branch) { elo.next = 0; return; }
    showElo(report);
    void recentStarts(report,branch);
    elo.next = Date.now()+60000;
  } catch {
    $("elo-status").textContent = "Ratings unavailable. Retrying automatically.";
    $("elo-starts").hidden = $("elo-latest").hidden = $("elo-options").hidden = $("elo-list").hidden = $("elo-toggle").hidden = true;
    $("elo-note").textContent = $("elo-excluded").textContent = "";
    elo.next = Date.now()+15000;
  } finally {
    elo.loading = false;
    $("elo-refresh").disabled = false;
    $("elo-refresh").textContent = "Refresh Elo";
  }
}
$("elo-refresh").addEventListener("click", () => refreshElo(true));
$("elo-pool").addEventListener("change", () => {
  elo.expanded = false;
  $("elo-list").scrollTop = 0;
  showEloPool();
});
$("elo-toggle").addEventListener("click", () => {
  elo.expanded = !elo.expanded;
  showEloPool();
});
function sessionClock(session, now) {
  if (!session) return "";
  const local = t => esc(new Date(t*1000).toLocaleString(undefined,
    {month:"short", day:"numeric", hour:"numeric", minute:"2-digit", second:"2-digit", timeZoneName:"short"}));
  const duration = seconds => {
    const s = Math.max(0,Math.floor(seconds));
    return [Math.floor(s/3600), Math.floor(s/60)%60, s%60].map(n => String(n).padStart(2,"0")).join(":");
  };
  const {phase, started, end, updated} = session;
  const active = session.active && now < end;
  const label = {joining:"Joining current round", training:"Training", evaluating:"Evaluating Brutal",
    stopped:"Stopped", complete:"Complete", failed:"Failed", interrupted:"Interrupted", expired:"Time elapsed"};
  const status = session.active && !active ? "expired" : phase;
  const stopped = !active && status !== "expired";
  const at = stopped ? updated : Math.min(now,end);
  const next = active && session.next_check && session.next_check > now ? local(session.next_check) : "";
  return `<div class="objective" aria-label="Eight-hour self-play session">
    <b>8-hour session</b>${pill(label[status],active ? "green" : ["interrupted","failed"].includes(status) ? "red" : "blue")}
    <span>${status === "interrupted" ? "Elapsed at last update" : "Elapsed"} <strong class="readout">${duration(at-started)}</strong></span>
    ${stopped ? "" : `<span>Remaining <strong class="readout">${duration(end-at)}</strong></span>`}
    <span>${active ? "Ends" : "Scheduled end"} · ${local(end)}</span>
    ${next ? `<span>Next Brutal check · ${next}</span>` : active && session.next_check ? "<span>Brutal check due after checkpoint</span>" : ""}
  </div>`;
}
function sessionComparison(session) {
  if (!session) return "";
  const result = session.latest;
  const heading = "Native Brutal · Latest comparison";
  if (!result) return `<section class="panel mb-3"><div class="section"><h2>${heading}</h2>
    <small>${session.active && session.phase === "evaluating" ? "Evaluation running" : "No completed comparison yet"}</small></div></section>`;
  const [better,same,worse] = result.better_same_worse;
  const row = (player,[w,d,l]) => [player,fmt(w),fmt(d),fmt(l),pct((w+.5*d)/(w+d+l))];
  return `<section class="panel mb-3"><div class="section"><h2>${heading}</h2>
    <small>${fmt(better+same+worse)} matched games per checkpoint</small></div>
    ${table(["Player","Wins","Draws","Losses","Score"],[
      row("Paired " + version(result.version),result.candidate_wdl),
      row("Paired v0000 · Self-play v0003",result.base_wdl)])}
    <p class="mt-2 mb-0">Compared with the starting player, ${version(result.version)} did better in ${fmt(better)} games,
      the same in ${fmt(same)} and worse in ${fmt(worse)}. These results are separate from self-play.</p>
  </section>`;
}
function selfplayDetails(history, paired) {
  const latest = history.filter(h => h.snapshots?.length).slice(-1)[0];
  if (!latest) return "";
  return `<section class="panel"><div class="section"><h2>Self-play on Ice</h2>
    <small>Learner ${version(latest.version-1)} · Round ${version(latest.version)}</small></div>
    <p>${paired ? "The learner uses Iraq. Historical opponents use Iraq unless another country is shown." : "Both players use Iraq."}
    Current pairs use the same weights with independent decisions.
    Earlier checkpoints are frozen for comparison.</p>
    ${Number.isInteger(latest.trajectories) ? `<p>${fmt(latest.episodes)} games supplied ${help("trajectories",fmt(latest.trajectories) + " training trajectories")}.
      The second seat supplied ${fmt(latest.trajectories-latest.episodes)} of them. Each game counts once in the learner’s score.</p>` : ""}
    ${table(["Opponent","Games","Wins","Draws","Losses","Self-play score"],latest.snapshots.map(s => [
      esc(s.enemy),fmt(s.games),fmt(s.wins),fmt(s.draws),fmt(s.losses),pct((s.wins+.5*s.draws)/s.games)
    ]))}</section>`;
}
function rapidStatus(run) {
  const parent = run.source_run === "ice-battle" && Number.isInteger(run.source_version)
    ? `<span>From Ice Battle 8M ${version(run.source_version)}</span>` : "";
  const device = run.inference === "cuda" ? "CUDA" : run.inference === "cpu" ? "CPU" : "";
  const cache = typeof run.view_cache === "boolean" ? ` · View cache ${run.view_cache ? "on" : "off"}` : "";
  return parent + `<span>CPU simulation${device ? " · " + help("inference", device + " inference") : ""}${cache}</span>`;
}
function inferenceSummary(latest) {
  const stats = latest?.inference_stats;
  if (!stats || !Number.isFinite(stats.calls)) return "";
  const batches = Object.values(stats.batch_sizes || {}).reduce((n,x) => Number.isInteger(x) ? n+x : n,0);
  const mean = batches ? ` · ${(stats.calls / batches).toFixed(2)} calls per batch` : "";
  return `<div class="section mt-3"><b>${help("inference","Policy inference")} · ${version(latest.version)}</b>
    <small>${fmt(stats.games)} games</small></div>
    <p>${fmt(stats.calls)} calls${mean}. Service time overlaps match collection.</p>
    <div class="timer"><span>Setup · ${sec(stats.setup_s)}</span><span>Service · ${sec(stats.service_s)}</span>
    <span>Server CPU · ${sec(stats.server_cpu_s)}</span></div>`;
}
function diagnostics(row, v2) {
  const m = v2 ? row?.metrics : row;
  if (!m || !Number.isFinite(m.approx_kl)) return "";
  const count = m.actor_steps ?? m.steps;
  const number = x => Number.isFinite(x) ? x.toFixed(5) : "—";
  const extra = v2 ? ["Outcome loss","Anchor KL"] : ["Policy decisions","Active entropy"];
  const values = v2 ? [number(m.outcome_loss),number(m.anchor_kl)] :
    [fmt(count) + " / " + fmt(m.steps), count && m.entropy != null ?
      (m.entropy*m.steps/count).toFixed(3) + " nats" : "—"];
  return `<section class="panel mb-3">
    <div class="section"><h2>Latest policy update</h2><small>${version(row.version)} · PPO</small></div>
    ${table(["Epochs","Policy loss","Value loss","Approx. KL","Clip fraction",...extra],
      [[fmt(m.epochs),number(m.policy_loss),number(m.value_loss),number(m.approx_kl),pct(m.clip_fraction),...values]])}
    <p class="mt-3">${v2 ? "Losses measure the training objective. Compare matched games to judge play." :
      "Active entropy excludes scripted decisions. Compare it with the checkpoint average to see the effect of scripted openings."}</p>
  </section>`;
}
function decisionInfluence(batch) {
  const {head_counts: counts, steps} = batch;
  if (!Array.isArray(counts) || counts.length !== 4 || !Number.isInteger(steps) || steps <= 0 ||
      !counts.every(n => Number.isInteger(n) && n >= 0 && n <= steps)) return "";
  const labels = ["Economy", "Unit mix", "Target", "Attack stance"];
  return `<div class="section mt-3"><b class="gold">Decisions that affected orders</b>
    <span>${fmt(steps)} decision windows</span></div>
    <div class="timer">${counts.map((n,i) =>
      `<span>${labels[i]} ${fmt(n)} (${(n*100/steps).toFixed(2)}%)</span>`).join("")}</div>
    <p class="mt-2 mb-0">Each count shows how often another legal choice would have changed an order.
      Several choices can matter in the same window. These percentages measure influence on orders.</p>`;
}

function verificationSummary(batch) {
  if (!Number.isFinite(batch.verification_median_s)) return "";
  const engines = batch.verification_engines || {};
  const modes = [["stock","Arena"],["parallel","Cached parallel"],["serial","Cached serial"]]
    .filter(([key]) => Number.isInteger(engines[key]))
    .map(([key,label]) => `${label} ${fmt(engines[key])}`).join(" &middot; ");
  return `<div class="section mt-3"><b class="gold">Replay verification</b><span>${modes}</span></div>
    <div class="timer"><span>Median ${sec(batch.verification_median_s)}</span>
    <span>Longest ${sec(batch.verification_max_s)}</span></div>
    <p class="mt-2 mb-0">Collection includes these checks. Several games can verify at once.</p>`;
}

function training() {
  const r = active,
    h = r.history,
    batch = r.pending;
  const finished = batch.filter((g) => g.done).length;
  const campaign = r.name === "campaign" && data.campaign;
  const v = r.name === "ice-v2" && data.v2;
  const selfplay = isSelfplay(trainingSources[r.name]);
  const paired = ["ice-pairs","ice-map","ice-remote","ice-remote-v0036","ice-remote-v0046","ice-remote-v0047","ice-remote-tactics"].includes(r.name);
  const session = paired && r.session8h;
  const winsTitle = selfplay ? "Self-play wins" : "Ice wins";
  const iceSeries = Boolean(campaign || v || r.wide);
  const iceStats = h.filter(x => x.stage === "ppo" && x.ice_games);
  $("ice-rate").hidden = !iceSeries;
  $("ice-rate").textContent = selfplay ? "Wins" : "Ice";
  $("sim-fps").hidden = !iceSeries;
  document.querySelector('[data-key="train_score"]').textContent = v ? "Win rate" : "Score";
  document.querySelector('[data-key="value_loss"]').textContent = v ? "Loss" : "Value loss";
  if (!iceSeries && (metric === "fps" || metric === "ice_rate")) {
    metric = "train_score";
    document.querySelectorAll("[data-key]").forEach(btn=>btn.classList.toggle("selected",btn.dataset.key===metric));
  }
  const phaseName = r.phase;
  const phase = campaign && campaign.phase !== "training" ? campaignLabels[campaign.phase] : {
    joining: "Joining current round",
    training: "Training",
    evaluating: "Evaluating Brutal",
    expired: "Time elapsed",
    complete: "Complete",
    starting: "Starting",
    calibrating: "Calibrating CPU",
    collecting: "Collecting games",
    learning: "Learning",
    paused: "Paused",
    interrupted: "Interrupted",
    stopped: "Stopped",
    failed: "Failed",
    idle: "Idle",
  }[phaseName];
  const color = ["failed", "low_disk", "interrupted"].includes(campaign?.phase) || ["failed", "interrupted"].includes(phaseName)
    ? "red"
    : r.phase === "learning"
      ? "accent"
      : r.phase === "collecting"
        ? "green"
        : "blue";
  const side = { 0: "America", 6: "Iraq", 9: "Yuri" }[r.side];
  const collect = sum(h, "collect_s"),
    learn = sum(h, "learn_s"),
    total = collect + learn,
    games = sum(h, "episodes");
  const timed = h.filter(x => x.stage === "ppo" && Number.isFinite(x.fps));
  const timedSeconds = sum(timed, "collect_s");
  const latest = iceSeries && timed.slice(-1)[0];
  const batchTiming = (campaign || r.wide) && latest?.policy_credit ? `
    <div class="section mt-3"><b class="gold">${version(latest.version)} · Last batch</b>
      ${pill(latest.terrain_cache ? "Terrain cache active" : "Stock simulation", "blue")}</div>
    <div class="timer"><span>${fmt(latest.fps)} fps</span><span>Collection · ${sec(latest.collect_s)}</span>
      <span>Learning · ${sec(latest.learn_s)}</span></div>
    ${verificationSummary(latest)}
    <p class="mt-2 mb-0">${help("credit", fmt(latest.cuda_recurrent_batches || 0) + " parallel CUDA updates")} ·
      ${fmt(latest.actor_steps ?? latest.steps)} policy decisions · ${fmt(latest.scripted_steps || 0)} scripted decisions used for value prediction.</p>
    ${decisionInfluence(latest)}` : "";
  const samples = data.hardware,
    gpu = samples.slice(-1)[0]?.gpu;
  const elapsed =
    r.sessions.length && sum(r.sessions, "games") === games ? sum(r.sessions, "seconds") : total;
  const modelStatus = r.wide ? `<div class="objective">
    <b>${wideName(r)} · GRU ${fmt(r.hidden)}</b><span>${fmt(r.parameters)} parameters</span>
    <span>${fmt(sum(iceStats,"ice_games"))} standard Ice games · ${fmt(sum(h,"steps"))} decisions</span>
    ${selfplay ? `<span>${r.name.startsWith("ice-remote") ? "Self-play · Elo starts after round 2" : "Self-play only · Brutal evaluated separately"}</span>
      ${r.name === "ice-map" ? "<span>16 games with memory · 16 without per round</span>" : ""}
      ${["ice-rapid","ice-selfplay","ice-pairs"].includes(r.source_run) && Number.isInteger(r.source_version) ?
        `<span>From ${trainingLabels[trainingSources[r.source_run]]} ${version(r.source_version)}</span>` : ""}`
      : "<span>Training results only</span>"}${r.name === "ice-battle" ? "<span>From Ice 8M v0003 · Tank and miner protection</span>" :
      r.name === "ice-rapid" ? rapidStatus(r) : ""}</div>` : "";
  const workerCount = r.pool ? null : r.wide ? r.workers : campaign?.workers;
  $("status").innerHTML = v ? iceStatus(v) :
    `<div class="status">${pill(phase, color)}<b>${side}</b><span class="divider"></span>
 ${campaign && hasWideRun() ? '<b>Legacy campaign · GRU 256</b>' : ""}
 <span>${r.version < 0 ? "Demonstrations" : "Checkpoint " + version(r.version)}</span><span class="divider"></span>
 <span>${h.filter((x) => x.stage === "ppo").length}${r.goal && !campaign && !session ? " / " + r.goal : ""} PPO rounds</span>
 ${workerCount ? `<span>${help("slot",fmt(workerCount)+" workers")}</span>` : ""}
 ${r.rayon_threads ? `<span title="Size of each Arena simulation and replay verification thread pool">${fmt(r.rayon_threads)} Rayon threads per game</span>` : ""}
 <span>${r.pool ? `${r.pool.done} / ${r.pool.total} accepted &middot; ${r.pool.stale ? "Update overdue" : r.pool.verifying + " verifying"}` : phaseName === "calibrating" ? "Testing short Ice games outside training" : batch.length ? `${finished} / ${r.batch} matches finished this batch${selfplay ? " · " + batch.filter(g => g.verifying).length + " verifying" : ""}` : `${sec(total)} collecting and learning`}</span></div>` + (campaign ? objective() : modelStatus) + sessionClock(session,data.time);
  $("metrics").innerHTML =
    card(
      "games",
      v ? "Saved games" : "Training games",
      "accent",
      fmt(games),
      "",
      paired ? `${fmt(sum(h,"trajectories"))} training trajectories` : "Games in saved checkpoints",
      h.reduce((a,x) => { a.push((a.slice(-1)[0] || 0) + x.episodes); return a; }, []),
    ) +
    card(
      "steps",
      v || r.wide ? winsTitle : "Strategy decisions",
      "blue",
      v || r.wide ? fmt(sum(iceStats,"ice_wins")) : fmt(sum(h, "steps")),
      "",
      selfplay ? `${fmt(sum(iceStats,"ice_draws"))} draws · ${fmt(sum(iceStats,"ice_games")-sum(iceStats,"ice_wins")-sum(iceStats,"ice_draws"))} losses` :
        v || r.wide ? `Across ${fmt(sum(iceStats,"ice_games"))} Ice training games` : "Recorded decision steps",
      v || r.wide ? iceStats.map(x => x.ice_wins) : h.map(x => x.steps),
    ) +
    card(
      "speed",
      iceSeries ? "Combined collection" : "Simulation speed",
      "gold",
      iceSeries ? (timedSeconds ? fmt(sum(timed, "frames") / timedSeconds) : "—") : elapsed ? fmt(r.frames / elapsed) : "—",
      "fps",
      iceSeries ? (timed.length ? "Latest timed round · " + fmt(timed.slice(-1)[0].fps) + " fps" : "Awaiting a timed round") : "Average simulated frames/s",
      iceSeries ? timed.map(x => x.fps) : h.filter(x => x.collect_s).map(x => (x.steps * 128) / (x.collect_s + x.learn_s)),
    ) +
    card(
      "gpu",
      "GPU utilization",
      "green",
      fmt(gpu),
      gpu == null ? "" : "%",
      samples.length ? "System sample · " + stamp(samples.slice(-1)[0].time) : "Reading GPU…",
      samples
        .slice(-32)
        .map((x) => x.gpu)
        .filter(Number.isFinite),
    );
  const advance = liveAdvance(r,data.time);
  $("freshness").innerHTML = latest ? `<div class="data-strip">
    <span><i></i> Polling every 3 s</span>
    <span>${help("combined","Collection average")} · ${fmt(timed.length)} saved rounds · updates after each batch</span>
    <span>Last timed · ${version(latest.version)}${latest.saved_at ? " at " + stamp(latest.saved_at) : ""}</span>
    ${advance}</div>` : r.wide && advance ? `<div class="data-strip">${advance}</div>` : "";
  plot(h);
  hardware(samples);
  $("ice-detail").innerHTML = v ? iceDetails(h, v) : selfplay ? sessionComparison(session) + selfplayDetails(h,paired) : "";
  $("workers").innerHTML = poolPanel(r.pool) + (v && batch.length
    ? `<section class="panel"><div class="section"><h2>Current games</h2>${pill(batch.length + " active")}</div>
       ${table(["Map", "Match", "Seed", "Decisions", "Elapsed", "Stage"], batch.map(g => [
         esc(g.map), esc(g.lineup), fmt(g.seed), fmt(g.steps), sec(Math.max(0, data.time - g.started)),
         g.verifying ? "Replay verification" : "Simulation",
       ]))}</section>`
    : batch.length
    ? currentGames(batch, finished, r.batch, r.workers, !!r.pool)
    : "");
  const b = r.benchmark;
  const precision = precisionPanel(v?.benchmark);
  $("speed").innerHTML = total
    ? `<div class="${b || precision ? "twocol" : ""}"><section class="panel">
 <div class="section"><h2>Training time</h2><small>${sec(total)}</small></div>
 <div class="bar"><b class="blue" style="width:${(100 * collect) / total}%"></b><b class="green" style="width:${(100 * learn) / total}%"></b></div>
 <div class="flex"><span><i class="blue"></i> ${help("collect","Match collection")}</span><span>${sec(collect)} · ${pct(collect / total)}</span></div>
 <div class="flex mt-2"><span><i class="green"></i> ${help("learn","Learning")}</span><span>${sec(learn)} · ${pct(learn / total)}</span></div>
 <p class="mt-3">The CPU simulates full Arena games. The learner updates the network after each full batch.</p>${batchTiming}${inferenceSummary(latest)}</section>
 ${
   b
     ? `<section class="panel"><div class="section"><h2>CUDA benchmark</h2>${pill(b.speedup.toFixed(2) + "× faster")}</div>
 <p class="mt-2">Median of ${b.repeats} runs on the same ${fmt(b.decisions)} decisions</p>
 <div class="flex mt-3"><span>Streaming</span><span>${sec(b.median_s.streaming)}</span></div>${bar(100, "accent")}
 <div class="flex mt-2"><span>Packed batches</span><span>${sec(b.median_s.packed)}</span></div>${bar(100 / b.speedup, "green")}</section>`
     : precision
 }</div>${simulatorPanel(v?.simulator)}${offlinePanel(v)}`
    : simulatorPanel(v?.simulator);
  $("history").innerHTML = h.length
    ? diagnostics(h.filter(x=>x.stage === "ppo").slice(-1)[0],v) + `<section class="panel"><div class="section"><h2>Checkpoints</h2><small>Newest first</small></div>
      <p>One row per update. Entropy uses nats. Select an underlined heading to see how it is measured.</p>` +
      table(
        ["Version", "Stage", "Games", ...(paired ? ["Trajectories"] : []), ...(iceSeries ? [winsTitle] : []), "Decisions", selfplay ? "Self-play score" : v ? "Win rate" : "Score", v ? "Loss" : "Value loss", "Entropy", "Collect", "Learn"],
        [...h]
          .reverse()
          .map((x) => [
            `<code>${version(x.version)}</code>`,
            esc(x.stage.toUpperCase()),
            x.episodes,
            ...(paired ? [fmt(x.trajectories)] : []),
            ...(iceSeries ? [x.ice_games ? `${x.ice_wins} / ${x.ice_games}` : "—"] : []),
            fmt(x.steps),
            pct(x.train_score),
            x.value_loss?.toFixed(4) ?? "—",
            x.entropy?.toFixed(3) ?? "—",
            sec(x.collect_s),
            sec(x.learn_s),
          ]),
      ) +
      "</section>"
    : "";
}
function transferResults() {
  const ev = data.transfer;
  if (!ev) return "";
  const s = ev.summary,
    all = s.overall,
    primary = s.by_split.primary,
    test = s.by_split.transfer;
  const row = (label, x) => [
    label,
    x.verified + " / " + x.scheduled,
    x.wins,
    x.draws,
    x.losses,
    pct(x.win_rate),
  ];
  return `<section class="panel"><div class="section"><h2>Generalization · ${esc(ev.model)}</h2>
 ${pill(all.verified + " / " + all.scheduled + " verified", all.verified === all.scheduled ? "green" : "blue")}</div>
 <p>Brutal opponents only. The transfer set uses France, Libya and Yuri. Its three new maps and alternate Ice starts are excluded from training.</p>
 ${bar((all.verified * 100) / all.scheduled, "accent")}
 ${table(["Test", "Verified", "Wins", "Draws", "Losses", "Win rate"], [row("Familiar maps · new seeds", primary), row("Transfer", test)])}
 <details class="mt-3"><summary class="accent">Results by map</summary>${table(
   ["Map", "Verified", "Wins", "Draws", "Losses", "Win rate"],
   Object.entries(s.by_map).sort(([a],[b]) => Number(b.startsWith("ice")) - Number(a.startsWith("ice"))).map(([k, v]) => row(rooms[k], v)),
 )}</details>
 </section>`;
}
function evaluation() {
  const ev = data.evaluation;
  const prefix = (hasWideRun() ? '<div class="objective"><b>Legacy evaluations</b><span>Ice 8M training results are shown separately on the Training tab.</span></div>' : "") + comparison(data.v2) +
    (data.v2 && data.campaign ? '<h2 class="mb-3">Original campaign and pilot</h2>' : "") +
    objective(true) + transferResults();
  if (!ev) {
    $("evaluation").innerHTML = prefix || "No qualification run yet.";
    return;
  }
  const s = ev.summary,
    n = s.primary;
  const cards = Object.entries(s.by_opponent)
    .map(
      ([enemy, g]) => `<div class="col"><article class="card metric h-100">
 <div class="label">${opponents[enemy]}</div><div class="value">${pct(g.score)}</div>
 <div class="bar">${[
   ["wins", "green"],
   ["draws", "gold"],
   ["losses", "red"],
 ]
   .map(([k, c]) => `<b class="${c}" style="width:${(g[k] * 100) / g.scheduled}%"></b>`)
   .join("")}</div>
 <small>${g.wins} wins · ${g.draws} draws · ${g.losses} losses</small></article></div>`,
    )
    .join("");
  const maps = Object.entries(mapNames).map(([m, label]) => [
    label,
    ...Object.keys(opponents).map((e) => {
      const games = ev.records.filter((r) => r.map === m && r.enemy === e);
      return [1, 0.5, 0].map((score) => games.filter((r) => r.score === score).length).join(" / ");
    }),
  ]);
  const expanded = Boolean($("evaluation").querySelector("details[open]"));
  $("evaluation").innerHTML =
    prefix +
    `<section class="panel"><div class="section"><h2>${esc(ev.model)}</h2>
 ${s.target_met === null ? pill("Incomplete", "blue") : s.target_met ? pill("Target met") : pill("Below target", "gold")}</div>
 <div class="flex mt-3"><span>${n.verified} / ${n.scheduled} replay-verified games</span><span>${n.faults} faults</span></div>
 ${bar((100 * n.verified) / n.scheduled, "accent")}
 <p class="mt-3">The frozen Iraq player needs over 50% wins against each Brutal opponent and over 50% score against the script. A draw earns half a point.</p></section>
 <section class="row row-cols-2 row-cols-lg-4 g-3 mb-3">${cards}</section>
 <section class="panel"><div class="section"><h2>Results by map</h2><small>Wins / draws / losses</small></div>
 ${table(["Map", ...Object.values(opponents)], maps)}
 <p class="mt-3">Each opponent played both starts per seed. Hail Mary was held out for this pilot only. Native Brutal has a 25% mining bonus.</p></section>`;
  if (expanded && $("evaluation").querySelector("details")) $("evaluation").querySelector("details").open = true;
}
const techNames = {
  NATECH: "Battle Lab", NANRCT: "Nuclear Reactor", NAIRON: "Iron Curtain",
  NAMISL: "Nuclear Silo", NAINDP: "Industrial Plant", APOC: "Apocalypse Tank",
  ZEP: "Kirov Airship",
  V3: "V3 Launcher", DESO: "Desolator", TESLA: "Tesla Coil", NARADR: "Radar Tower",
  CAOILD: "Oil Derrick", NAPOWR: "Tesla Reactor", NAWEAP: "War Factory",
};
const techFilter = document.createElement("select");
techFilter.id = "tech";
techFilter.setAttribute("aria-label", "Filter by own building or unit");
techFilter.add(new Option("All tech", ""));
for (const [code, label] of Object.entries(techNames)) {
  techFilter.add(new Option(code === "APOC" ? "Apocalypse Tank (APOC)" : label, code));
}
$("result").after(techFilter);
const techNote = document.createElement("p");
techNote.className = "blue mt-3";
techNote.textContent = "Tech highlights show our recorded buildings and units. Training games, experiments, surrender trials and exhibitions are excluded from qualification.";
$("list").before(techNote);
function techLabels(row) {
  if (!row.tech?.length) return "—";
  const show = row.tech.filter(code => code in techNames &&
    (code === techFilter.value || !["NAPOWR", "NAWEAP", "NARADR"].includes(code)));
  if (!show.length) show.push(row.tech.includes("NARADR") ? "NARADR" : row.tech.slice(-1)[0]);
  const labels = show.map(code => {
    const color = code === techFilter.value ? "green" : ["APOC", "ZEP", "V3", "DESO"].includes(code) ? "blue" : "accent";
    return `<span class="pill py-1 px-2 ${color}" title="${esc(code)}">${esc(techNames[code])}</span>`;
  });
  return `<div class="d-flex flex-wrap gap-1" style="width:17rem">${labels.join("")}</div>`;
}
function tacticalLabels(row) {
  const events = row.micro_events;
  if (!events) return "—";
  if (!events.records) return '<span class="muted">None logged</span>';
  const labels = Object.entries(microLabels).filter(([key]) => events[key]).map(([key,label]) =>
    `<span class="pill py-1 px-2 ${key === "infested" ? "gold" : "blue"}">${help(key,label)} ${fmt(events[key])}</span>`);
  return `<div class="d-flex flex-wrap gap-1" style="width:17rem">${labels.join("")}</div>`;
}
const replayClock = new Intl.DateTimeFormat(undefined, {
  month: "short", day: "numeric", year: "numeric", hour: "2-digit",
  minute: "2-digit", second: "2-digit", hourCycle: "h23",
});
function replayStamp(row) {
  const t = row.recorded_at;
  return Number.isFinite(t) && t > 0 && t < 8640000000000 ? t : 0;
}
function replayTime(row) {
  const t = replayStamp(row);
  if (!t) return '<span class="muted">Time unavailable</span>';
  const date = new Date(1000 * t);
  return `<time datetime="${date.toISOString()}">${esc(replayClock.format(date))}</time>`;
}
function replayAge() {
  const age = $("replay-age");
  if (!age) return;
  const seconds = Math.floor(Date.now() / 1000 - Number(age.dataset.at));
  age.textContent = seconds < -60 ? "Check local clock" : seconds < 10 ? "Just now" :
    seconds < 60 ? seconds + "s ago" : seconds < 3600 ? Math.floor(seconds / 60) + " min ago" :
    seconds < 86400 ? Math.floor(seconds / 3600) + "h " + Math.floor(seconds % 3600 / 60) + "m ago" :
    Math.floor(seconds / 86400) + "d ago";
}
const squadLabels = {"squad-base":"Baseline","squad-combined":"Combined","squad-formation":"Formation","squad-guard":"Contact guard","squad-column":"Building assault"};
const pilotPanels = {economy:"Economy · Ice", capacity:"Model size · Ice", decision:"Decision control · Ice"};
function pilotTitle(r) {
  if (r.panel === "decision") return ({base:"Original controller",control:"New controller",gae95:"PPO · λ 0.95",gae98:"PPO · λ 0.98",student:"Third miner · Imitation"})[r.mode];
  if (r.panel === "capacity") return "PPO · GRU " + fmt(r.width);
  return "Economy · " + ({base:"Baseline",expert:"Budget expert",student:"Imitation student"})[r.mode];
}
function replayLabel(r) {
  if (r.source === "gem-play") return (r.map_player ?
    (r.prior_survey ? "Map memory · " : "First exploration · ") : "Gem scouting · ") +
    (r.map_trained ? "Map PPO " : "") + version(r.version) +
    "<br><small>" + fmt(r.gem_pickups) + " observed gem bales</small>";
  if (r.source === "pilot-trials") {
    if (r.panel === "decision") {
      const [,id,stage] = r.event.split("-");
      return esc(pilotTitle(r)) + " · Ice 8M<br><small>" +
        ({collect:"Sampled collection", teacher:"Imitation test", focus:"Opening only", screen:"Greedy evaluation"})[stage] +
        " · Trial " + esc(id.slice(0,6)) + "</small>";
    }
    const method = r.panel === "capacity" ? "Greedy" : r.guarded ? "Miner guard" : "Standard";
    return esc(pilotTitle(r)) + " · " + fmt(r.params) + " parameters" +
      '<br><small>' + method + " · Trial " + esc(r.event.split("-").slice(-1)[0].slice(0,6)) + "</small>";
  }
  if (r.source === "squad-guard") return `Squad diagnostic · ${esc(squadLabels[r.role] || r.mode)} · ${esc(r.event.slice(0, 6))}`;
  if (r.source === "league") return "League · " + esc(r.role.slice(7)) + " · " + esc(r.id.split("_")[0]);
  if (r.source === "field-trials") return `A/B · ${esc(r.role)} · ${esc(r.panel)} ${fmt(r.event)}`;
  if (r.source === "ice-team") return "Exhibition · 1v7";
  if (r.source === "squad-trials") return "Experiment · " + esc(r.id.slice(0, 5));
  if (r.source === "short-game") return "Surrender · frame " + fmt(r.sale_frame);
  if (r.source === "ice-v2") return "V2 · " + esc(r.role) + (r.round != null ? " · " + version(r.round) : "");
  if (r.source !== "training" && Object.prototype.hasOwnProperty.call(trainingLabels,r.source)) return trainingLabels[r.source] + " · player " + version(r.version) + " · round " + version(r.round);
  if (r.source === "training" || r.source === "highlight") return (hasWideRun() ? "Legacy training" : "Training") + " · player " + version(r.version) +
    (r.round ? " · round " + version(r.round) : "");
  if (r.version) return "Iraq " + version(r.version);
  return r.source === "transfer" ? "General" : "Pilot";
}
const watchButton = r => r.source === "gem-play"
  ? `<div class="replay-commands"><button class="command" data-source="gem-play" data-id="${esc(r.id)}">▶ Watch</button></div>`
  : Object.prototype.hasOwnProperty.call(trainingLabels,r.source) && !r.verified
  ? `<div class="replay-commands"><button class="command" data-source="${esc(r.source)}" data-verify="1" data-id="${esc(r.id)}">Verify &amp; watch</button></div>`
  : `<div class="replay-commands">
  <a class="command forces" href="#guide" data-forces="${esc(r.id)}" data-origin="${esc(r.source)}"
     data-caption="${esc(rooms[r.map] || r.map)} · ${esc(rivals[r.enemy] || r.enemy)} · SEED ${esc(r.seed)}"
     aria-controls="guide" title="Unit types, observed peaks and production orders">Units</a>
  <button class="command" data-source="${esc(r.source)}" data-id="${esc(r.id)}">▶ Watch</button></div>`;
function latestReplay(r, filters) {
  const item = $("latest-replay");
  item.hidden = !r;
  if (!r || !replayStamp(r)) {
    item.textContent = r ? "Recording times unavailable for this selection." : "";
    return;
  }
  item.innerHTML = `<div class="latest-info">
    <div class="latest-label">${fieldMode ? "Latest A/B trial" : roundMode ? "Latest training match" : filters ? "Latest matching replay" : "Latest verified replay"}</div>
    <div class="latest-map">${esc(rooms[r.map] || r.map)} · ${esc(rivals[r.enemy] || r.enemy)} · ${outcome(r)}</div>
    <small>${replayLabel(r)} · Seed ${esc(r.seed)}${r.waypoint != null ? " · WP " + esc(r.waypoint) : ""}</small>
  </div><div class="latest-time">${replayTime(r)}
    <small>Local time · <span id="replay-age" data-at="${r.recorded_at}"></span></small>
  </div>${watchButton(r)}`;
  replayAge();
}
let fieldMode = false, fieldRows = null, fieldLoading = false, fieldError = false;
let roundMode = false, roundPage = null, roundRequest = null, roundError = false, pendingWatch = null;
// Training views have their own selection, independent of the dashboard picker.
const collection = document.createElement("select");
collection.id = "training-source";
collection.className = "form-select w-auto";
collection.setAttribute("aria-label","Training run for replays");
collection.add(new Option("Ice 8M", "training-8m"));
collection.add(new Option("Legacy campaign", "training"));
collection.hidden = true;
$("round-controls").prepend(collection);
const savedRounds = new Map();
let roundSource = "training", pickedCollection = false;
function setRoundSource(source) {
  collection.value = source;
  if (roundSource === source) return;
  const select = $("training-round");
  savedRounds.set(roundSource, {number:select.value, options:Array.from(select.options)});
  const saved = savedRounds.get(source);
  select.replaceChildren(...(saved?.options || [new Option("Follow latest","0")]));
  select.value = saved?.number || "0";
  delete select.dataset.versions;
  roundSource = source;
  roundPage = roundRequest = null;
  roundError = false;
  if (roundMode) for (const id of filterIds) {
    const el = $(id);
    if (["role", "map", "enemy"].includes(id)) el.replaceChildren(el.options[0]);
    delete el.dataset.restore;
    el.value = "";
  }
}
collection.addEventListener("change", () => {
  pickedCollection = true;
  setRoundSource(collection.value);
  replays(true);
  refreshRounds();
});
const filterIds = ["role", "map", "enemy", "result", "tech", "field-panel"];
const remembered = [{}, {}, {}];
function replayScope(trials, training = false) {
  if ((trials === fieldMode && training === roundMode) || !data) return;
  for (const id of filterIds) remembered[roundMode ? 2 : +fieldMode][id] = $(id).value;
  fieldMode = trials;
  roundMode = training;
  $("regular-games").setAttribute("aria-pressed", String(!trials && !training));
  $("training-games").setAttribute("aria-pressed", String(training));
  $("field-games").setAttribute("aria-pressed", String(trials));
  $("round-controls").hidden = $("round-note").hidden = !training;
  $("archive-note").hidden = training || trials;
  $("title").textContent = training ? "Training replays" : headings.replays;
  $("field-panel").hidden = $("field-note").hidden = !trials;
  $("field-message").hidden = true;
  $("role").setAttribute("aria-label", trials ? "Filter by variant" : "Filter by player");
  // Do not let the previous collection's opponent or role hide the next one.
  for (const id of filterIds) {
    const el = $(id);
    if (["role", "map", "enemy"].includes(id)) {
      el.replaceChildren(new Option(id === "role" && trials ? "All variants" :
        ({role:"All players", map:"All maps", enemy:"All opponents"})[id], ""));
      el.dataset.restore = remembered[training ? 2 : +trials][id] || "";
    } else el.value = remembered[training ? 2 : +trials][id] || "";
  }
  replays(true);
  if (trials) refreshTrials();
  if (training) refreshRounds();
}
async function refreshRounds() {
  if (!roundMode || !$("replays").classList.contains("active")) return;
  const select = $("training-round");
  const number = select.value;
  const source = roundSource;
  if (roundRequest?.number === number && roundRequest.source === source) return;
  const request = { number, source };
  roundRequest = request;
  try {
    const folder = Object.keys(trainingSources).find(name => trainingSources[name] === source);
    const prefix = folder ? folder + "/" : "";
    const res = await fetch("/api/training-replays/" + prefix + number, {cache:"no-store", signal:timeoutSignal(12000)});
    if (!res.ok) throw new Error("Missing training round");
    const page = await res.json();
    if (request !== roundRequest || select.value !== number) return;
    if (!Array.isArray(page.rows) || page.rows.some(r => r.source !== source) || !Array.isArray(page.versions) ||
        (number !== "0" && page.round !== Number(number))) throw new Error("Invalid training round");
    const key = page.versions.join("/");
    if (select.dataset.versions !== key) {
      select.replaceChildren(new Option("Follow latest" + (page.latest ? " · " + version(page.latest) : ""), "0"),
        ...page.versions.map(n => new Option(version(n), String(n))));
      select.dataset.versions = key;
      select.value = number;
    }
    roundPage = page;
    roundError = false;
  } catch {
    if (request === roundRequest) roundError = true;
  } finally {
    if (request === roundRequest) {
      roundRequest = null;
      if (roundMode) replays();
    }
  }
}
$("training-round").addEventListener("change", () => {
  roundPage = null;
  roundError = false;
  replays(true);
  refreshRounds();
});
async function refreshTrials() {
  if (!fieldMode || fieldLoading || !$("replays").classList.contains("active")) return;
  fieldLoading = true;
  try {
    const res = await fetch("/api/field-replays", {cache:"no-store", signal:timeoutSignal(20000)});
    if (!res.ok) throw new Error("No trial index");
    const rows = await res.json();
    if (!Array.isArray(rows)) throw new Error("Invalid trial index");
    const panels = $("field-panel");
    for (const [id, name] of Object.entries(pilotPanels)) {
      if (rows.some(r => r.panel === id) && !Array.from(panels.options).some(o => o.value === id))
        panels.add(new Option(name, id));
    }
    fieldRows = rows;
    fieldError = false;
  } catch {
    fieldError = true;
  } finally {
    fieldLoading = false;
    if (fieldMode) replays();
  }
}
$("regular-games").addEventListener("click", () => replayScope(false));
$("training-games").addEventListener("click", () => replayScope(false, true));
$("field-games").addEventListener("click", () => replayScope(true));
function replays(force = false) {
  const note = $("frame-limit-note");
  note.hidden = !data.frame_limit;
  if (!note.hidden) {
    const text = `New campaign games draw at ${fmt(data.frame_limit)} frames.` +
      (data.legacy_limit ? ` Past ${fmt(data.legacy_limit)}-frame games keep their original results.` : "");
    if (note.textContent !== text) note.textContent = text;
  }
  const rows = (roundMode ? (roundPage?.rows || []) : fieldMode ? (fieldRows || []) : [
    ...(data.surrenders || []),
    ...(data.exhibitions || []),
    ...(data.experiments || []),
    ...(data.league || []),
    ...(data.v2?.replays || []),
    ...(data.campaign?.replays || []),
    ...(data.transfer?.records || []).map((r) => ({ ...r, source: "transfer" })),
    ...(data.evaluation?.records || []).map((r) => ({ ...r, source: "qualification" })),
  ]).filter(r => r.playable !== false).sort((a,b) => replayStamp(b) - replayStamp(a));
  if (roundMode) {
    const n = roundPage?.round;
    const text = roundError ? "Round refresh failed. Retrying automatically." : !roundPage ? "Checking recordings…" :
      !n ? "No completed rounds yet." : `Player ${version(n-1)} trained ${version(n)} · ${rows.filter(r => r.verified).length} of ${rows.length} verified` +
      (roundPage.missing ? ` · ${roundPage.missing} unavailable` : "") +
      (isSelfplay(roundSource) ? " · Self-play only · Results from learner’s seat" : "");
    if ($("round-info").textContent !== text) $("round-info").textContent = text;
  }
  $("field-message").hidden = !fieldMode || (!!fieldRows && !fieldError);
  $("field-message").textContent = fieldError ? "Trial refresh failed. Retrying automatically." : "Checking trial recordings…";
  for (const [key, names] of [["role", {exhibition: "Exhibition · 1v7", experiment:"Experiment", surrender:"Surrender", training:"Training win",
    "league-train":"League · training", "league-parent":"League · parent", "league-candidate":"League · candidate"}], ["map", rooms], ["enemy", rivals]]) {
    const el = $(key);
    const existing = new Set(Array.from(el.options, option => option.value));
    for (const value of new Set(rows.map(r => r[key]))) {
      if (!value || existing.has(value)) continue;
      const pilot = key === "role" && rows.find(r => r.source === "pilot-trials" && r.role === value);
      const label = pilot ? pilotTitle(pilot) : key === "role" && squadLabels[value] ? "Squad · " + squadLabels[value] : names[value] || value;
      el.add(new Option(label, value));
    }
    if (el.dataset.restore && (!fieldMode || fieldRows) && (!roundMode || roundPage)) {
      el.value = el.dataset.restore;
      if (el.selectedIndex < 0) el.selectedIndex = 0;
      delete el.dataset.restore;
    }
  }
  const hasTech = rows.some(r => r.tech?.length);
  const hasMicro = roundMode && roundSource === "training-rapid";
  const pairedStyles = roundMode && ["training-pairs","training-map","training-remote","training-remote36","training-remote46","training-remote47","training-tactics"].includes(roundSource);
  techFilter.hidden = !hasTech;
  if (!hasTech) techFilter.value = "";
  techNote.hidden = fieldMode || !hasTech;
  $("role").hidden = !rows.some(r => r.role);
  if ($("role").hidden) $("role").value = "";
  const key = [fieldMode, roundMode, roundSource, roundPage?.round, pendingWatch, !!fieldRows, $("field-panel").value,
    data.campaign?.current?.version ?? data.campaign?.last?.version, $("map").value, $("enemy").value,
    $("result").value, $("role").value, techFilter.value, ...rows.map(r =>
      [r.source, r.id, r.recorded_at, r.score, r.frame_limit, r.verified, r.role, r.sale_frame, r.tech, r.style, r.enemy_style, r.mirror,
        r.micro_events && Object.values(r.micro_events)].join("/"))].join("|");
  if (!force && key === watchKey) return replayAge();
  watchKey = key;
  const filtered = rows.filter((r) => (!fieldMode || !$("field-panel").value || r.panel === $("field-panel").value) &&
    (!techFilter.value || r.tech?.includes(techFilter.value)) &&
    ["map", "enemy", "result", "role"].every(
      (k) => !$(k).value || $(k).value === String(r[k === "result" ? "score" : k]),
    ),
  );
  $("num").textContent = filtered.length + " of " + rows.length + " games";
  latestReplay(filtered[0], ["map", "enemy", "result", "role", "tech"].some(k => $(k).value));
  if ((fieldMode && !fieldRows) || (roundMode && !roundPage)) { $("list").replaceChildren(); return; }
  const pairKey = r => [r.source, r.panel, r.event, r.seed, r.swap, r.map, r.enemy].join("/");
  const isBase = r => r.role === "baseline" || (r.source === "squad-guard" && r.mode === "base") ||
    (r.source === "pilot-trials" && (["base","w256"].includes(r.mode) ||
      (r.panel === "decision" && /-(teacher|focus)$/.test(r.event) && r.mode === "control")));
  const baselines = new Map(fieldMode ? rows.filter(isBase).map(r => [pairKey(r),r]) : []);
  const controls = new Map(fieldMode ? rows.filter(r => r.panel === "decision" && r.mode === "control").map(r => [pairKey(r),r]) : []);
  function paired(r) {
    const trained = r.panel === "decision" && r.mode.startsWith("gae");
    const base = (trained ? controls : baselines).get(pairKey(r));
    const name = trained ? "Before PPO" : r.panel === "capacity" ? "GRU 256" :
      r.panel === "decision" && /-(teacher|focus)$/.test(r.event) ? "Before imitation" : "Baseline";
    if (isBase(r)) return name;
    return base ? `${outcome(base)} · <button class="command" data-source="${esc(base.source)}" data-id="${esc(base.id)}">▶ ${name}</button>` : "—";
  }
  $("list").innerHTML = filtered.length
    ? table(
        ["Recorded · local", "Map", "Opponent", "Run", ...(hasTech ? ["Tech highlights"] : []),
          ...(pairedStyles ? ["Learner vs opponent","Trajectories"] : []),
          ...(hasMicro ? ["Tactical responses"] : []), "Start", "Result", "Frames", "Seed", ...(fieldMode ? ["Paired baseline"] : []), "Replay"],
        filtered.map((r) => [
          replayTime(r),
          esc(rooms[r.map] || r.map),
          esc(rivals[r.enemy] || r.enemy),
          replayLabel(r),
          ...(hasTech ? [techLabels(r)] : []),
          ...(pairedStyles ? [matchupStyles(r),r.mirror ? "2 · Both seats" : "1 · Learner"] : []),
          ...(hasMicro ? [tacticalLabels(r)] : []),
          r.waypoint != null ? "WP " + esc(r.waypoint) : r.swap ? "2" : "1",
          outcome(r),
          fmt(r.frames_played),
          esc(r.seed),
          ...(fieldMode ? [paired(r)] : []),
          watchButton(r),
        ]),
      )
    : '<p class="my-4">No matches for this selection.</p>';
  if (pendingWatch) for (const btn of $("replays").querySelectorAll("button[data-source]")) btn.disabled = true;
}
let toastTimer;
$("replays").addEventListener("click", async (e) => {
  const key = e.target.dataset.id;
  const source = e.target.dataset.source;
  if (source === "league") {
    if (!/^[a-z0-9-]{1,48}_(train|parent|candidate)-[0-9]{2}$/.test(key)) return;
  } else if (Object.prototype.hasOwnProperty.call(trainingLabels,source)) {
    if (!/^[0-9]{4}-[0-9]{2}-[a-f0-9]{6}$/.test(key)) return;
  } else if (source === "field-trials") {
    if (!/^(practice|screen|confirm)-(0|[1-9][0-9]?)-[a-z0-9-]{1,32}_83[012][0-9]{6}-[01]$/.test(key)) return;
  } else if (source === "squad-guard") {
    if (!/^[a-f0-9]{10}_[1-9][0-9]{5,8}_(base|formation|guard|combined|column)$/.test(key)) return;
  } else if (source === "pilot-trials") {
    if (!/^(economy-[a-f0-9]{10}_[1-9][0-9]{8}_(base|expert|student)|capacity-[a-f0-9]{10}-[a-f0-9]{10}_[1-9][0-9]{8}_w(256|512|768|1536)|decision-[a-f0-9]{10}-((collect|screen)_[1-9][0-9]{8}_(base|control|gae95|gae98)|(teacher|focus)_[1-9][0-9]{8}_(control|student)))$/.test(key)) return;
  } else if (source === "ice-team") {
    if (!/^ice7-[0-7]-[0-9]{9}-[a-f0-9]{8}$/.test(key)) return;
  } else if (source === "short-game") {
    if (!/^[0-9a-f]{10}-[0-9]{6}$/.test(key)) return;
  } else if (source === "squad-trials") {
    if (!/^[0-9a-f]{10}-[0-9]{8}$/.test(key)) return;
  } else if (source === "gem-play") {
    if (!/^v[0-9]{4}-[1-9][0-9]{0,9}-[a-f0-9]{8}$/.test(key)) return;
  } else if (source === "ice-v2") {
    if (!/^[A-Za-z0-9_-]{1,100}$/.test(key)) return;
  } else if (!/^\d+-[01]$/.test(key) || !["transfer", "qualification", "development", "challenge", "highlight"].includes(source)) return;
  if (pendingWatch) return;
  if (e.target.dataset.verify) {
    pendingWatch = source + "/" + key;
    $("round-status").textContent = "Verifying " + trainingLabels[source] + " " + key.split("-")[0] + " · match " +
      (Number(key.split("-")[1])+1) + " in VERA. The viewer will open after the check.";
    $("round-status").hidden = false;
    replays(true);
  }
  try {
    const result = await fetch("/watch/" + source + "/" + key, {
      method: "POST",
      headers: { "X-SuperAI": "watch" },
    });
    $("toast").textContent = result.ok
      ? "Opening VERA viewer…"
      : result.status === 409
        ? "Close the running viewer before starting another replay."
        : "Unable to open this replay. Check the viewer build and game files.";
  } catch {
    $("toast").textContent = "Monitor unavailable. Run Monitor.cmd to reconnect.";
  } finally {
    if (pendingWatch) {
      pendingWatch = null;
      $("round-status").hidden = true;
      replays(true);
      refreshRounds();
    }
  }
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").hidden = true), 5000);
});
let changingPause = false, pauseError = null;
function trainingControl() {
  const c = active?.control, button = $("pause-training");
  $("training-control").hidden = !c && !active?.wide && active?.name !== "campaign";
  const state = c?.state || "inactive";
  const [label, note] = {
    inactive: ["Pause training", active && !("control" in active) ?
      "Restart the monitor to enable training controls." : "No active trainer for this run."],
    running: ["Pause training", c?.legacy ? "Saves and exits after this round. Restart from CMD to resume." :
      active?.phase === "calibrating" ? "Pauses when calibration finishes." : "Pauses after the next checkpoint."],
    pending: ["Cancel pause", active?.phase === "calibrating" ? "Waiting for calibration to finish." :
      "Pause requested. Finishing the current round."],
    paused: ["Resume training", "Checkpoint saved. The session timer is still running."],
    resuming: ["Resuming?", "Preparing the next round."],
    stopping: ["Stopping?", "The trainer will exit at the next safe point."],
  }[state];
  button.dataset.state = state;
  button.disabled = changingPause || !["running", "pending", "paused"].includes(state);
  $("pause-label").textContent = changingPause ? "Sending?" : label;
  $("pause-note").textContent = pauseError && pauseError.id === c?.id ? pauseError.text : note;
}
$("pause-training").addEventListener("click", async () => {
  const c = active?.control;
  if (!c || changingPause || $("pause-training").disabled) return;
  const action = c.state === "running" ? "pause" : "resume";
  changingPause = true;
  pauseError = null;
  userRun = true;
  trainingControl();
  try {
    const response = await fetch(`/api/training/${c.source}/${c.id}/${action}`, {
      method: "POST", headers: { "X-SuperAI": "training" }, signal: timeoutSignal(10000)
    });
    if (!response.ok) throw new Error();
    c.state = action === "pause" ? (c.legacy ? "stopping" : "pending") : "resuming";
  } catch {
    pauseError = {id:c.id, text:"Could not confirm the request. Refresh to check the trainer."};
  } finally {
    changingPause = false;
    trainingControl();
    await refresh();
  }
});
function render() {
  const scrolls = ["workers","history","evaluation"].map(id=>
    [id, Array.from($(id).querySelectorAll(".scroll"), e => e.scrollLeft)]);
  const runs = [...data.runs];
  collection.hidden = !hasWideRun();
  for (const [name, source] of Object.entries(trainingSources)) {
    if (runs.some(r => r.wide && r.name === name) && !Array.from(collection.options).some(o => o.value === source))
      collection.add(new Option(trainingLabels[source], source), 0);
  }
  const latestWide = runs.find(r => r.wide);
  if (!hasWideRun() || !pickedCollection) setRoundSource(trainingSources[latestWide?.name] || "training");
  if (data.v2) {
    if (data.v2.phase === "retained" || hasWideRun()) runs.push(iceRun(data.v2));
    else runs.unshift(iceRun(data.v2));
  }
  const requested = userRun ? $("run").value : null;
  active = runs.find((x) => x.name === requested) || runs.find(r => r.wide) || runs[0];
  const names = runs.map((r) => r.name + (r.wide ? "-wide" : "")).join("|");
  if ($("run").dataset.key !== names) {
    $("run").replaceChildren(...runs.map(r => new Option(r.wide ? wideName(r) :
      r.name === "campaign" && hasWideRun() ? "Legacy campaign" : r.name, r.name)));
    $("run").dataset.key = names;
  }
  if (active) {
    $("run").value = active.name;
    training();
  } else {
    $("status").textContent = "Start a local run under superai/runs to track its progress.";
    hardware(data.hardware);
  }
  trainingControl();
  refreshElo();
  gpuResearch(data.gpu_research);
  evaluation();
  for (const [id, offsets] of scrolls) $(id).querySelectorAll(".scroll").forEach((e,i) => {
    if (offsets[i]) e.scrollLeft = offsets[i];
  });
  replays();
  if (fieldMode) refreshTrials();
  if (roundMode) refreshRounds();
}
async function refresh() {
  if (loading) return;
  loading = true;
  try {
    const res = await fetch("/api/status", { cache: "no-store", signal: timeoutSignal(data ? 8000 : 20000) });
    if (!res.ok) throw new Error("Monitor returned " + res.status);
    data = await res.json();
    render();
    $("timestamp").textContent =
      "Updated " + new Date(data.time * 1000).toLocaleTimeString() + "  ·  refreshes every 3 s";
    $("banner").hidden = true;
    $("connection").textContent = "Connected";
    $("connection").parentNode.classList.remove("offline");
  } catch (error) {
    console.error(error);
    $("connection").textContent = "Offline";
    $("freshness").replaceChildren();
    recent = [];
    $("connection").parentNode.classList.add("offline");
    $("banner").textContent = "Cannot refresh data. " + error.message + " ";
    const link = document.createElement("a");
    link.href = "/live";
    link.textContent = "Open the direct training view";
    $("banner").appendChild(link);
    $("banner").hidden = false;
  } finally {
    loading = false;
  }
}
document.querySelectorAll("nav a").forEach((a) =>
  a.addEventListener("shown.bs.tab", () => {
    const name = a.hash.slice(1);
    $("title").textContent = name === "replays" && roundMode ? "Training replays" : headings[name];
    $("picker").hidden = name !== "training";
    history.replaceState(null, "", a.hash);
    if (name === "replays" && fieldMode) refreshTrials();
    if (name === "replays" && roundMode) refreshRounds();
    if (name === "training") {
      refreshElo();
      chart?.resize();
      usage?.resize();
    }
  }),
);
const initial = [...document.querySelectorAll("nav a")].find((a) => a.hash === location.hash);
if (initial) bootstrap.Tab.getOrCreateInstance(initial).show();
document.querySelectorAll("[data-key]").forEach((btn) =>
  btn.addEventListener("click", () => {
    metric = btn.dataset.key;
    document.querySelectorAll("[data-key]").forEach((x) => x.classList.toggle("selected", x === btn));
    if (active) plot(active.history);
  }),
);
for (const id of filterIds) {
  $(id).classList.add("form-select");
  $(id).addEventListener("change", () => replays(true));
}
$("run").addEventListener("change", () => {
  userRun = true;
  pauseError = null;
  render();
});
$("refresh").addEventListener("click", () => { elo.next = 0; refresh(); });
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refresh();
});
refresh();
setInterval(() => {
  if (!document.hidden) refresh();
}, 3000);
