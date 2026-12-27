"use strict";
// The same entries power the table headings, in-context help and searchable guide.
const Manual = (() => {
  const entries = {};
  function add(group, data) {
    for (const [key, [name, unit, text]] of Object.entries(data)) entries[key] = {group, name, unit, text};
  }
  add("Training", {
    run: ["Run", "training history", "Ice Paired Self-play 8M starts from Ice Self-play 8M v0003. Ice Self-play starts from Ice Rapid 8M v0003. Each run has its own history and checkpoint numbering. Replays has a separate selector."],
    trajectories: ["Trajectories", "training examples by seat", "A trajectory contains the observations and decisions of one player in a game. In paired self-play, matches against the current checkpoint supply two trajectories. Matches against frozen opponents supply only the learner’s trajectory. The learner’s result counts once per game."],
    selfplay: ["Self-play on Ice", "learner results", "Each verified game counts once from the learner’s seat. Current means both players use the same checkpoint. Earlier and Rapid identify frozen opponents. A draw earns half a point toward score and zero wins. These matches are separate from native Brutal evaluation."],
    version: ["Checkpoint / version", "saved model", "A label like v0045 identifies saved weights after a learning update. Each run numbers its own versions. A trial can use an earlier version with different scripted orders."],
    stage: ["Stage", "BC · PPO", "BC means behavior cloning, learning from demonstration orders. PPO means proximal policy optimization. It changes the probability of decisions using outcomes and feedback from simulated games."],
    active_entropy: ["Active entropy", "nats per policy decision", "For the campaign, multiply saved PPO entropy by all decisions and divide by the decisions eligible for policy updates. This removes the dilution from scripted openings. The available legal choices can still vary by position."],
    kl: ["Approximate KL", "nats", "An estimate of how much the policy’s probabilities moved from the ones used to collect these games. A small value suggests a small update. This measures change, independent of whether the new strategy is stronger."],
    clip: ["Clip fraction", "% of training weight", "Share of weighted decisions whose sampled action probability ratio fell outside 0.8 to 1.2 during PPO. PPO limits the incentive for large changes. A high fraction can signal an aggressive update."],
    pi: ["Policy loss", "weighted objective", "The part of the training loss that changes action probabilities. PPO encourages actions that did better than expected. Negative values are possible. Use held-out matches to check whether the changes help."],
    outcome: ["Outcome loss", "squared error", "Ice V2 has a separate prediction for the final match result. This is the weighted squared error of that prediction. It helps train the shared network even on decisions with only one legal order."],
    epoch: ["Epochs", "passes over a batch", "One epoch uses each game in a collected batch once. Reusing a batch saves simulation time. Too many passes can move the policy far from the probabilities that generated the games."],
    anchor: ["Anchor KL", "nats", "In Ice V2 this term estimates how far the current action distribution has moved from a frozen reference. A penalty on this difference helps keep the learned policy close to the demonstration player."],
    games: ["Training games", "games", "Completed games included in saved checkpoints, including demonstrations. Current jobs and separate qualification tests are excluded. Each chart point represents one checkpoint."],
    decisions: ["Strategy decisions", "observations", "The player records a strategic observation about every 128 game frames. One decision can influence several orders or none. The count includes scripted openings when present."],
    credit: ["Policy and scripted decisions", "observations per batch", "Policy choices can update the action probabilities. In recent campaign rounds scripted opening decisions train the outcome predictor and carry memory forward, without giving the model credit for choosing those orders."],
    train_score: ["Training score", "% of possible points", "A win earns one point, a draw earns half and a loss earns zero. Score is total points divided by games. The opponent mix can change each round. Use Evaluation to compare frozen players."],
    ice_rate: ["Ice wins", "wins / games", "The standard Ice campaign uses starts 0 and 6 against native Brutal. Opponents rotate through America, Britain, Iraq, Russia, Cuba and Yuri. Earlier rounds include Ice north when scheduled. Other maps and starts are reserved for evaluation in the new schedule. Draws never count as wins."],
    value_loss: ["Value loss", "squared return error", "The value network estimates the future reward. This metric averages its squared prediction errors with training weights. Lower error on comparable games means better predictions. A player can accurately predict a loss."],
    loss: ["Loss", "weighted objective", "Ice V2 combines action, value and outcome prediction losses, an entropy incentive and any penalty for moving away from the reference player. The result can be negative. Compare the same run and training stage."],
    entropy: ["Policy entropy", "nats per decision", "Entropy measures how widely the player distributes probability across legal choices. Higher values mean more uncertainty. In the campaign, scripted PPO decisions contribute zero to the saved average. The legal options and mix of scripted decisions can change, so use the same positions for comparisons."],
    effective: ["Decisions affecting orders", "% of opportunities", "For each control, count the times the chosen action influenced an issued order and divide by opportunities with several legal choices. Buildings selects construction, production picks units, timing controls attacks and squad targets directs groups."],
    rival: ["Opponent mix", "games · % of training", "Each share is that rival’s games divided by completed training games. Native Brutal is the built-in computer opponent. Practice opponents and scripted players use separate programs."],
  });
  add("Speed", {
    inference: ["Policy inference", "calls · seconds", "The player asks the network for a decision during a game. CUDA can process requests from several games in one batch. Setup prepares the model. Service measures elapsed time handling those batches, including transfers. Server CPU measures processor time on the inference thread. These times can overlap. The CPU advances the Arena simulation."],
    live: ["Live estimate", "recorded game frames / second", "The monitor compares successive observations from the same games over a short rolling window, sums their frame advances and divides by elapsed seconds. The window restarts with each batch. Buffered writes can cause spikes. New slots need two readings. During replay verification a worker can be busy while recorded frames stand still."],
    combined: ["Combined collection", "game frames / second", "Sum of game frames across all timed PPO batches divided by their total collection seconds. All workers count together. The number updates when a timed batch is saved. It includes replay checks and waiting for workers. Learning time is excluded."],
    fps: ["Latest timed round", "game frames / second", "The total frames from the last timed PPO batch divided by collection time for that batch. The FPS chart plots one such value per round. Worker count, game length and opponents affect it. Screen refresh rate is unrelated."],
    speed: ["Simulation speed", "game frames / second", "For older runs, divide all saved frames by recorded session time if complete, otherwise by collection plus learning time. The campaign’s Combined collection uses a different denominator."],
    frames: ["Frames", "simulation ticks", "A frame is one step of the game clock. Replay speed changes how fast you see these steps. Elapsed time measures wall time on this machine."],
    collect: ["Match collection", "seconds · % of total", "Wall time spent generating the batch and checking replays. Parallel games share this interval. The training time bar divides collection and learning by their sum, excluding separate tests."],
    learn: ["Learning", "seconds · % of total", "Time spent updating model parameters from each batch. CUDA updates arrive in short bursts between CPU matches. A packed batch groups several sequences together. Streaming processes them in smaller pieces."],
    slot: ["Worker slot", "batch position", "Slot numbers identify scheduled games. With 32 workers the campaign processes 42 games per update in waves. In progress counts games which have started without a result yet, including writeout and any verification. A worker may also be busy with another experiment. Finished rows remain visible until the next batch."],
    sample: ["Latest observation", "local time · game frame", "Each row uses the most recent complete record written by that player. The file can lag behind the live engine. The page polls about every three seconds while visible. A missing sample is shown as a dash."],
    cache: ["Terrain cache", "collection mode", "The optimized observer reuses terrain data to reduce the work of building player views. The Arena simulation rules and replay verification stay separate. A simulator A/B test times matched games per worker."],
    gpu_sim: ["GPU simulator research", "reduced skirmishes", "CUDA advances many small ground battles in parallel. Each has up to 16 objects per side, fixed buildings, simplified movement and one production queue. These experiments train tactical choices and cannot certify a win against Arena Brutal."],
    gpu_search: ["Tactic search", "points per game", "The GPU plays each tactic on identical training layouts. It chooses launch strength, target priority and production spending using visible armor, miners and technology. The table compares that frozen choice and a fixed teacher on separate layouts and opponent scripts. The total includes training and all three evaluation panels."],
    batch: ["Batch size", "parallel worlds", "Each row advances this many independent reduced battles through 16 decision steps. CPU and GPU times are medians in milliseconds. The faster column divides the slower time by the faster time. Device timings omit transfers."],
    pairs: ["Mirrored pairs", "two games per pair", "Each starting scenario is played from both seats. PPO is the learned player. Teacher is the scripted demonstration policy. W / D / L counts wins, draws and losses. Results sharing a start are related."],
    fit: ["Replay training", "games · epochs · decisions/s", "Fit games train each candidate. Held-out games measure its loss on unused examples. An epoch is one pass over the training set. Throughput counts decision examples processed across candidates each second."],
    paths: ["Replay profile", "seconds · searches", "The parser converts replay data for verification. Buffer reuse reduces allocations. Path batches measure time around groups of route searches and can overlap other work. Active frames only count frames with searches."],
  });
  add("Hardware", {
    gpu: ["GPU utilization", "% busy time", "The latest NVIDIA sample for the whole GPU, including other apps. Long CPU simulations can leave the GPU idle between model updates. A high percentage alone cannot tell you whether more games were completed."],
    vram: ["GPU memory", "GiB used / total", "Memory occupied on the graphics card, including applications and cached allocations. One GiB is 1,024 MiB. Allocation can remain high when the GPU is idle."],
    cpu: ["CPU load", "% of CPU capacity", "Average use across logical processors for the whole PC. The full Arena game engine, observers and verification run on CPU. A single busy core can slow a game even if the average is low."],
    ram: ["System RAM", "GiB used / total", "Physical memory in use across the machine, estimated from the system’s memory percentage. The free disk reading tracks storage available for new checkpoints and replay files."],
    temp: ["GPU temperature", "degrees Celsius · °C", "The latest temperature reported by NVIDIA. It can lag a brief change in power or workload."],
    power: ["GPU power", "watts · W", "Power draw reported for the GPU. This excludes the rest of the PC. The in-game power balance is measured separately in game units."],
    disk: ["Free disk", "GiB", "Unused storage on the local drive that holds the training runs. Both checkpoints and replays use this space."],
    precision: ["CUDA precision", "milliseconds per update", "FP32 uses 32-bit floating point. Mixed BF16 uses fewer bits for selected operations. The benchmark measures the same work and checks numerical agreement before selecting a mode."],
  });
  add("Matches", {
    win: ["Win rate", "% of games won", "Wins divided by completed games. A draw earns no win. W, D and L are win, draw and loss counts. A lineup with a higher score can still have fewer wins."],
    verified: ["Verified games", "games / scheduled", "The result comes from a completed match that passed replay checks. A fault indicates a failed game or verification. A blank result or dash means missing data, never an assumed loss or zero."],
    development: ["Development and qualification", "18 and 96 games", "Every third campaign update, the frozen model plays three maps against America, Iraq and Yuri from both starts. Winning all 18 unlocks a separate test of 72 games on familiar maps and 24 transfer games."],
    transfer: ["Transfer", "wins on new conditions", "These tests change maps, start positions or opponents. Review each map separately. Repeated use of a test for model selection makes a fresh, untouched check more important."],
    comparison: ["Incumbent / challenger", "wins per player", "The incumbent is the reference player. The challenger plays the same opponent, seed and start. Win difference is challenger wins minus incumbent wins. A positive difference favors the challenger."],
    ci: ["95% paired interval", "percentage points · pp", "An estimate of uncertainty in the change in win rate. Resampling keeps both starts for a seed together. If zero lies inside the interval, these games are consistent with no change."],
    test: ["A/B trials", "matched experiments", "Practice screens ideas. Screen and confirmation use separate schedules. A variant changes the controller under test. Baseline opens the reference game with the same seed, opponent and start. These results stay outside campaign qualification."],
    seed: ["Seed", "integer identifier", "The seed initializes a repeatable match. Comparing controllers fairly also requires the same map, opponent, start and rules. The number is never a difficulty rating."],
    start: ["Start / WP", "spawn location", "WP is the map’s waypoint identifier. A start of 1 or 2 without WP identifies a seat in a paired match. Switching seats helps reveal advantages from one starting location."],
    recorded: ["Recorded", "local date and time", "Recording time in this browser’s time zone. Latest follows the current replay filters. Missing recording times are shown explicitly. Training highlights are selected games, so their win rate is biased."],
    match: ["Match / opponent", "game configuration", "The map, player and opponent identify the matchup. Native Brutal means the built-in AI. The active-game rows describe the learning player’s observations only."],
  });
  add("Forces", {
    unit: ["Units and buildings", "owned types · orders · peaks", "Seen means that type was observed in our forces. Orders count requests to produce it, including possible repeats or cancellations. Peak is the largest observed simultaneous count when known. Peaks can occur at different times."],
    cash: ["Credits", "in-game credits", "Cash available in the latest recorded player observation. A high balance can mean saving for technology or unused production capacity. Low credits can stall queued purchases."],
    grid: ["Power balance", "game power units", "Output minus power drain. A negative number signals a power shortage in the recorded observation. This is independent of the computer’s wattage."],
    miners: ["Miners", "observed harvesters", "Harvesters owned at this observation, including refinery-supplied miners. The count cannot tell whether each is actively mining. Miner orders count explicit requests only."],
    armor: ["Armor", "observed tanks", "Rhino, Grizzly, Lasher and Apocalypse tanks. Other vehicles and harvesters are excluded. A tank may be defending, attacking or idle."],
    infantry: ["Infantry", "observed personnel", "Own units categorized as infantry in the player view, including dogs when reported as infantry. Airborne classes counted under air are excluded."],
    air: ["Air", "observed aircraft", "Aircraft and units marked as airborne by the observation encoder, including Kirov Airships and Rocketeers. This count describes ownership, regardless of mission."],
    buildings: ["Buildings", "observed structures", "Own buildings including defenses. War factories and Battle Labs are also shown separately, so adding every column would double-count some structures."],
    factories: ["Factories", "war factories", "Owned vehicle factories recorded by the player. This count excludes barracks and shipyards. A factory can be idle or without power."],
    lab: ["Lab / tech highlights", "presence", "Lab shows whether an owned Battle Lab was observed at the latest decision. Replay highlights list selected technology observed during the game. A recorded type may have been destroyed later."],
    queues: ["Production", "queue entries", "The number of entries in the current production view. These orders can still be blocked by low cash or a placement delay. Replay order totals span the entire match."],
    totals: ["Match totals", "scoreboard counts", "Built, kills and losses come from the recorded terminal scoreboard. A placement order requests construction at a location. Requests do not establish that the building was completed."],
  });
  add("Tactical responses", {
    tactical: ["Tactical responses", "observations · orders", "Infested counts affected tanks at each observation. Other labels count issued orders, which may fail. Select any label for details. None logged means a valid report contained zero events. A dash means the report is missing or could not be checked."],
    event: ["Last event", "game frame", "The last frame with an infested tank observation or a new tactical order. Slots without events are omitted. The heading shows how many game logs are readable."],
    infested: ["Infested", "tank observations", "At each callback the player counts its tanks carrying a Terror Drone. One tank observed at three callbacks adds three. This cannot identify distinct infestations."],
    repair: ["Repair", "orders", "Requests for a nearby repair vehicle or orders to enter a service depot to clear a Terror Drone."],
    isolate: ["Isolate", "orders", "Move or stop commands to keep an infested tank away from friendly units and reduce the chance of the drone spreading."],
    finish: ["Finish", "orders", "Last-resort orders to fire on a critically damaged, isolated friendly tank carrying a Terror Drone. An order alone cannot confirm the tank or drone was destroyed."],
    drone: ["Drone fire", "orders", "New shots ordered against a visible approaching Terror Drone. Continuing fire does not issue a new order."],
    capture: ["Sabotage", "orders", "Defensive attacks ordered against nearby enemy engineers, commandos or bomb planters threatening our buildings."],
    control: ["Mind control", "orders", "Defensive attacks ordered against visible Yuri infantry or Yuri Prime threatening nearby assets. The count cannot establish whether a takeover was prevented."],
  });
  const aliases = {
    "Version":"version","Checkpoint":"version","Stage":"stage","Games":"games","Decisions":"decisions",
    "Dune wins":"win","Hail Mary wins":"win","Brutal America":"match","Brutal Iraq":"match","Brutal Yuri":"match","Scripted Iraq":"match",
    "Typical match":"match","Epochs":"epoch","Policy loss":"pi","Approx. KL":"kl","Clip fraction":"clip",
    "Active entropy":"active_entropy","Outcome loss":"outcome","Anchor KL":"anchor","Policy decisions":"credit","Trajectories":"trajectories",
    "Value loss":"value_loss","Loss":"loss","Entropy":"entropy","Collect":"collect","Learn":"learn",
    "Score":"train_score","Ice wins":"ice_rate","Self-play wins":"selfplay","Self-play score":"selfplay","Win rate":"win","Wins":"win","Draws":"win","Losses":"win",
    "Test":"transfer","Verified":"verified","Incumbent":"comparison","Challenger":"comparison",
    "95% paired interval":"ci","Win difference":"comparison","Pairs":"comparison","Matchup":"match",
    "Map":"match","Opponent":"match","Games each":"comparison","Incumbent wins":"comparison",
    "Challenger wins":"comparison","Scenarios":"gpu_sim","PPO · W / D / L":"pairs","Teacher · W / D / L":"pairs",
    "Batch":"batch","CPU ms":"batch","GPU ms":"batch","Faster":"batch","Seed":"seed","Start":"start",
    "Result":"win","Frames":"frames","Worker slot":"slot","Match":"match","Elapsed":"frames","Run":"run",
    "Recorded · local":"recorded","Tech highlights":"lab","Paired baseline":"test","Replay":"recorded",
    "Credits":"cash","Power ±":"grid","Miners":"miners","Armor":"armor","Infantry":"infantry",
    "Air":"air","Buildings":"buildings","Factories":"factories","Lab":"lab","Queue":"queues",
    "Frame":"frames","Sample":"sample","Slot":"slot","Latest observation":"sample",
    "Last event":"event","Infested":"infested","Repair":"repair","Isolate":"isolate","Finish":"finish",
    "Drone fire":"drone","Sabotage":"capture","Mind control":"control",
    "Tactical responses":"tactical",
  };
  const byId = (id) => document.getElementById(id);
  const panel = byId("guide"), body = byId("guide-body"), query = byId("guide-query");
  const drawer = bootstrap.Offcanvas.getOrCreateInstance(panel);
  const html = value => String(value).replace(/[&<>"']/g, c =>
    ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);
  const count = value => Number.isFinite(value) ? value.toLocaleString("en-US") : "—";
  function help(key, label) {
    if (!entries[key]) return label || "";
    const {name,unit,text} = entries[key];
    return (label ? '<a href="#guide" class="term"' : '<button class="hint" type="button"') + ' data-help="' + key +
      '" aria-controls="guide" aria-label="Explain ' + html(label || name) + '" title="' +
      html(unit + ' · ' + text) + '">' + (label ? label + '</a>' : '?</button>');
  }
  const heading = (name) => aliases[name] ? help(aliases[name], name) : name;
  let chapter = "", selected = "", opener, request;
  const groups = ["All", ...new Set(Object.values(entries).map(e => e.group))];
  function directory() {
    const words = query.value.trim().toLowerCase().split(/\s+/);
    const found = Object.entries(entries).filter(([key, e]) =>
      (!chapter || chapter === e.group) && words.every(w => [key, e.group, e.name, e.text, e.unit,
        ...Object.keys(aliases).filter(name => aliases[name] === key)].join(" ").toLowerCase().includes(w)));
    const card = ([key, e]) => '<article class="entry' + (selected === key ? ' focus-entry' : '') +
      '"><h3>' + html(e.name) + '</h3><div class="measure">' + html(e.unit) +
      '</div><p>' + html(e.text) + '</p></article>';
    const top = found.find(([key]) => key === selected);
    byId("guide-chapters").innerHTML = groups.map((g, i) =>
      '<button type="button" data-group="' + (i ? g : '') + '" aria-pressed="' +
      (chapter === (i ? g : '')) + '">' + g + '</button>').join("");
    body.innerHTML = (top ? card(top) : "") + groups.slice(1).map(g => {
      const cards = found.filter(([key, e]) => key !== selected && e.group === g);
      return cards.length ? '<h3 class="chapter">' + g + '</h3>' + cards.map(card).join("") : "";
    }).join("") || '<p role="status">No matches. Try “FPS”, “entropy” or “miners”.</p>';
    body.scrollTop = 0;
  }
  function openGuide(key) {
    selected = key;
    chapter = "";
    query.value = "";
    byId("guide-context").textContent = "Training monitor";
    byId("guide-title").textContent = "Field guide";
    byId("guide-tools").hidden = false;
    directory();
    drawer.show(opener);
  }
  function roster(report) {
    const {totals:t, samples:s} = report;
    const counters = rows => '<div class="roster-counts">' + rows.map(([name,val]) =>
      '<div><small>' + name + '</small><strong>' + count(val) + '</strong></div>').join("") + '</div>';
    const summary = counters([["Built",t.built],["Kills",t.kills],["Losses",t.losses],
      ["Queue orders",t.queued],["Place orders",t.placed],["Miner orders",t.miners]]);
    const peaks = s ? '<h3 class="chapter">Peak strength</h3>' +
      counters([["Miners",s.miners],["Armor",s.armor],["Infantry",s.infantry],
        ["Factories",s.factories],["Buildings",s.buildings]]) +
      '<p>Peak counts across ' + count(s.count) + ' recorded observations' +
      (s.interval_frames ? ', sampled every ' + count(s.interval_frames) + ' game frames' : ' at variable intervals') +
      '. Each peak can occur at a different time.</p>' :
      '<p class="data-note">No verified observation history for this game. Peak counts are unavailable.</p>';
    function types(title, rows) {
      if (!rows?.length) return '<h3 class="chapter">' + title + '</h3><p>No type records available.</p>';
      const showPeak = rows.some(r => Number.isFinite(r.peak));
      return '<div class="roster-title"><h3 class="chapter">' + title + '</h3><small>' +
        count(rows.filter(r=>r.seen).length) + ' types seen</small></div>' +
        '<table class="table roster"><thead><tr><th>Type</th><th>Seen</th><th>Orders</th>' +
        (showPeak ? '<th>Peak</th>' : '') + '</tr></thead><tbody>' + rows.map(r =>
        '<tr><td>' + html(r.name) + '<small>' + html(r.kind) + ' · ' + html(r.code) + '</small></td>' +
        (r.seen ? '<td class="yes">Yes</td>' : '<td>—</td>') +
        '<td>' + count(r.queued) + '</td>' + (showPeak ? '<td>' + count(r.peak) + '</td>' : '') +
        '</tr>').join("") + '</tbody></table>';
    }
    return '<h3 class="chapter">Scoreboard &amp; orders · ' + html(report.seat.toUpperCase()) + '</h3>' +
      summary + '<p>Built, kills and losses are final scoreboard counts. Orders include requests that may have been cancelled. Free miners from refineries do not generate miner orders.</p>' +
      peaks + '<p class="data-note">Seen confirms ownership at some point. A dash means the record does not establish a value. Zero means a known count of zero.</p>' +
      types("Units",report.units) + types("Buildings & defenses",report.buildings);
  }
  async function openForces(trigger) {
    const {forces, origin, caption} = trigger.dataset;
    request?.abort();
    const task = request = new AbortController();
    byId("guide-context").textContent = caption;
    byId("guide-title").textContent = "Unit report";
    byId("guide-tools").hidden = true;
    body.innerHTML = '<p role="status">Checking match records…</p>';
    body.scrollTop = 0;
    drawer.show(trigger);
    const timer = setTimeout(() => task.abort(), 15000);
    try {
      const response = await fetch("/api/units/" + encodeURIComponent(origin) + "/" + encodeURIComponent(forces),
        {cache:"no-store", signal:task.signal});
      if (!response.ok) throw Error();
      const report = await response.json();
      if (report.id !== forces || report.source !== origin) throw Error();
      if (task === request) body.innerHTML = roster(report);
    } catch {
      if (task === request) body.innerHTML = '<p role="alert">A verified unit report is unavailable for this match. Close this panel to choose a different replay.</p>';
    } finally {clearTimeout(timer);}
  }
  query.addEventListener("input", () => { chapter = selected = ""; directory(); });
  byId("guide-chapters").addEventListener("click", e => {
    if (!e.target.matches("[data-group]")) return;
    chapter = e.target.dataset.group;
    query.value = selected = "";
    directory();
    Array.from(byId("guide-chapters").children).find(el=>el.dataset.group === chapter)?.focus();
  });
  panel.addEventListener("hidden.bs.offcanvas", () => {
    request?.abort();
    request = null;
    body.replaceChildren();
    (opener?.isConnected ? opener : byId("manual")).focus({preventScroll:true});
  });
  document.addEventListener("click", e => {
    const trigger = e.target.closest("[data-help],[data-forces]");
    if (!trigger) return;
    e.preventDefault();
    opener = trigger;
    if (trigger.hasAttribute("data-forces")) openForces(trigger);
    else openGuide(trigger.dataset.help);
  });
  return {help, heading};
})();
