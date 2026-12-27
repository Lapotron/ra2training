/* Reproducible browser test for this workspace's local pilot and evaluation. */
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const path = require("node:path");
const { mkdirSync } = require("node:fs");
const out = path.join(__dirname, "../runtime/ui-test");
const url = process.env.MONITOR_URL || "http://127.0.0.1:8766/";
mkdirSync(out, { recursive: true });
async function main() {
  const browser = await chromium.launch({
    channel: process.env.BROWSER_CHANNEL || "chrome",
    headless: true,
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    page.setDefaultTimeout(8000);
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    try {
      await page.goto(url);
      await page.getByText("Connected", { exact: true }).waitFor({timeout: 22000});
      if (await page.locator('#run option[value="ice-v2"]').count()) {
        await page.selectOption("#run", "ice-v2");
        if (await page.locator("#offline").count()) {
          await page.getByText("Replay training", {exact: true}).waitFor();
          await page.locator("#offline").screenshot({path: path.join(out, "offline.png")});
          await page.setViewportSize({width:390,height:844});
          assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth),0);
          await page.setViewportSize({width:1440,height:1000});
        }
      }
      if (await page.locator('#run option[value="campaign"]').count()) {
        await page.selectOption("#run", "campaign");
        await page.locator("#status .objective").waitFor();
        await page.screenshot({ path: path.join(out, "campaign.png") });
        await page.locator("#ice-rate").click();
        await page.screenshot({ path: path.join(out, "ice.png") });
        await page.setViewportSize({ width: 390, height: 844 });
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth),0);
        await page.setViewportSize({ width: 1440, height: 1000 });
      }
      await page.selectOption("#run", "pilot");
      await page.locator("#history tbody tr").first().waitFor();
      await page.screenshot({ path: path.join(out, "training.png") });
      console.log(
        await page.evaluate(() => [
          Chart.version,
          bootstrap.Tab.VERSION,
          Chart.getChart("policy").data.labels,
        ]),
      );
      for (const label of ["Entropy", "Value loss", "Score"]) {
        await page.getByRole("button", { name: label, exact: true }).click();
        assert.equal(await page.locator(".segments .selected").innerText(), label);
      }
      for (const tab of ["Evaluation", "Replays"]) {
        await page.getByRole("tab", { name: tab }).click();
        await page.locator("#" + tab.toLowerCase() + ".active").waitFor();
        await page.screenshot({ path: path.join(out, tab + ".png") });
      }
      assert.match(await page.locator("#frame-limit-note").innerText(), /50,000 frames.*60,000-frame/);
      if (await page.locator('button[data-source="highlight"]').count()) {
        await page.selectOption("#map", "ice-north");
        const first = await page.locator("#list tbody tr").filter({hasText:"610065"}).first().innerText();
        assert.ok(first.includes("Training") && first.includes("Win") && first.includes("610065"));
      }
      await page.selectOption("#map", "dune");
      await page.selectOption("#enemy", "brutal-yuri");
      await page.selectOption("#result", "1");
      let launch;
      await page.route("**/watch/**", async (route) => {
        launch = route.request();
        await route.fulfill({status: 204});
      });
      await page.locator('#list button:not([data-source="ice-v2"])').first().click();
      await page.getByText("Opening VERA viewer…").waitFor();
      assert.equal(launch.method(), "POST");
      assert.equal(launch.headers()["x-superai"], "watch");
      assert.match(launch.url(), /\/watch\/(qualification|transfer|challenge|development)\/\d+-[01]$/);
      const matches = await page.locator("#list tr").allInnerTexts();
      assert.ok(
        matches.length > 1 &&
          matches
            .slice(1)
            .every((x) => x.includes("Dune") && x.includes("Brutal Yuri") && x.includes("Win")),
      );
      await page.setViewportSize({ width: 390, height: 844 });
      for (const tab of ["Replays", "Evaluation", "Training"]) {
        await page.getByRole("tab", { name: tab }).click();
        await page.locator("#" + tab.toLowerCase() + ".active").waitFor();
        const overflow = await page.evaluate(
          () => document.documentElement.scrollWidth - window.innerWidth,
        );
        assert.equal(overflow, 0, "Mobile horizontal overflow on " + tab);
      }
      await page.screenshot({ path: path.join(out, "mobile.png") });
      const previous = await page.locator("#timestamp").textContent();
      await page.waitForFunction((t) => document.getElementById("timestamp").textContent !== t, previous);
      // Fixture covers v2-only sessions, including matched seeds for competing checkpoints.
      const fixture = {
        time: Date.now()/1000, runs: [], hardware: [],
        surrenders: [{id:"fbbff0d049-610210", map:"ice", role:"surrender", enemy:"brutal-russia",
          seed:610210, waypoint:0, frames_played:17446, sale_frame:17392, score:0,
          source:"short-game", recorded_at:Date.now()/1000 - 900}],
        exhibitions: [{id:"ice7-0-910700000-abcde123", map:"ice", role:"exhibition", enemy:"brutal-team",
          seed:910700000, waypoint:0, frames_played:28000, score:0, source:"ice-team"}],
        experiments: [{id:"76c7d2958b-20000323", map:"ice", role:"experiment", enemy:"brutal-america",
          seed:20000323, waypoint:6, frames_played:25701, score:0, source:"squad-trials", recorded_at:Date.now()/1000 - 120,
          tech:["NATECH", "NANRCT", "APOC", "ZEP", "V3"]}],
        v2: {
          phase: "comparing", workers: 8, round: 1, deadline: Date.now()/1000 + 900,
          simulator: {mode:"stock4", affinity:true, pairs:4, groups:2, ice_pairs:3, summary:{
            accepted:true, before_fps:267.097, after_fps:294.298, frames:47322, wall_s:{before:177.171, after:160.796}
          }},
          incumbent: "v0006", benchmark: {amp: false, fp32_ms:21.3, bf16_ms:22.5, parity:true},
          history: [{
            round: 1, games: 14, wins: 3, frames: 48000, collect_s: 130, learn_s: 0.22,
            ice_games: 10, ice_wins: 1, starts: {0:{games:4,wins:1},6:{games:4,wins:0}},
            effective: [.26,.65,0,.11], opponents: {"native-brutal":6, "native-medium":8},
            metrics: {steps: 225, loss: -0.004, entropy:.45},
          }],
          pending: [{map:"Ice",lineup:"Iraq vs native-brutal",seed:123,started:Date.now()/1000-15}],
          evaluation: { incumbent:{ice:{completed:24,wins:1}}, challenger:{ice:{completed:24,wins:6}} },
          replays: ["incumbent","challenger"].map(role => ({
            id: role+"-test_1", enemy:"brutal-america", seed:123, map:"ice", score:1, role, source:"ice-v2",
            recorded_at:Date.now()/1000 - (role === "challenger" ? 300 : 600),
            tech:role === "challenger" ? ["NATECH", "NAIRON"] : []
          })),
        }
      };
      fixture.v2.history.push({...fixture.v2.history[0], round:2, ice_games:0, ice_wins:0,
        collect_s:2, speed_exclusion:"Resumed collection"});
      await page.route("**/api/status", route => route.fulfill({json: fixture}));
      let fieldLoads = 0;
      await page.route("**/api/field-replays", route => {
        ++fieldLoads;
        return route.fulfill({json: ["baseline","squad"].map((role,i) => ({
          id:`screen-0-${role}_831000003-0`, source:"field-trials", role, panel:"screen", event:0,
          seed:831000003, map:"ice-diagonal", enemy:"brutal-yuri", swap:false, waypoint:1, score:i,
          recorded_at:Date.now()/1000 - 30 + i, frames_played:22345, tech:["NATECH"]
        }))});
      });
      await page.reload();
      await page.getByText("Decisions affecting orders").waitFor();
      await page.getByText("CUDA precision test").waitFor();
      const proof = await page.locator("#sim-proof").innerText();
      assert.match(proof, /267 → 294 verified fps per worker/);
      assert.match(proof, /4 threads per match/);
      await page.locator("#sim-fps").click();
      assert.deepEqual(await page.evaluate(() => Chart.getChart("policy").data.datasets[0].data), [48000/130]);
      assert.match(await page.locator("#caption").innerText(), /Excluded 1 resumed or mixed round/);
      await page.locator("#ice-rate").click();
      assert.deepEqual(await page.evaluate(() => Chart.getChart("policy").data.datasets[0].data), [.1]);
      for (const tab of ["Training", "Evaluation", "Replays"]) {
        await page.getByRole("tab", {name: tab}).click();
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), 0, tab);
        if (tab === "Evaluation") {
          const comparison = await page.locator(".comparison").innerText();
          assert.match(comparison, /\+5/);
          assert.match(comparison, /Ice · start 0/);
        }
      }
      const latest = page.locator("#latest-replay");
      assert.equal(await latest.locator("button").getAttribute("data-source"), "squad-trials");
      assert.match(await latest.textContent(), /Latest verified replay/);
      assert.match(await latest.textContent(), /min ago/);
      assert.equal(await latest.locator("time").getAttribute("datetime"),
        new Date(fixture.experiments[0].recorded_at*1000).toISOString());
      assert.match(await page.locator("#list tbody tr").last().textContent(), /Time unavailable/);
      assert.equal(await page.locator("#list tbody button").first().getAttribute("data-source"), "squad-trials");
      fixture.surrenders[0].recorded_at = Date.now()/1000 - 10;
      await page.locator("#refresh").click();
      await latest.locator('[data-source="short-game"]').waitFor();
      await page.selectOption("#role", "surrender");
      assert.match(await latest.textContent(), /Latest matching replay/);
      assert.match(await latest.textContent(), /Surrender · frame 17,392/);
      assert.equal(await page.locator("#list button").count(), 1);
      const saleRequest = page.waitForRequest("**/watch/short-game/*");
      await latest.locator("button").click();
      const sale = await saleRequest;
      assert.equal(sale.method(), "POST");
      assert.equal(sale.headers()["x-superai"], "watch");
      assert.match(sale.url(), /\/watch\/short-game\/fbbff0d049-610210$/);
      await page.selectOption("#role", "challenger");
      assert.equal(await page.locator("#list button").count(), 1);
      assert.equal(await latest.locator("button").getAttribute("data-id"), "challenger-test_1");
      const challenger = page.waitForRequest("**/watch/ice-v2/*");
      await page.locator("#list button").click();
      await page.getByText("Opening VERA viewer…").waitFor();
      assert.match((await challenger).url(), /\/watch\/ice-v2\/challenger-test_1$/);
      await page.selectOption("#role", "exhibition");
      assert.match(await latest.textContent(), /Recording times unavailable/);
      assert.equal(await page.locator("#list button").count(), 1);
      assert.match(await page.locator("#list").innerText(), /Exhibition · 1v7/);
      const requested = page.waitForRequest("**/watch/ice-team/*");
      await page.locator("#list button").click();
      const exhibition = await requested;
      assert.equal(exhibition.method(), "POST");
      assert.equal(exhibition.headers()["x-superai"], "watch");
      assert.match(exhibition.url(), /\/watch\/ice-team\/ice7-0-910700000-abcde123$/);
      await page.selectOption("#role", "");
      await page.selectOption("#tech", "NATECH");
      assert.equal(await page.locator("#list button").count(), 2);
      await page.selectOption("#tech", "NAIRON");
      assert.equal(await page.locator("#list button").count(), 1);
      assert.equal(await page.locator("#list button").getAttribute("data-source"), "ice-v2");
      await page.selectOption("#role", "experiment");
      assert.equal(await page.locator("#list button").count(), 0);
      assert.equal(await latest.isHidden(), true);
      for (const code of ["NANRCT", "APOC", "ZEP"]) {
        await page.selectOption("#tech", code);
        assert.equal(await page.locator("#list button").count(), 1);
        const row = await page.locator("#list").textContent();
        for (const label of ["Experiment", "Battle Lab", "Nuclear Reactor", "Apocalypse Tank", "Kirov Airship"]) {
          assert.ok(row.includes(label));
        }
      }
      const experimentPost = page.waitForRequest("**/watch/squad-trials/*");
      await page.locator("#list button").click();
      const experiment = await experimentPost;
      assert.equal(experiment.method(), "POST");
      assert.equal(experiment.headers()["x-superai"], "watch");
      assert.match(experiment.url(), /\/watch\/squad-trials\/76c7d2958b-20000323$/);
      assert.equal(fieldLoads, 0);
      await page.locator("#field-games").click();
      await latest.locator('[data-source="field-trials"]').waitFor();
      assert.match(await latest.textContent(), /Latest A\/B trial/);
      assert.match(await latest.textContent(), /Ice · diagonal/);
      await page.selectOption("#role", "squad");
      await page.selectOption("#field-panel", "screen");
      assert.equal(await page.locator("#list tbody tr").count(), 1);
      const basePost = page.waitForRequest("**/watch/field-trials/*");
      await page.locator("#list").getByRole("button", {name:"▶ Baseline"}).click();
      assert.match((await basePost).url(), /\/watch\/field-trials\/screen-0-baseline_831000003-0$/);
      const candidatePost = page.waitForRequest("**/watch/field-trials/*");
      await latest.locator("button").click();
      assert.match((await candidatePost).url(), /\/watch\/field-trials\/screen-0-squad_831000003-0$/);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), 0);
      await page.locator("#regular-games").click();
      assert.equal(await page.locator("#role").inputValue(), "experiment");
      assert.equal(await page.locator("#tech").inputValue(), "ZEP");
      assert.equal(await latest.locator("button").getAttribute("data-source"), "squad-trials");
      await page.getByRole("tab",{name:"Training"}).click();
      await page.setViewportSize({width: 1440,height:1400});
      await page.screenshot({path: path.join(out, "fixture-ice-v2.png")});
      assert.deepEqual(errors, []);
      console.log("Charts, tabs, replay filters, mobile widths and polling passed.");
    } catch (e) {
      console.log(errors, (await page.locator("body").innerText()).slice(0, 550));
      await page.screenshot({ path: path.join(out, "error.png") });
      throw e;
    }
  } finally {
    await browser.close();
  }
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
