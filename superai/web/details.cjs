/* End-to-end against the local campaign. Does not start a replay or change training. */
const assert = require("node:assert/strict");
const {chromium} = require("playwright-core");
const fs = require("node:fs");
const path = require("node:path");

async function main() {
  const browser = await chromium.launch({channel:process.env.BROWSER_CHANNEL || "chrome",headless:true});
  const out = path.join(__dirname,"../runtime/ui-test");
  fs.mkdirSync(out,{recursive:true});
  const p = await browser.newPage({viewport:{width:1440,height:980}});
  const errors = [];
  p.on("pageerror",e => errors.push(e.message));
  p.on("request",r => {if (r.url().includes("/watch/")) errors.push("A report triggered playback");});
  p.setDefaultTimeout(16000);
  async function checkLayout() {
    assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth),0);
    assert.equal(await p.locator("#guide-body").evaluate(el=>el.scrollWidth-el.clientWidth),0);
  }
  const shot = file => p.screenshot({path:path.join(out,file+".png")});
  const close = async () => {
    await p.keyboard.press("Escape");
    await p.locator("#guide").waitFor({state:"hidden"});
  };
  const panel = p.locator("#guide.show");
  try {
    await p.goto(process.env.MONITOR_URL || "http://127.0.0.1:8766/");
    await p.getByText("Connected",{exact:true}).waitFor({timeout:25000});
    await p.selectOption("#run","campaign");
    await p.locator("#sim-fps").click();
    await p.evaluate(()=>scrollTo(0,0));
    await shot("campaign-live");
    assert.match(await p.locator("#gpu-sim").innerText(),/[\d,]+ training skirmishes/);
    const search = p.locator("#gpu-search");
    if (await search.count()) {
      assert.match(await search.innerText(), /Selected score/);
      assert.match(await search.innerText(), /Short approach/);
      await search.locator('[data-help="gpu_search"]').click();
      await panel.waitFor();
      assert.match(await panel.locator(".focus-entry").innerText(), /training layouts/);
      await close();
    }
    assert.match(await p.locator("#freshness").innerText(),/updates after each batch/i);
    await p.locator('#metrics [data-help="combined"]').click();
    await panel.waitFor();
    assert.match(await panel.locator(".focus-entry").innerText(),/collection seconds/);
    await p.fill("#guide-query","entropy");
    assert.match(await panel.innerText(),/nats per decision/);
    const stamp = await p.locator("#timestamp").textContent();
    await p.waitForFunction(s=>document.getElementById("timestamp").textContent!==s,stamp);
    assert.equal(await p.inputValue("#guide-query"),"entropy");
    await panel.getByText("Hardware",{exact:true}).first().click();
    assert.match(await panel.innerText(),/watts/);
    await panel.screenshot({path:path.join(out,"guide.png")});
    await close();
    await p.locator('#history [data-help="value_loss"]').first().click();
    await panel.waitFor();
    assert.match(await panel.innerText(),/squared return error/);
    await close();
    await p.getByRole("tab",{name:"Replays"}).click();
    await p.selectOption("#role","training");
    await p.selectOption("#enemy","brutal-korea");
    await p.locator('#list [data-forces="610371-1"][data-origin="highlight"]').click();
    await panel.locator(".roster").first().waitFor();
    const report = await panel.innerText();
    assert.match(report,/Apocalypse Tank/);
    assert.match(report,/319 recorded observations/);
    assert.match(report,/127/);
    await checkLayout();
    await panel.screenshot({path:path.join(out,"unit-report.png")});
    await p.setViewportSize({width:375,height:810});
    await checkLayout();
    await shot("forces-mobile");
    await close();
    await p.locator("#training-games").click();
    await p.waitForFunction(() => document.querySelector("#training-round option[value='64']"));
    await p.selectOption("#training-round","64");
    await p.locator('#list [data-forces="0064-29-efe8da"][data-origin="training"]').waitFor();
    assert.match(await p.locator("#num").innerText(), /^42 of 42/i);
    assert.match(await p.locator("#round-info").innerText(), /v0063.*v0064/i);
    assert.ok(await p.locator("#list [data-verify]").count() > 0);
    await p.selectOption("#map","ice");
    assert.match(await p.locator("#num").innerText(), /^24 of 42/i);
    await p.selectOption("#result","1");
    assert.match(await p.locator("#num").innerText(), /^1 of 42/i);
    assert.match(await p.locator("#latest-replay").innerText(),/611163/);
    assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth),0);
    await shot("training-round-mobile");
    await p.locator('#list [data-forces="0064-29-efe8da"]').click();
    await panel.locator(".roster").first().waitFor();
    assert.match(await panel.innerText(),/Apocalypse Tank/);
    await close();
    await p.selectOption("#training-round","65");
    await p.waitForFunction(() => document.getElementById("round-info").textContent.includes("v0065"));
    await p.selectOption("#result","");
    assert.match(await p.locator("#num").innerText(), /^24 of 42/i);
    await p.locator("#regular-games").click();
    assert.equal(await p.inputValue("#enemy"),"brutal-korea");
    await p.selectOption("#role","league-train");
    await p.selectOption("#enemy","");
    await p.selectOption("#map","");
    await p.selectOption("#result","");
    await p.locator('#list [data-forces="r66-no-korea_train-01"]').click();
    await panel.locator(".roster").first().waitFor();
    await checkLayout();
    await close();
    await p.locator("#field-games").click();
    await p.locator('#latest-replay [data-origin="field-trials"]').waitFor();
    await p.selectOption("#role","aligned");
    assert.match(await p.locator("#num").innerText(),/^8 of /i);
    await p.locator("#latest-replay .forces").click();
    await panel.locator(".roster").first().waitFor();
    await checkLayout();
    await close();
    await p.getByRole("tab",{name:"Training"}).click();
    await p.evaluate(()=>scrollTo(0,0));
    await checkLayout();
    await shot("training-mobile");
    await p.locator("#manual").click();
    await panel.waitFor();
    await p.fill("#guide-query","not-a-real-item");
    assert.match(await panel.innerText(),/No matches/);
    await checkLayout();
    await close();
    await p.setViewportSize({width:1370,height:950});
    // A sample allows testing live rows even while the campaign is in evaluation.
    await p.route("**/api/status",async route=>{
      const res=await route.fetch();
      const js=await res.json();
      const r=js.runs.find(r=>r.name==="campaign");
      r.pending=[{slot:1,map:"ice",enemy:"brutal-iraq",steps:23,seed:123,done:false,
        sampled_at:js.time,observed:{frame:2816,cash:1054,power:-120,miners:4,armor:3,
          infantry:1,aircraft:0,buildings:11,factories:2,lab:true,queues:2}}];
      await route.fulfill({json:js});
    });
    await p.locator("#refresh").click();
    await p.getByText("-120",{exact:true}).waitFor();
    assert.match(await p.locator("#workers").innerText(),/1,054/);
    await p.locator("#workers").screenshot({path:path.join(out,"live-row-fixture.png")});
    const rates=await p.evaluate(()=>{
      const sample=(t,n,seed=41)=>{
        const el=document.createElement("div");
        el.innerHTML=liveAdvance({name:"test",phase:"collecting",started:99,current:2,
          pending:[{seed,slot:1,observed:{frame:n}},{seed:44,slot:2,observed:{frame:1000}}]},t);
        return el.textContent;
      };
      return [sample(0,10),sample(3,310),sample(6,15500,42),sample(30,15600,42)];
    });
    assert.match(rates[0],/Sampling/);
    assert.match(rates[1],/100 fps/);
    assert.match(rates[2],/50 fps/);
    assert.match(rates[3],/Sampling/);
    assert.deepEqual(errors,[]);
    console.log("Field guide, polling, forces, unit reports, A/B and layout checks passed.");
  } catch (e) {
    console.error(errors,(await p.locator("body").innerText()).slice(0,240));
    await shot("details-error");
    throw e;
  } finally {
    // A polling request may still be in route.fetch when the test ends.
    await p.unrouteAll({behavior:"wait"});
    await browser.close();
  }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
