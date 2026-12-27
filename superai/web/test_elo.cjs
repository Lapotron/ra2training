/* Exercise the Elo panel on local fixtures only. No monitor, Arena or external requests. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require("playwright-core");
const read = name => fs.readFileSync(path.join(__dirname,name),"utf8");

async function run() {
  const browser = await chromium.launch({channel:process.env.BROWSER_CHANNEL || "chrome",headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1366,height:870}});
    const errors = [];
    page.on("pageerror",e=>errors.push(e.message));
    await page.route("**/*",route=>route.abort());
    const html = read("index.html"), js = read("app.js");
    const panel = html.slice(html.indexOf('<section id="ice-elo"'),html.indexOf('<div id="workers"'));
    await page.setContent('<main class="wrap"><div id="training" class="active">'+panel+'</div></main>');
    for (const file of ["vendor/bootstrap.min.css","style.css"]) await page.addStyleTag({content:read(file)});
    await page.addScriptTag({content:
      js.slice(0,js.indexOf("const {help}")) +
      js.slice(js.indexOf("const elo ="),js.indexOf("function sessionClock"))});
    await page.evaluate(async () => {
      window.calls=0;
      window.active={name:"ice-pairs",version:2};
      window.fetch=async () => {
        window.calls++;
        const rows=Array.from({length:11},(_,i)=>({
          label:"Paired v"+String(i).padStart(4,"0"),country:i<9?"Iraq":"France",style:"standard",
          rating:1542-i,role:"learner",wins:2,draws:1,losses:1,games:4,pairs:2,
          pool:i<9?1:2,provisional:true}));
        return {ok:true,json:async()=>({rows,latest:2,updated:1798310123,unrated:"Paired v0002",
          learner_starts:[{waypoint:0,wins:4,draws:4,losses:8,games:16},
                         {waypoint:6,wins:12,draws:0,losses:4,games:16}],
          pairs:16,rated_games:32,skipped_mirrors:32,invalid_pairs:0})};
      };
      await refreshElo();
      await refreshElo();
    });
    assert.equal(await page.evaluate(()=>calls),1);
    assert.match(await page.locator("#elo-starts").innerText(),/Start 0 · 25.0% wins/);
    assert.match(await page.locator("#elo-starts").innerText(),/Start 6 · 75.0% wins/);
    assert.match(await page.locator("#elo-latest").innerText(),/Paired v0008/);
    assert.match(await page.locator("#elo-latest").innerText(),/1534.00 Elo/);
    await page.locator("#elo-refresh").click();
    assert.equal(await page.evaluate(()=>calls),2);
    await page.evaluate(async () => {
      window.fetch=async()=>({ok:true,json:async()=>({round:2,missing:0,rows:
        Array.from({length:32},(_,i)=>({verified:true,mirror:i<16,seed:Math.floor(i/2),
          map:"ice",score:i%2,waypoint:i%2?6:0,swap:Boolean(i%2)}))})});
      await recentStarts({latest:2,invalid_pairs:0},"ice-pairs");
    });
    assert.match(await page.locator("#elo-coverage").innerText(),/Latest rated Iraq round/);
    assert.match(await page.locator("#elo-starts").innerText(),/Start 6 · 100.0% wins/);
    assert.equal(await page.locator("#elo-rows tr").count(),5);
    assert.match(await page.locator("#elo-note").innerText(),/Paired v0002 awaits/);
    assert.match(await page.locator("#elo-rows").innerText(),/Provisional/);
    await page.locator("#elo-toggle").click();
    assert.equal(await page.locator("#elo-rows tr").count(),9);
    await page.locator("#elo-pool").selectOption("2");
    assert.match(await page.locator("#elo-latest").innerText(),/Paired v0010/);
    assert.equal(await page.locator("#elo-rows tr").count(),2);
    assert.doesNotMatch(await page.locator("#elo-rows").innerText(),/Iraq/);
    assert.equal(await page.locator("#elo-toggle").isVisible(),false);
    for (const width of [390,320]) {
      await page.setViewportSize({width,height:850});
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth),0);
      assert.equal(await page.locator("#elo-list").evaluate(el=>el.scrollWidth-el.clientWidth),0);
    }
    await page.evaluate(async () => {
      active.version++;
      window.fetch=async()=>({ok:false});
      await refreshElo();
    });
    assert.equal(await page.locator("#elo-list").isVisible(),false);
    assert.equal(await page.locator("#elo-latest").isVisible(),false);
    assert.match(await page.locator("#elo-status").innerText(),/unavailable/);
    await page.evaluate(()=>{active.name="ice-rapid";return refreshElo();});
    assert.equal(await page.locator("#ice-elo").isVisible(),false);
    assert.deepEqual(errors,[]);
    console.log("Elo panel passed desktop, 390px and 320px checks.");
  } finally { await browser.close(); }
}
run().catch(err=>{console.error(err);process.exitCode=1;});
