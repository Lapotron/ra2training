/* End-to-end checks for a four-game local report. Uses the monitor's installed browser. */
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const path = require("node:path");
const url = require("node:url");
async function run() {
  const file = path.resolve(process.argv[2] || "runs/human/ice-review.html");
  const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL || "chrome", headless: true });
  try {
    for (const width of [1350,390]) {
      const page=await browser.newPage({viewport:{width,height:920}});
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      page.on("request",r=>{ if (r.url().startsWith("http")) errors.push("network request"); });
      page.setDefaultTimeout(12000);
      await page.goto(url.pathToFileURL(file).href);
      assert.deepEqual(errors,[]);
      assert.equal(await page.locator("#matches button").count(),4);
      assert.deepEqual(await page.locator("#matches button span").allTextContents(),
        ["vs Iraq","vs Libya","vs Britain","vs Russia"]);
      assert.equal(await page.locator("#matches button[aria-pressed=true] span").textContent(),"vs Russia");
      assert.equal(await page.locator("#seek").inputValue(),"12775");
      assert.equal(await page.locator("#defense").isVisible(),true);
      assert.equal(await page.locator("#mission").isVisible(),false);
      assert.match(await page.locator("#wallCount").innerText(),/4 wall orders/);
      assert.match(await page.locator("#defenseNote").innerText(),/184 frames later/);
      assert.match(await page.locator("#limit").innerText(),/97 of 130/);
      const fortStages=[["First wall","2595","Fortress Wall"],["Bunker","6203","Battle Bunker"],
        ["MCV","9251","Soviet MCV"],["Remote Tesla","12775","Tesla Coil"],
        ["Ore refinery","12959","Ore Refinery"],["Battle Lab","15588","Battle Lab"],
        ["Industry","27346","Industrial Plant"],["First APOC","28193","Apocalypse"]];
      for(const [label,frame,detail] of fortStages) {
        await page.locator("#forts button").filter({hasText:label}).click();
        assert.equal(await page.locator("#seek").inputValue(),frame);
        assert((await page.locator("#rows .active td:nth-child(3)").first().innerText()).includes(detail));
        if(label==="Remote Tesla")
          assert.deepEqual(await page.locator("#map text").allTextContents(),["Tesla Coil"]);
        if(label==="Ore refinery")
          assert.deepEqual(await page.locator("#map text").allTextContents(),["Tesla Coil","Refinery"]);
      }
      for(const [name,frame,size] of [["First 16+ attack","41577","16"],["50k cutoff","50000",null],
                                     ["Largest attack · 30","55538","30"]]) {
        await page.getByRole("button",{name,exact:true}).click();
        assert.equal(await page.locator("#seek").inputValue(),frame);
        if(size)assert((await page.locator("#rows .active td:last-child").allTextContents()).includes(size));
      }
      assert.deepEqual(await page.evaluate(()=>games[3].regroups.map(g=>[g.size,g.attack,g.enter])),
        [[20,44960,45994],[30,55917,57173]]);
      for(const [size,action,frame] of [[20,"Attack",44960],[20,"Move",45563],[20,"Enter",45994],
                                       [30,"Attack",55917],[30,"Move",55979],[30,"Enter",57173]]) {
        const seq=page.locator('#linked nav[aria-label="'+size+' actors"]');
        await seq.locator("button").filter({hasText:action}).click();
        assert.equal(await page.locator("#seek").inputValue(),String(frame));
        assert((await page.locator("#rows .active td:nth-child(2)").allTextContents()).includes(action));
      }
      await page.locator("#linked button").filter({hasText:"With 30"}).click();
      assert.equal(await page.locator("#seek").inputValue(),"55538");
      assert.match(await page.locator("#followUp").innerText(),/All 20.*group of 30/);
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      assert(await page.evaluate(()=>[...document.querySelectorAll("#linked button,#forts button,#matches button")]
        .every(b=>b.scrollWidth<=b.clientWidth+1)));
      assert(await page.evaluate(()=>games.every(g=>g.regroups.every(r=>
        Object.keys(r).every(k=>["attack","move","enter","size","next_attack","next_size"].includes(k))))));
      await page.locator("#matches button").first().click();
      assert.equal(await page.locator("#defense").isVisible(),false);
      assert.equal(await page.locator("#mission").isVisible(),false);
      assert.equal(await page.locator("#seek").inputValue(),"6779");
      assert.equal(await page.locator("#rows .active td:nth-child(3)").innerText(),"Battle Lab · (40, 86)");
      await page.locator("#matches button").nth(1).click();
      assert.equal(await page.locator("#mission").isVisible(),false);
      assert.equal(await page.locator("#limit").isVisible(),false);
      assert.equal(await page.locator("#seek").inputValue(),"8558");
      await page.getByRole("button",{name:"Bunker",exact:true}).click();
      assert.equal(await page.locator("#seek").inputValue(),"6129");
      await page.locator("#filter").selectOption("harvest");
      assert.equal(await page.locator("#rows tr").count(),15);
      await page.locator("#next").click();
      assert.equal(await page.locator("#seek").inputValue(),"7311");
      await page.locator("#back").click();
      assert.equal(await page.locator("#seek").inputValue(),"5669");
      await page.locator("#keys button").last().click();
      assert.equal(await page.locator("#seek").inputValue(),"49680");
      await page.locator("#seek").focus();
      await page.keyboard.press("Home");
      assert.equal(await page.locator("#seek").inputValue(),"0");
      assert.equal(await page.locator("#map circle").count(),0);
      const range=await page.locator("#seek").boundingBox();
      await page.mouse.move(range.x+8,range.y+range.height/2);
      await page.mouse.down();
      await page.mouse.move(range.x+range.width/2,range.y+range.height/2,{steps:10});
      await page.mouse.up();
      const middle=Number(await page.locator("#seek").inputValue());
      assert(Math.abs(middle-24840)<600);
      await page.locator("#seek").press("Home");
      await page.locator("#chart").click({position:{x:140,y:120}});
      await page.waitForFunction(()=>Number(document.querySelector("#seek").value)>0);
      await page.getByRole("button",{name:"Reactor",exact:true}).click();
      assert.equal(await page.locator("#seek").inputValue(),"9433");
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      await page.goto(url.pathToFileURL(file).href+"#britain");
      await page.waitForFunction(()=>document.getElementById("seek").value==="5264");
      assert.equal(await page.locator("#seek").inputValue(),"5264");
      assert.equal(await page.locator("#mission").isVisible(),true);
      assert.match(await page.locator("#mission").innerText(),/cannot confirm boarding/i);
      assert.match(await page.locator("#moveCount").innerText(),/41 carrier move orders/);
      assert.match(await page.locator("#limit").innerText(),/63 of 114/);
      assert.equal(await page.locator("#rows .active td:nth-child(2)").innerText(),"Enter");
      const stages=[["5264","Enter"],["5731","Move"],["8095","Attack"],["8205","Deploy"],["8271","Capture / occupy"]];
      for (const [i,[frame,action]] of stages.entries()) {
        await page.locator("#stages button").nth(i).click();
        assert.equal(await page.locator("#seek").inputValue(),frame);
        assert.equal(await page.locator("#filter").inputValue(),"route");
        assert.equal(await page.locator("#rows tr").count(),45);
        assert.equal(await page.locator("#rows .active td:nth-child(2)").innerText(),action);
      }
      assert.equal(await page.locator("#map circle[fill='#ed9877']").count(),41);
      for (const [name,frame] of [["First Rhino","12123"],["50k cutoff","50000"],["Largest attack · 39","70380"]]) {
        await page.getByRole("button",{name,exact:true}).click();
        assert.equal(await page.locator("#seek").inputValue(),frame);
        assert.equal(await page.locator("#filter").inputValue(),"all");
      }
      assert.equal(await page.locator("#rows .active td:last-child").innerText(),"39");
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      assert(await page.evaluate(()=>[...document.querySelectorAll("#stages button,#matches button")]
        .every(b=>b.scrollWidth<=b.clientWidth+1)));
      assert.deepEqual(await page.evaluate(()=>Object.keys(games[2].transport).sort()),
        ["attack","capture","deploy","enter","moves"]);
      await page.locator("#stages button").first().click();
      await page.locator("#matches button").first().click();
      assert.equal(await page.locator("#filter").inputValue(),"all");
      assert.equal(await page.locator("#mission").isVisible(),false);
      assert.equal(await page.locator("#seek").inputValue(),"6779");
      await page.goto(url.pathToFileURL(file).href+"#russia");
      await page.waitForFunction(()=>document.getElementById("seek").value==="12775");
      assert.equal(await page.locator("#matches button[aria-pressed=true] span").textContent(),"vs Russia");
      assert.deepEqual(errors,[]);
      await page.close();
      console.log("Checked offline report at "+width);
    }
  } finally {
    await browser.close();
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
