"""Build a private probe of one eligible vehicle purchase. Never edit the live player."""
from pathlib import Path
import subprocess
import shutil
import tempfile
import time

import arena
import tactical_player

# The base proposal is made exactly once. A single vehicle slot changes.
# Only allow a substitution for a normal, fully funded Rhino or Flak Track.
CHOICE = """
        if(pairFrame<0 && pairArm>=0 && f.tank=="HTNK" && f.aa=="HTK" &&
           secure && !saveTech && !industrial && !raidWindow && !airRaid && b.armor>=pairMin &&
           !count("HTK") && s.produce.contains("HTNK") && s.produce.contains("HTK")) {
            auto tank=s.produce.at("HTNK"), flak=s.produce.at("HTK");
            int index=-1, budget=b.free;
            for(int j=0;j<chosen.n;++j) {
                auto a=chosen.offers[j];
                if(a==tank || a==flak) index=j;
                else budget-=listCost(cache,(*a)["type"].string());
            }
            if(index>=0 && (*tank)["category"].string()=="vehicle" &&
               (*flak)["category"].string()=="vehicle" &&
               budget>=std::max(listCost(cache,"HTNK"),listCost(cache,"HTK"))+100) {
                pairFrame=num(s.view["frame"]);
                original=chosen.offers[index]==flak;
                chosen.offers[index]=pairArm==1?flak:tank;
            }
        }
"""

COLUMNS = "decision_frame,base_support,enemy_air,enemy_foot,enemy_armor,ally_aa,tracks,armor_hp,track_hp"
OBSERVE = """
        int ac=0,foot=0,heavy=0,aa=0,tracks=0,health=0,flakHp=0;
        for(const auto& row:v["enemies"].array()) {
            Unit u(row);
            if(!u.p.valid() || u.hp<=0 || scout(u.type) || !u.fighter()) continue;
            if(flying(u)) ++ac;
            else if(u.category=="infantry") ++foot;
            else if(armor(u.type)) ++heavy;
        }
        for(const auto& row:v["units"].array()) {
            Unit u(row);
            if(antiAir(u.type)) ++aa;
            if(u.type=="HTK") {++tracks; flakHp+=u.hp;}
            if(u.type=="HTNK" || u.type=="APOC") health+=u.hp;
        }
        stream<<pairFrame<<','<<original<<','<<ac<<','<<foot<<','<<heavy<<','<<aa<<','
              <<tracks<<','<<health<<','<<flakHp<<',';
"""


def make_actor():
    base = tactical_player.actor()
    root = arena.RUNTIME/"purchase-lab"
    root.mkdir(exist_ok=True)
    actor = root/f"probe-{time.time_ns()}.exe"
    with tempfile.TemporaryDirectory(dir=root) as work:
        directory = Path(work)
        agent = arena.ROOT/"agent"
        for source in (agent/"main.cpp", *agent.glob("*.hpp")):
            shutil.copyfile(source,directory/source.name)
        def change(file, old, new):
            dest = directory/file
            data = dest.read_text(encoding="utf8")
            if data.count(old) != 1:
                raise ValueError("Incompatible tactical code in " + file)
            dest.write_text(data.replace(old,new),encoding="utf8")
        change("strategy.hpp", "struct Strategy {", """struct Strategy {
    int pairArm=-1,pairMin=2,pairFrame=-1,original=-1;""")
        change("main.cpp", 'else if(flag=="--cash-log"){', """
            else if(flag=="--pair-arm") brain.pairArm=std::stoi(arg());
            else if(flag=="--pair-min") brain.pairMin=std::stoi(arg());
            else if(flag=="--cash-log"){""")
        change("main.cpp",'cashLog<<"frame,credits', 'cashLog<<"'+COLUMNS+',frame,credits')
        change("economy.hpp","auto chosen=propose(selected);","auto chosen=propose(selected);"+CHOICE)
        change("economy.hpp",'stream<<num(v["frame"])',OBSERVE+'stream<<num(v["frame"])')
        cmd=["powershell.exe","-NoProfile","-ExecutionPolicy","RemoteSigned","-Command",
             "$ErrorActionPreference='Stop'; & $env:ICE_VS_ENV; "
             "cl.exe /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 /DEXPERIMENTAL_GRU=1536 "
             "/I$env:ICE_SDK /I$env:ICE_INCLUDES main.cpp /Fe:probe.exe; exit $LASTEXITCODE"]
        import os
        subprocess.run(cmd,cwd=directory,env=dict(os.environ,ICE_VS_ENV=str(arena.ROOT/"windows/msvc.ps1"),
            ICE_SDK=str(base.parent), ICE_INCLUDES=str(arena.ROOT/"agent")),check=True)
        (directory/"probe.exe").replace(actor)
    return actor


if __name__=="__main__":
    print(make_actor())
