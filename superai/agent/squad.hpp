// Included inside Strategy. Keep positions and time across observations. Unit,
// target and action aliases belong exclusively to the current callback.
private:
    Point squadCenter, rallyPoint, squadGoal, focusCell;
    int squadCommittedUntil=-1, regroupUntil=-1, goalUntil=-1, focusUntil=-1, squadWaiting=-1;
    int defenseSince=-1, defenseTick=-1;
    int splitSince=-1;
    static bool lineTank(const Unit& u) {
        return u.p.valid() && !u.id.empty() && u.hp>0 &&
            oneof(u.type,{"HTNK","APOC","MTNK","LTNK","MGTK","TNKD"});
    }
    // Four overlapping grids avoid an all-pairs search. Use a real local
    // cluster, never the average of an away column and tanks back at base.
    Point cluster(const std::vector<const Unit*>& tanks,Point reference,bool advancing) const {
        struct Bin {int x=0,y=0,n=0;};
        std::map<int,Bin> bins;
        for (auto* u:tanks) for (int dx:{0,4}) for (int dy:{0,4}) {
            auto& b=bins[((dx*8+dy)*128+(u->p.x+dx)/8)*128+(u->p.y+dy)/8];
            b.x+=u->p.x; b.y+=u->p.y; ++b.n;
        }
        Point best=reference;
        int rank=-1000000;
        for (const auto& [key,b]:bins) {
            Point p{(b.x+b.n/2)/b.n,(b.y+b.n/2)/b.n};
            int proximity=dist(p,reference);
            int score=100*b.n-std::min(proximity,90);
            // A reinforcement at the old rendezvous must not become the new
            // spearhead. Keep following a surviving pair through a crossing.
            if(advancing && b.n>=2 && proximity<=16) score+=100000;
            if(score>rank) {best=p;rank=score;}
        }
        return best;
    }
    void coordinate(const State& s, Orders& orders,Intent intent, Point target) {
        squadPhase="idle"; squadCore=squadReady=0;
        const bool field=fieldPolicy && decisionPolicy && battlePolicy;
        const int fit=decisionPolicy?45:30;
        std::vector<const Unit*> tanks, sound;
        for (const auto& u:s.own) if (lineTank(u)) {
            if(dronePolicy && infestedTank(u)) continue;
            tanks.push_back(&u);
            if(u.hp>=fit) sound.push_back(&u);
        }
        if(tanks.empty()) {
            squadCommittedUntil=squadWaiting=defenseSince=defenseTick=splitSince=-1;
            squadCenter=rallyPoint={}; return;
        }
        const int now=s.tick;
        bool away=squadCommittedUntil>=now && squadCenter.valid();
        const Point previous=squadCenter;
        squadCenter=cluster(sound.empty()?tanks:sound,away?squadCenter:home,away);
        // Avoid switching to a fresh home group in the middle of a crossing.
        if(away && d2(previous,squadCenter)>16*16) {away=false;squadCommittedUntil=-1;}
        int local=0, available=0;
        for(auto* t:tanks) if(d2(t->p,squadCenter)<=36) {
            ++squadCore;
            squadReady+=t->hp>=fit;
            available+=t->hp>=fit && !orders.actors.contains(t->id) &&
                (!decisionPolicy || capable(*t->raw,"march") || capable(*t->raw,"attack_march"));
            local+=t->hp<fit?1:t->type=="APOC"?6:4;
        }
        const Unit* raid=nullptr;
        int urgency=-10000, opposition=0, raiders=0;
        for(const auto& e:s.foes) {
            if(!e.p.valid() || flying(e) || scout(e.type) ||
               oneof(e.type,{"SUB","BSUB","SQD","DLPH"})) continue;
            if(d2(e.p,squadCenter)<=100 && (e.fighter() || armedDefense(e.type))) {
                opposition+=armor(e.type) || armedDefense(e.type) ? 4 :
                   oneof(e.type,{"GGI","YURIPR","YURI","TNKD","DRON"})?3:1;
            }
            if((e.fighter() || engineer(e.type) || armedDefense(e.type)) && d2(home,e.p)<=16*16) {
                ++raiders;
                int rank=(engineer(e.type)?90:armor(e.type)?65:20)-dist(home,e.p);
                if(rank>urgency) {raid=&e; urgency=rank;}
            }
        }
        auto owned=[&](S k){auto it=s.count.find(k);return it!=s.count.end() && it->second>0;};
        const bool stranded=!owned(f.factory) && !s.yards && !owned("SMCV");
        if(!rallyPoint.valid() || (!away && now%48==0)) rallyPoint=approach(home,target,7);
        // Keep a committed column fighting if a single ordinary intruder
        // already has two healthy local defenders. Both reserves stay home.
        int guards=0;
        if(battlePolicy && away && raid && raiders==1 && squadReady>=3 &&
           d2(home,squadCenter)>18*18 && !engineer(raid->type) &&
           !oneof(raid->type,{"YURI","YURIPR","MIND","BORIS","TANY","IVAN","DRON"})) {
            for(auto* t:sound) if(!orders.actors.contains(t->id) && d2(home,t->p)<=14*14 &&
                    d2(t->p,squadCenter)>64 && d2(t->p,raid->p)<=81 && compatible(*t,*raid)) ++guards;
        }
        const bool defend=raid && guards<2 && (decisionPolicy || !away || d2(home,squadCenter)<=18*18);
        // A strategic choice lasts eight callbacks. A single defensive
        // sample can hold reserves, but should not reverse a healthy push.
        const bool defensive=decisionPolicy && intent[3]==2 && !stranded && !defend;
        if(defensive && away) {
            if(defenseSince<0 || defenseTick+1!=now) defenseSince=now;
            defenseTick=now;
        } else defenseSince=-1;
        const bool danger=opposition>local || (squadReady<3 && squadReady<squadCore);
        // A narrow crossing can temporarily split two healthy tanks across
        // the six-cell core boundary. Close that gap locally before ordering
        // a retreat to base. Never count a distant replacement as support.
        Point join;
        if(field && away && !defend && !defensive && !stranded && !opposition &&
           available==1 && squadReady==1 && d2(home,squadCenter)>100) {
            int best=14*14+1;
            for(const auto* u:sound) {
                int r=d2(u->p,squadCenter);
                if(r<=36 || r>=best || d2(home,u->p)<=100 || orders.actors.contains(u->id) ||
                   (!capable(*u->raw,"march") && !capable(*u->raw,"attack_march"))) continue;
                best=r;
                join={(u->p.x+squadCenter.x)/2,(u->p.y+squadCenter.y)/2};
            }
        }
        if(!join.valid()) splitSince=-1;
        else if(splitSince<0) splitSince=now;
        bool closing=join.valid() && now-splitSince<10;
        // A healthy column in the field gives a defensive request one
        // extra strategic interval to persist. Danger still wins immediately.
        int hold=field && squadReady>=3 && d2(home,squadCenter)>16*16?16:8;
        const bool recall=defensive && away && (danger || now-defenseSince>=hold);
        if(recall || (decisionPolicy && away && !defend && available<2 && !closing)) {
            // Start one withdrawal interval on the transition. Repeated
            // defense decisions hold the line without extending the timer.
            away=false; squadCommittedUntil=squadWaiting=-1;
            regroupUntil=now+8;
        }
        // Keep a lone survivor from leading the next wave. Do not March a
        // replacement into the middle of a battle after the column collapses.
        if(away && !stranded && ((squadReady<2 && !closing) || (d2(home,squadCenter)>16*16 &&
                                    opposition>local*2+3 && d2(target,squadCenter)>49))) {
            away=false; squadCommittedUntil=-1; regroupUntil=now+30; squadWaiting=-1;
        }
        if(defend) {away=false; squadCommittedUntil=-1; squadWaiting=-1;}
        if(!away && !defend && !defensive && now>=regroupUntil) {
            if(available<2) squadWaiting=-1;
            else if(squadWaiting<0) squadWaiting=now;
            int age=squadWaiting<0 ? 0 : now-squadWaiting;
            int need=intent[3]==0?3:intent[3]==1?4:5;
            bool launch;
            if(decisionPolicy) {
                // Attack with three healthy tanks. A patient column waits for
                // a fourth tank, then releases after 80 controller callbacks.
                // An isolated pair can only move out on a clear approach.
                need=intent[3]==0 || age>=80 ? 3:4;
                if(stranded || (!opposition && age>=(intent[3]==0?48:160))) need=2;
                // Wait for a stronger first wave when more tanks are coming.
                // A working factory gets time to reinforce an isolated pair.
                if(field && !stranded && owned(f.factory) && !opposition) {
                    need=intent[3]==0 ? (age<48?4:3) : (age<80?5:age<120?4:3);
                    if(age>=200 && sound.size()==2) need=2;
                }
                launch=available>=need && orders.cap-int(orders.out.size())>=2 &&
                       (stranded || opposition<=local);
            } else {
                if(mechanized()) need=std::clamp(std::min(need,strength()),3,5);
                if(mechanized() && now>waveUntil && age<135)
                    need=std::max(need,std::min(6,strength()));
                if(age>=145 || now<=waveUntil) need=3;
                if(age>=225 && !opposition) need=2;
                launch=stranded || (available>=need && (opposition<=local+2 || age>=120));
            }
            if(launch) {
                away=true; squadCommittedUntil=now+320; squadWaiting=-1; goalUntil=-1;
            }
        }
        if(away) {
            // Search hypotheses rotate. Give the column time to cross to the
            // selected waypoint, refreshing immediately for a real contact.
            if(!squadGoal.valid() || now>=goalUntil || d2(squadCenter,squadGoal)<=25 ||
               (lastBase.valid() && (goalUntil-now<=42 || d2(squadGoal,target)>225))) {
                squadGoal=target;
                goalUntil=now+64;
            }
            if(d2(squadCenter,home)>14*14 && squadReady>=2) squadCommittedUntil=now+100;
        }
        const bool retreat=now<regroupUntil && !defend;
        const bool guardHome=defensive && !away;
        rollInfantry(s,orders,tanks,retreat,defend?raid:nullptr);
        squadPhase=defend?"defend":retreat?"regroup":away?"advance":"assemble";
        Point aim=defend?raid->p:away?squadGoal:rallyPoint;
        if(atlas && away && !defend && !retreat && !closing && !opposition && squadReady>=2) {
            // One route decision for the whole column. Local shots and
            // withdrawing wounded units still take precedence below.
            if(now>=nextRoute || d2(viaGoal,aim)>36 ||
               (columnVia.valid() && (!atlas->safe(columnVia) || d2(columnVia,squadCenter)<=16))) {
                viaGoal=aim;
                auto via=atlas->flank(squadCenter,aim);
                if(via.valid() && via!=columnVia) ++mapFlanks;
                columnVia=via;
                nextRoute=now+12;
            }
            if(columnVia.valid() && d2(columnVia,squadCenter)<=20*20) aim=columnVia;
        } else {columnVia={};nextRoute=-1;}
        Point reinforcement;
        if(away && !raid) {
            std::vector<const Unit*> rear;
            for(auto* t:sound)
                if(!orders.actors.contains(t->id) && d2(t->p,squadCenter)>64) rear.push_back(t);
            if(rear.size()>=2) {
                Point pair=cluster(rear,squadCenter,false);
                int members=0;
                for(auto* t:rear) members+=d2(t->p,pair)<=16;
                if(members>=2) reinforcement=pair;
            }
        }

        // A public attack offer can refer to a building on the far side
        // of the map. Do not mistake a pursuit order for a shot in range.
        // Travel in formation first, commit to the shared building on arrival.
        auto strategic=[&](const Unit& e) {
            return e.building() && (yard(e.type) || factory(e.type) ||
                (intent[2]==1 && refinery(e.type)) || oneof(e.type,{"NAMISL","GAWEAT","YAPPET"}));
        };
        auto dangerous=[&](const Unit& e){
            return armor(e.type) || armedDefense(e.type) ||
                oneof(e.type,{"TNKD","DRON","BFRT","GGI","YURI","YURIPR","CLEG","BORIS","TANY","SHK","IVAN"});
        };
        // Re-evaluate the selected role from current contacts. Never persist
        // a mobile target alias or pursue an aircraft with the ground column.
        auto objective=[&](const Unit& e) {
            if(!decisionPolicy || !e.p.valid() || e.hp<=0 || e.id.empty() || flying(e) ||
               oneof(e.type,{"SUB","BSUB","SQD","DLPH"})) return false;
            if(intent[2]==0) return yard(e.type) || factory(e.type) || mcv(e.type);
            if(intent[2]==1) return miner(e.type) || refinery(e.type);
            return e.fighter() && !scout(e.type) && d2(e.p,squadCenter)<=20*20;
        };
        bool crossing=away && squadReady>=2;
        if(crossing) {
            int best=-10000;
            const Unit* chosen=nullptr;
            for(const auto& e:s.foes) if(e.p.valid() && (strategic(e) || objective(e))) {
                int score=importance(e,intent[2])-dist(squadCenter,e.p)+
                    (d2(squadGoal,e.p)<=4 ? 20 : 0);
                if(objective(e)) score+=210;
                if(score>best) {best=score; aim=e.p; chosen=&e;}
            }
            if(chosen && chosen->building()) {squadGoal=aim; goalUntil=now+72;}
        }
        // Count legal shooters for each victim before choosing a single
        // shared target. Never split just because the nearest enemy differs.
        struct Victim {const Unit* e=nullptr; int guns=0, locked=0, close=0;};
        std::map<S,Victim> votes;
        std::map<S,std::vector<std::pair<const Unit*,const V*>>> shots;
        auto firingAt=[&](const Unit& t)->const Unit* {
            const auto& raw=*t.raw;
            if(!raw["canFireAtTarget"].boolean() && !raw["targetInRange"].boolean()) return nullptr;
            auto it=s.enemies.find(raw["target"].string());
            return it!=s.enemies.end() && compatible(t,*it->second) ? it->second : nullptr;
        };
        auto rescue=[&](const Unit& e) {
            return defend && engineer(e.type) && d2(e.p,home)<=64;
        };
        for(const auto* t:tanks) {
            const bool damaged=t->hp<(decisionPolicy?fit:25);
            if(orders.actors.contains(t->id) || retreat ||
                (damaged && !stranded && !defend && !(battlePolicy && d2(home,t->p)<=14*14))) continue;
            auto it=s.attacks.find(t->id);
            if(it==s.attacks.end()) continue;
            const Unit* firing=battlePolicy?firingAt(*t):nullptr;
            for(auto* a:it->second) {
                auto found=s.enemies.find((*a)["target"].string());
                if(found==s.enemies.end()) continue;
                const auto* e=found->second;
                if(!compatible(*t,*e) || flying(*e)) continue;
                int r=d2(e->p,t->p);
                bool front=d2(squadCenter,t->p)<=64;
                // Damaged reserves can fire locally. Never authorize a long
                // pursuit with a damaged tank as the second gun.
                if(battlePolicy && damaged && !stranded && r>25 &&
                   !(defend && engineer(e->type))) continue;
                if(firing && e!=firing && !rescue(*e)) {
                    if(r>36 || (dangerous(*firing) && !dangerous(*e))) continue;
                    if(dangerous(*firing) && firing->hp<=30 && e->hp>firing->hp) continue;
                }
                bool siege=front && crossing && strategic(*e) && d2(squadCenter,e->p)<=16*16;
                if(!siege && r>(front && (away || defend)?81:49)) continue;
                if(r>49 && d2(e->p,squadCenter)>90 && !e->building()) continue;
                if(front && crossing && !dangerous(*e) && !objective(*e) && !e->building() &&
                   !miner(e->type) && !mcv(e->type) && d2(squadCenter,aim)>64) continue;
                if(e->category=="infantry" && r>36 && !engineer(e->type) && !defend) continue;
                shots[t->id].push_back({e,a});
                if(!front || (battlePolicy && damaged && !stranded)) continue;
                auto& v=votes[e->id]; v.e=e; ++v.guns;
                v.locked+=(*t->raw)["target"].string()==e->id;
                if(battlePolicy && r<=36) ++v.close;
            }
        }
        auto value=[&](const Unit& e) {
            int score=importance(e,intent[2])+(100-e.hp);
            if(armor(e.type) || oneof(e.type,{"TNKD","DRON","BFRT","GGI","YURI","YURIPR"})) score+=215;
            if(armedDefense(e.type)) score+=155;
            if(defend && engineer(e.type)) score+=260;
            if(crossing && decisionPolicy) {
                // Prefer the selected goal when safe. Anti-armor threats that
                // can overwhelm the group at close range still take priority.
                if(objective(e)) score+=320;
                if(dangerous(e) && d2(squadCenter,e.p)<=36 && opposition>=local) score+=250;
            } else if(crossing && strategic(e)) score+=d2(squadCenter,e.p)<=100 || opposition<local ? 335:115;
            if(dangerous(e) && d2(squadCenter,e.p)<=36 && opposition>=local) score+=220;
            if(battlePolicy) {
                // Remove a nearby gun before chasing a structure or switching
                // the whole group to a fresh, full-health target.
                if(dangerous(e) && d2(squadCenter,e.p)<=49) {
                    score+=265;
                    if(e.hp<=30) score+=175;
                }
                if(defend && engineer(e.type) && d2(home,e.p)<=64) score+=430;
            }
            if(focusUntil>=now && d2(e.p,focusCell)<=2) score+=42;
            return score;
        };
        const Unit* focus=nullptr;
        int high=-10000;
        for(const auto& [id,v]:votes) {
            int score=value(*v.e)+std::min(5,v.guns)*53+v.locked*14-dist(v.e->p,squadCenter)*8;
            if(battlePolicy) score+=std::min(v.close,3)*85;
            if(score>high) {high=score;focus=v.e;}
        }
        if(focus) {focusCell=focus->p;focusUntil=now+5;}
        int slot=0;
        TerrainLookup land(s.view);
        for(const auto* t:tanks) {
            if(orders.actors.contains(t->id)) continue;
            const auto& u=*t->raw;
            const bool front=d2(t->p,squadCenter)<=64;
            const bool rejoin=away && !front &&
                ((reinforcement.valid() && d2(t->p,reinforcement)<=16) ||
                 (d2(t->p,home)>14*14 && d2(t->p,squadCenter)<=16*16));
            const bool reserve=away && !front && !rejoin;
            const bool wounded=t->hp<(decisionPolicy?fit:25) && !stranded && (!defend || battlePolicy);
            const V* hit=nullptr;
            int merit=-10000;
            for(auto [e,a]:shots[t->id]) {
                int r=d2(t->p,e->p);
                if(r>(decisionPolicy && !defend?49:81) && (e!=focus || votes.at(e->id).guns<2)) continue;
                if(battlePolicy && r>36 && !rescue(*e) &&
                   (!front || e!=focus || votes.at(e->id).guns<2)) continue;
                int score=value(*e)-r+(e==focus?750:0);
                if(score>merit) {merit=score;hit=a;}
            }
            if(hit) {
                if(u["target"].string()!=(*hit)["target"].string() ||
                   (!u["moving"].boolean() && !u["targetInRange"].boolean() && now%6==0))
                    orders.push(*hit);
                orders.actors.insert(t->id);
                continue;
            }
            // Reconcile unoffered shots with native auto-fire. Keep combat
            // running if another member already has the order it needs.
            auto* current=firingAt(*t);
            // Cover the withdrawal from a live firing position. Do not
            // redirect a healthy gun into a march while its own group has
            // local superiority. No new pursuit is authorized here.
            if(field && retreat && current && front && !wounded && squadReady>=2 &&
               opposition<=local && d2(t->p,current->p)<=36 && dangerous(*current)) {
                orders.actors.insert(t->id); continue;
            }
            if((!wounded || (battlePolicy && d2(home,t->p)<=14*14)) && !retreat && current &&
               (battlePolicy || !crossing || !front ||
                 dangerous(*current) || current->building())) {
                orders.actors.insert(t->id); continue;
            }
            Point p=wounded || retreat || guardHome ? home : reserve ?
                    (raid?raid->p:rallyPoint) : rejoin ? squadCenter : aim;
            // A healthy reserve already screening the base can stay there.
            // Do not keep sending it between the yard and the rendezvous.
            if((guardHome && !wounded && d2(t->p,home)<=81) ||
               (battlePolicy && wounded && d2(t->p,home)<=81)) p=t->p;
            if(!wounded && !retreat && front && focus && away && d2(t->p,focus->p)>49) p=focus->p;
            if(front && away && !wounded && !focus && d2(t->p,squadCenter)>16 &&
               dist(p,t->p)+3<dist(p,squadCenter)) p=squadCenter; // wait for the rear rank
            if(closing && !wounded && d2(t->p,squadCenter)<=14*14) p=join;
            int spread=slot++%9;
            Point dest{num(u["destinationX"],-1),num(u["destinationY"],-1)};
            bool moving=u["moving"].boolean();
            auto usable=[&](Point q) {
                if(!q.valid() || land.explored(q.x,q.y).kind==2) return false;
                auto failed=avoid.find({q.x,q.y});
                if(failed!=avoid.end() && failed->second>now) return false;
                return s.view["exploredTerrain"].is_array() || bool(ra_arena::cell_sample(s.view,q.x,q.y));
            };
            if(p.valid() && d2(t->p,p)>9 && !(moving && dest.valid() && d2(p,dest)<=16) &&
               (moving || !dest.valid() || d2(p,dest)>16 || now%7==0)) {
                Point q{p.x+spread%3-1,p.y+spread/3-1};
                if(!usable(q)) q=p;
                if(!usable(q)) q=approach(p,t->p,4);
                if(usable(q)) {
                    int i=int(orders.out.size());
                    bool attack=!wounded && !retreat && capable(u,"attack_march") &&
                        (!crossing || !front || !capable(u,"march") || d2(squadCenter,aim)<=49);
                    if(attack || capable(u,"march")) {
                        auto request=attack?ra_arena::request::attack_march(now,t->id,q.x,q.y):
                                            ra_arena::request::march(now,t->id,q.x,q.y);
                        if(orders.add(request,t->id)) pendingMoves[i]=q;
                    }
                }
            } else if(moving && p.valid() && d2(t->p,p)<=9 && dest.valid() &&
                      d2(dest,p)>36 && capable(u,"stop")) {
                orders.add(ra_arena::request::stop(now,t->id),t->id);
            }
            orders.actors.insert(t->id); // no individual fight() override
        }
    }
public:
    bool squads=false, armorStart=false;
    bool battlePolicy=false, fieldPolicy=false;
    S squadPhase="legacy";
    int squadCore=0,squadReady=0;
