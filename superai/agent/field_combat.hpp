// Included inside Strategy for mechanized Iraq. Aliases, targets and orders
// stay in this observation. Only a position and timing survive between ticks.
private:
    Point fieldCenter;
    int fieldReady=-1, fieldUntil=-1, fieldRecover=-1;
#ifdef FIELD_RESEARCH
    int holdLineUntil=-1, columnStarted=-1;
    Point coverMine;
    bool leaveColumn(int now,int near,int posture,bool sighted,int age) const {
        if (now<holdLineUntil || near<3) return false;
        // Distinct postures govern the size of a *grouped* force. An
        // aggressive push into unexplored ground still needs a scout screen.
        int need=posture==0?4:posture==1?6:8;
        if(!sighted) ++need;
        if(age>=260) need=std::max(4,need-2);
        return near>=need;
    }
#endif
#ifdef FIELD_RESERVE
    int lastWaveContact=-10000;
    bool firstColumnAway=false;
#endif

    // The same unit alias may mean something different next turn. A motionless
    // unit can still be recognized by its role and cell. Never cache an order.
    struct Attempt { Point goal; int last=-100, tries=0; };
    std::map<std::array<int,5>,Attempt> fieldTries;
    Attempt& progress(const State& s,const Unit& u,int role,Point goal) {
        // Keep the retry interval at a blocked origin even when scouting
        // rotates to another hypothesis. Captures may have multiple offers.
        auto& a=fieldTries[{role,u.p.x,u.p.y,role==3?goal.x:0,role==3?goal.y:0}];
        if (s.tick-a.last>36) a=Attempt{goal};
        else if (a.goal!=goal) {a.tries=0; a.goal=goal;}
        return a;
    }
    bool captureReady(const State& s,const Unit& u,Point goal) {
        const auto& a=progress(s,u,3,goal);
        return s.tick-a.last>=(a.tries<2?7:26);
    }
    void cleanTries(int tick) {
        std::erase_if(fieldTries,[tick](const auto& item){return tick-item.second.last>36;});
        std::erase_if(avoid,[tick](const auto& item){return tick>=item.second;});
    }

    static bool fieldTank(const Unit& u) {
        return u.p.valid() && !u.aerial() && armor(u.type) && u.type!="V3" && u.hp>=30;
    }
    static bool fieldAA(const Unit& u) {
        return antiAir(u.type) || oneof(u.type,{"APOC","NAFLAK","NASAM","YAGGUN"});
    }
    static bool fieldPriority(S t) {
#ifdef FIELD_DETECTION
        if (t=="MGTK") return true;
#endif
        return oneof(t,{"MIND","YURI","YURIPR","SREF","CLEG","GGI","BORIS","DESO","TANY","IVAN"});
    }
    static int fieldPower(const Unit& u) {
        if (u.aerial() || scout(u.type) || (!u.fighter() && !armedDefense(u.type))) return 0;
        int strength=u.type=="APOC"?7:armor(u.type) || fieldPriority(u.type) || u.building()?4:
            u.category=="infantry"?1:2;
        return u.hp<=30?(strength+1)/2:strength;
    }

    // The cached public rules report weapon reach in leptons. Limit pursuit
    // outside that envelope so a cheap contact cannot drag the column away.
    const V* fieldShot(const State& s,const Cache& cache,const Unit& u,Point goal,int objective,
                       bool push,bool defend,const std::map<S,int>& volley,const Unit*& victim) const {
        auto it=s.attacks.find(u.id);
        if (it==s.attacks.end()) return nullptr;
        const V* rule=cache.type(u.type);
        int range=rule?num((*rule)["primaryRange"]):0;
        int reach=range>0?std::clamp((range+255)/256,1,24):u.type=="V3"?16:scout(u.type)?2:6;
        const V& raw=*u.raw;
        const V* shot=nullptr;
        int best=-100000;
        for (auto* a:it->second) {
            auto found=s.enemies.find((*a)["target"].string());
            if (found==s.enemies.end()) continue;
            const Unit& e=*found->second;
            if (!e.p.valid() || (filterTargets() ? !compatible(u,e) : (e.aerial() && !fieldAA(u))) ||
                (scout(u.type) && e.category!="infantry")) continue;
            int d=dist(u.p,e.p);
            bool current=raw["target"].string()==e.id;
            bool close=d<=reach+1 || (current && raw["targetInRange"].boolean());
            bool lethal=fieldPriority(e.type);
#ifdef FIELD_DETECTION
            if (e.type=="MGTK" && !close) lethal=false;
#endif
            if (!close && !u.aerial()) {
                if (d>reach+(defend?6:push?4:2)) continue;
                if (!defend && !lethal && !armor(e.type) && dist(e.p,goal)>12) continue;
            }
            if (push && armor(u.type) && e.category=="infantry" && !lethal &&
                !current && dist(u.p,goal)>9) continue;
            int score=importance(e,objective)-4*d+(100-e.hp);
            if (close) score+=115;
            if (current) score+=42;
            if (lethal && d<=10) score+=290;
            if (e.aerial()) score+=350;
            if (e.category=="infantry" && oneof(u.type,{"HTK","DESO","FLAKT"})) score+=120;
            if (defend && !e.building()) score+=engineer(e.type)?360:115;
            if (u.type=="V3" || u.type=="ZEP") {
                if (e.building()) score+=270;
            } else if (close && armor(e.type)) score+=210;
            if (armedDefense(e.type) && (close || u.type=="V3")) score+=160;
            if (push && !defend) {
                if (objective==0 && (yard(e.type) || factory(e.type))) score+=175;
                if (objective==1 && (miner(e.type) || refinery(e.type))) score+=250;
                if (objective==2 && e.fighter()) score+=105;
            }
            // Prefer an ongoing volley up to a health-dependent quota, then
            // split remaining guns. A sole valid target can still be shot.
            if (auto focus=volley.find(e.id); focus!=volley.end()) {
                int shots=e.building()?9:e.category=="infantry"?2:std::max(1,(e.hp+24)/25);
#ifdef FIELD_DETECTION
                if (e.type=="MGTK") shots=std::max(1,(2*e.hp+66)/67);
#endif
                score+=focus->second<shots?110:-280;
            }
            if (score>best) { best=score; victim=&e; shot=a; }
        }
        return shot;
    }

    void fieldMove(const State& s,Orders& orders,const Unit& u,Point goal,int slot,
                   bool push,bool guard,bool withdraw) {
        const auto& raw=*u.raw;
        if (!goal.valid() || u.building() || u.category=="aircraft") return;
        if (!withdraw && !guard && !scout(u.type) && d2(u.p,goal)>49) {
            Point spread{goal.x+slot%3*2-2,goal.y+(slot/3)%3*2-2};
            if (spread.valid()) goal=spread;
        }
        auto clear=[&](Point p) {
            if (!p.valid()) return false;
            auto blocked=avoid.find({p.x,p.y});
            if (blocked!=avoid.end() && blocked->second>s.tick) return false;
            if (!u.aerial() && ra_arena::explored_cell_at(s.view,p.x,p.y).kind==2) return false;
            return s.view["exploredTerrain"].is_array() || bool(ra_arena::cell_sample(s.view,p.x,p.y));
        };
        if (!clear(goal)) {
            // Preserve the engine's pathfinder for unseen ground. Move the
            // endpoint inland when it is water or a previous march failed.
            Point alternative=approach(goal,u.p,4);
            if (!clear(alternative)) alternative=approach(goal,center,6);
            if (!clear(alternative)) return;
            goal=alternative;
        }
        bool moving=raw["moving"].boolean();
        Point dest{num(raw["destinationX"],-1),num(raw["destinationY"],-1)};
        bool aligned=dest.valid() && d2(dest,goal)<=16;
        if (moving && (aligned || (!withdraw && !guard && (s.tick+slot)%10))) return;
        if (!moving && aligned && s.tick%6) return;
        if (d2(u.p,goal)<=(push || guard?4:12) && !(moving && !aligned && withdraw)) return;
        bool track=!withdraw && !guard && !moving;
        auto& a=progress(s,u,scout(u.type)?1:2,goal);
        if (track && s.tick-a.last<9) return;
        if (track && a.tries>=2) {
            // Try a different scout hypothesis, or a short offset to get
            // the column around a blocked exit without changing its target.
            if (scout(u.type)) avoid[{goal.x,goal.y}]=s.tick+96;
            int sign=a.tries%2?1:-1;
            Point via=approach(u.p,goal,7);
            int dx=via.x-u.p.x, dy=via.y-u.p.y;
            via={via.x-sign*dy,via.y+sign*dx};
            if (clear(via)) goal=via;
            else if (scout(u.type)) return;
        }
        int index=int(orders.out.size());
        if (!withdraw && !scout(u.type) && capable(raw,"attack_march") && (guard || !fieldTank(u)))
            orders.add(ra_arena::request::attack_march(s.tick,u.id,goal.x,goal.y),u.id);
        else if (capable(raw,"march"))
            orders.add(ra_arena::request::march(s.tick,u.id,goal.x,goal.y),u.id);
        if (int(orders.out.size())>index) {
            pendingMoves[index]=goal;
            if (track) {a.last=s.tick; ++a.tries;}
        }
    }

#ifdef FIELD_ASSAULT
#include "assault.hpp"
#endif
#ifdef FIELD_RECON
#include "field_scout.hpp"
#endif
#ifdef FIELD_CRUSH
#include "field_crush.hpp"
#endif

    void fieldFight(State& s,Orders& orders,const Cache& cache,Intent intent,Point target,const Unit* danger) {
        if (s.tick%32==0) cleanTries(s.tick);
        std::vector<const Unit*> group, tanks;
        for (const Unit& u:s.own) {
            if (!u.p.valid() || u.id.empty() || (!u.fighter() && !u.building())) continue;
            if (fieldTank(u)) tanks.push_back(&u);
            if (!orders.actors.contains(u.id)) group.push_back(&u);
        }
        // Track the densest group of healthy tanks. The previous centre breaks
        // ties so a new build does not turn a committed assault around.
        int best=-100000, near=0;
        Point anchor=home;
        for (auto* u:tanks) {
            int neighbors=0;
            for (auto* v:tanks) neighbors+=d2(u->p,v->p)<=12*12;
            int rank=100*neighbors-std::min(90,dist(u->p,fieldCenter.valid()?fieldCenter:home));
            if (rank>best) { near=neighbors; anchor=u->p; best=rank; }
        }
        fieldCenter=anchor;
        int local=0, enemy=0, raiders=0, alarm=-100000;
        const Unit* raid=nullptr;
        for (const Unit& u:s.own) if (d2(u.p,anchor)<=13*13) local+=fieldPower(u);
        for (const Unit& e:s.foes) {
            if (!e.p.valid()) continue;
            if (d2(e.p,anchor)<=13*13) enemy+=fieldPower(e);
            if (!(e.fighter() || engineer(e.type)) || scout(e.type)) continue;
            int base=dist(e.p,home);
            bool mine=false;
            if (base>17 && base<38) for (const auto& u:s.own)
                if (miner(u.type) && d2(e.p,u.p)<=9*9) { mine=true; break; }
            if (base>17 && !mine && &e!=danger) continue;
            if (e.aerial() && !s.aa && !s.count["APOC"]) continue;
            ++raiders;
            int urgency=(engineer(e.type)?90:fieldPriority(e.type)?65:armor(e.type)?40:10)-base;
            if (urgency>alarm) { alarm=urgency; raid=&e; }
        }
        const bool desperate=(!s.yards && !s.count["SMCV"] && s.tick>40) ||
            (!s.count[f.miner] && s.credits<100 && s.tick>1050);
        const bool away=dist(home,anchor)>18;
        bool crisis=raid && (raiders>=3 || intent[3]==2) && !away;
        const bool collapse=near<2 || (away && enemy>=local*2+3);
        if (fieldUntil>=s.tick && collapse && !desperate) {
            fieldUntil=-1;
            fieldRecover=s.tick+48;
        }
        int threshold=std::clamp(2+dist(home,target)/50,3,5);
        if (s.tick>800) threshold=3;
        if (s.tick>1200 && local>=9) threshold=2;
        bool prepared=near>=threshold || (near>=3 && local>=18);
        if (!prepared || crisis || s.tick<fieldRecover) fieldReady=-1;
        else if (fieldReady<0) fieldReady=s.tick;
        // Keep the learned posture and opening's intended wave timing. Release
        // a group after a bounded wait if the enemy leaves the approach clear.
        int delay=intent[3]==0?0:intent[3]==2?100:62;
        if (desperate || (fieldReady>=0 && !collapse &&
            (s.tick<=waveUntil || s.tick-fieldReady>=delay))) {
            if (s.tick>fieldUntil) fieldUntil=s.tick+std::clamp(dist(anchor,target)*2+85,130,360);
        }
        bool pushing=fieldUntil>=s.tick && !crisis;
#ifdef FIELD_ASSAULT
        assaultPlan(s,intent,anchor,near,local,desperate,raid,raiders,target,crisis,pushing);
#endif
#ifdef WARP_TACTICS
        if (!desperate && !crisis && s.tick>=fieldRecover && s.tick>=assaultHold) {
            if (tacticalPosture==1 && near>=3 && !collapse) {
                pushing=true;
                fieldUntil=std::max(fieldUntil,s.tick+24);
            } else if (tacticalPosture==2 && away && enemy>=local) {
                pushing=false;
                fieldUntil=-1;
                fieldRecover=s.tick+12;
            }
        }
#endif
        int reserveTanks=0;
#ifdef FIELD_SWEEP
        if (sweepBegin>=0 && !desperate && !away) {
            // 6,144 frames in the reduced game correspond to 384 Arena
            // observations after selection. Never interrupt defense or a
            // committed crossing just because the column lost a vehicle.
            bool launch=int(tanks.size())>=sweepChoice.tanks || s.tick-sweepBegin>=384;
#ifdef FIELD_RESEARCH
            if(policyControl) {
                if(raid || crisis) holdLineUntil=s.tick+30;
                const bool recent=lastBase.valid() && s.tick-lastContact<160;
                // Retain a committed wave through subsequent policy samples.
                // Interrupt it when the alarm or recovery logic fires.
                launch=(columnStarted>=0 && s.tick-columnStarted<100 && near>=3 &&
                        s.tick>=holdLineUntil) ||
                       leaveColumn(s.tick,near,intent[3],recent,s.tick-sweepBegin);
            }
#endif
            pushing=launch && !raid && !crisis && !collapse &&
                s.tick>=fieldRecover && s.tick>=assaultHold;
#ifdef FIELD_RESEARCH
            if(policyControl) {
                if(!pushing) columnStarted=-1;
                else if(columnStarted<0) columnStarted=s.tick;
            }
#endif
            fieldUntil=pushing?s.tick+std::clamp(dist(anchor,target)*2+85,130,360):-1;
        }
#endif
#ifdef FIELD_RESERVE
        // Long approaches let opposing columns pass each other outside sight.
        // Cover the first inbound wave and leave two tanks close to the miners.
        if (raid && (raiders>=2 || armor(raid->type))) lastWaveContact=s.tick;
        const bool longApproach=dist(home,center)>=35 || dist(home,target)>=68;
        if (longApproach && !desperate && !away && !crisis) {
            const bool counter=s.tick-lastWaveContact>=15 && s.tick-lastWaveContact<155;
            if (!firstColumnAway && s.tick<1040 && near<8 && !(counter && near>=5)) {
                pushing=false;
                fieldUntil=-1;
            } else if (counter && near>=5 && s.tick>=fieldRecover && s.tick>=assaultHold) {
                pushing=true;
                fieldUntil=std::max(fieldUntil,s.tick+230);
            }
        }
        if (pushing && away) firstColumnAway=true;
        if (longApproach && pushing && !desperate && !raid && tanks.size()>=5) {
            std::stable_sort(group.begin(),group.end(),[&](auto* a,auto* b) {
                return d2(a->p,home)<d2(b->p,home);
            });
            reserveTanks=2;
        }
#endif
        Point gather=approach(home,target,8);
#ifdef FIELD_RESEARCH
        if (policyControl && !desperate) {
            // Keep a small home screen on the threatened ore route. Recompute
            // from current units instead of storing aliases across observations.
            if(raid) holdLineUntil=s.tick+30;
            int score=-1;
            Point lane;
            for(const auto& m:s.own) if(miner(m.type) && m.p.valid() && d2(home,m.p)<=24*24) {
                int value=dist(home,m.p);
                if(raid) value+=100-std::min(100,dist(m.p,raid->p)*3);
                if(value>score) {score=value;lane=m.p;}
            }
            if(lane.valid()) coverMine=approach(lane,raid?raid->p:target,3);
            else coverMine=gather;
            if(pushing && !raid && dist(home,target)>=35) {
                std::stable_sort(group.begin(),group.end(),[&](const Unit* a,const Unit* b) {
                    return d2(a->p,coverMine)<d2(b->p,coverMine);
                });
                reserveTanks=away?2:std::clamp(int(tanks.size())-4,0,2);
            }
        }
#endif
        if (raid) std::stable_sort(group.begin(),group.end(),[&](auto* a,auto* b) {
            return d2(a->p,raid->p)<d2(b->p,raid->p);
        });
        int guards=0, slot=0, dog=0;
        std::map<S,int> volley;
#ifdef FIELD_DETECTION
        // Include the early response in this observation's focus-fire quota.
        if (std::any_of(s.foes.begin(),s.foes.end(),[](const Unit& e){return e.type=="MGTK";})) {
            for (const auto& u:s.own) if (orders.actors.contains(u.id) && oneof(u.type,{"HTNK","APOC"})) {
                auto it=s.attacks.find(u.id);
                if (it==s.attacks.end()) continue;
                for (const auto* a:it->second) if (std::find(orders.out.begin(),orders.out.end(),
                    (*a)["id"].string())!=orders.out.end()) {
                    volley[(*a)["target"].string()]+=u.type=="APOC"?2:1;
                    break;
                }
            }
        }
#endif
#ifdef FIELD_CRUSH
        const Unit* crossing=fieldCrush(s,orders,group,raid);
#endif
        for (auto* unit:group) {
#ifdef FIELD_CRUSH
            if (unit==crossing) continue;
#endif
            if (int(orders.out.size())>=orders.cap) break;
            const Unit& u=*unit;
            const V& raw=*u.raw;
            const bool scoutDog=scout(u.type);
            if (u.category=="aircraft" && (raw["reloading"].boolean() || num(raw["ammo"],1)==0)) continue;
            bool guard=raid && (filterTargets()?compatible(u,*raid):(!raid->aerial() || fieldAA(u))) && (!scoutDog || raid->category=="infantry")
                && (crisis || (guards<raiders+1 && dist(u.p,raid->p)<=23));
            if (guard && !u.building() && !scoutDog) ++guards;
            bool retreat=!guard && !desperate && !u.aerial() && !scoutDog && !u.building() &&
                ((u.hp<28 && dist(u.p,home)>12) || s.tick<fieldRecover);
            bool lagging=pushing && !desperate && dist(u.p,anchor)>18;
            int peers=0;
            if (lagging) for (auto* v:tanks) peers+=d2(v->p,u.p)<=12*12;
            bool wait=lagging && peers<2 && dist(home,u.p)<=17 && away;
            bool screen=reserveTanks>0 && fieldTank(u) && dist(home,u.p)<=17;
            if (screen) {
                wait=true;
                --reserveTanks;
            }
            bool advance=!guard && !retreat && (scoutDog || u.aerial() || (pushing && !wait));
            Point goal=guard?raid->p:retreat?home:!advance?gather:lagging?anchor:target;
#ifdef FIELD_RESEARCH
            if(policyControl && screen && !retreat && !guard && coverMine.valid()) goal=coverMine;
#endif
            if (scoutDog && !guard) goal=lastBase.valid()?(filterTargets()?dogPost():target):search(s.view,cache,dog++%3);
            if (advance && !lagging && !desperate && !scoutDog && !u.aerial() && !fieldTank(u))
                goal=u.type=="V3"?approach(target,anchor,12):approach(anchor,home,3);
            const Unit* victim=nullptr;
            const V* shot=retreat?nullptr:fieldShot(s,cache,u,goal,intent[2],advance,guard,volley,victim);
            if (shot) {
                bool engaged=raw["target"].string()==victim->id &&
                    (raw["targetInRange"].boolean() || raw["moving"].boolean() || s.tick%8);
                if (engaged || orders.push(*shot)) ++volley[victim->id];
            } else if (retreat || !raw["canFireAtTarget"].boolean()) {
#ifdef FIELD_RECON
                if (scoutDog && !guard && !lastBase.valid()) {
                    fieldScout(s,orders,cache,u,goal,(dog-1)%3);
                    ++slot;
                    continue;
                }
#endif
                fieldMove(s,orders,u,goal,slot++,advance,guard,retreat);
            }
        }
    }
