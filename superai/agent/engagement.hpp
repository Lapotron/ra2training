// Shared combat rules for player-visible contacts. An advertised attack
// can be a legal command even if the actor has no effective weapon.
public:
    bool targetRules=false;
private:
    bool filterTargets() const {return targetRules || contactGuard || squads || spyGuard;}
    static bool flying(const Unit& e) {
        if(e.type=="SCHP" && (*e.raw)["deployed"].boolean()) return false;
        return e.aerial() || oneof(e.type,{"SHAD","SCHD","LUNR","HORNET","PDPLANE","SPYP","CMISL","V3ROCKET","DMISL"});
    }
    static bool airWeapon(const Unit& u) {
        if(u.type=="GGI") return (*u.raw)["deployed"].boolean();
        if(u.type=="SCHP") return !(*u.raw)["deployed"].boolean();
        if(u.type=="FV") return (*u.raw)["passengers"].array().empty();
        return oneof(u.type,{"APOC","HTK","FLAKT","YTNK","YAGGUN","NAFLAK","NASAM","AEGIS","HYD","CAOUTP",
                              "JUMPJET","LUNR","SHAD","HIND","SCHD","DISK"});
    }
    bool compatible(const Unit& u,const Unit& e) const {
        if(!e.p.valid() || e.hp<=0 || e.id.empty() || e.id==u.id) return false;
        if(dronePolicy && e.type=="DRON") return e.category=="vehicle" && droneGun(u);
        bool airborne=flying(e);
        if(scout(u.type)) return !airborne && e.category=="infantry" &&
            !oneof(e.type,{"BRUTE","YURIPR","MUMY"});
        // A landed aircraft or a changed passenger weapon can be confirmed by
        // the player's current firing state. Never chase one to test a guess.
        bool firing=(*u.raw)["target"].string()==e.id && (*u.raw)["canFireAtTarget"].boolean();
        if(airborne) return airWeapon(u) || firing;
        if(oneof(u.type,{"NASAM","NAFLAK","AEGIS"})) return false;
        if(e.building() && e.type!="YAREFN" &&
           oneof(u.type,{"DRON","DESO","YURI","MIND","YAPSYT","CAOS","PTROOP"})) return false;
        if(oneof(e.type,{"SQD","DLPH","SUB","BSUB"}) &&
           !oneof(u.type,{"SUB","BSUB","SQD","DLPH","DEST","ASW"})) return firing;
        return true;
    }
    Point dogPost() const {
        // Scout along a flank of the home approach after locating the base.
        // The dog is still free to intercept infantry and revealed spies.
        Point p=approach(home,center,7);
        Point flank{p.x-(p.y-home.y)/2,p.y+(p.x-home.x)/2};
        if(!flank.valid() || (lastBase.valid() && d2(flank,lastBase)<=25)) return home;
        return flank;
    }
    void preventChase(const State& s,Orders& orders) const {
        for(const auto& u:s.own) {
            if(u.building() || !u.fighter() || u.id.empty() || orders.actors.contains(u.id)) continue;
            const auto& raw=*u.raw;
            auto current=s.enemies.find(raw["target"].string());
            if(current==s.enemies.end() || compatible(u,*current->second) || !capable(raw,"stop")) continue;
            // Only interrupt an actual incompatible pursuit. A dog guarding a
            // friendly building has no matching hostile alias here.
            if(raw["moving"].boolean() || raw["mission"].string()=="Attack")
                orders.add(ra_arena::request::stop(s.tick,u.id),u.id);
        }
    }
    void coverColumn(const State& s,Orders& orders) const {
        // An Apocalypse has a separate anti-air weapon. Hold its position to
        // fire close shots without redirecting the ground column to the flyer.
        if(!s.count.contains("APOC")) return;
        for(const auto& u:s.own) if(u.type=="APOC" && u.hp>=30 && !orders.actors.contains(u.id)) {
            auto it=s.attacks.find(u.id);
            if(it==s.attacks.end()) continue;
            const V* shot=nullptr;
            int best=65;
            for(auto* offer:it->second) {
                auto e=s.enemies.find((*offer)["target"].string());
                if(e==s.enemies.end() || !flying(*e->second) || !compatible(u,*e->second)) continue;
                int r=d2(u.p,e->second->p);
                if(r<best) {shot=offer;best=r;}
            }
            if(!shot) continue;
            if((*u.raw)["target"].string()!=(*shot)["target"].string()) orders.push(*shot);
            else orders.actors.insert(u.id);
        }
    }
#include "drone_policy.hpp"
