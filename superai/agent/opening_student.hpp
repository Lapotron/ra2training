#pragma once
#include "features.hpp"

// A one-shot, player-visible opportunity. Only the economy scores can change.
// The normal budget and emergency-defense checks still decide which orders fit.
class OpeningStudent {
    bool closed=false;
public:
    bool use(const ra_arena::Value& v,const policy::Observation& s) {
        if(closed) return false;
        if(s.x[8]>.25f || s.x[13]>.25f || s.x[15]>0) closed=true;
        if(closed || s.x[8]<.15f || s.x[13]<.15f || s.x[14]<=0) return false;
        for(const auto& b:v["buildings"].array())
            if(b["type"].string()=="NARADR") {closed=true;return false;}
        const auto& funds=v["economy"];
        auto spare=funds["powerOutput"].integer()-funds["powerDrain"].integer();
        if(spare<0 || spare>=50 || funds["credits"].integer()<1700 ||
           !v["production"].array().empty()) return false;
        for(const auto& a:v["actions"].array()) {
            if(a["kind"].string()=="produce" && a["type"].string()=="HARV") {
                closed=true;
                return true;
            }
        }
        return false;
    }
};
