#pragma once
#include "ra_arena_bot.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>

namespace policy {
using ra_arena::Value;
using Input = std::array<float, 32 + 64*8 + 4*32*32>;
using Mask = std::array<float,12>;
using Intent = std::array<int,4>;

inline bool harvester(std::string_view t) {
    return t == "HARV" || t == "CMIN" || t == "SMIN" || t == "YAREFN";
}

// Fixed input layout v1. No controller IDs, map names, seeds or seat indices.
struct Observation {
    Input x{};
    Mask mask{};
    explicit Observation(const Value& v, bool prioritize=false) {
        const auto& econ = v["economy"];
        x[0] = float(v["frame"].integer()) / 30000.f;
        x[1] = float(econ["credits"].integer()) / 5000.f;
        x[2] = float(econ["powerOutput"].integer()) / 1000.f;
        x[3] = float(econ["powerDrain"].integer()) / 1000.f;
        x[4] = float(v["production"].size()) / 4.f;
        x[5] = float(v["superweapons"].size());
        x[6] = float(v["neutralBuildings"].size()) / 8.f;
        x[7] = float(v["terrain"].size()) / 1000.f;
        for (auto& p : v["players"].array()) {
            auto nation = p["country"].string();
            int offset = p["own"].boolean() ? 26 : 29;
            if (nation == "YuriCountry") x[offset+2] = 1;
            else if (nation=="Arabs" || nation=="Russians" || nation=="Africans" ||
                     nation=="Confederation") x[offset+1] = 1;
            else if (!nation.empty()) x[offset] = 1;
        }
        // The arena exposes logical diamond coordinates. Normalize to the
        // public central rally, retaining the same scale for all channels.
        float cx = std::max(1.f, float(v["rally"][size_t(0)].integer(90)));
        float cy = std::max(1.f, float(v["rally"][size_t(1)].integer(90)));
        auto plot = [&](int ch, float u, float w, float amount) {
            int col = std::clamp(int(u*16),0,31), row = std::clamp(int(w*16),0,31);
            float& pix=x[544 + ch*1024 + row*32 + col];
            pix=std::min(1.f,pix+amount);
        };
        int friendly=0, contacts=0;
        std::array<float,64> priority{};
        bool combat=false, mobileEnemy=false, enemyMiner=false;
        auto add = [&](const Value& obj, bool foe) {
            auto t=obj["type"].string(), c=obj["category"].string();
            bool building=c=="building", mining=harvester(t);
            bool air=c=="aircraft" || t=="ORCA" || t=="DISK" || t=="ZEP" || t=="ROCK";
            bool armor=t=="HTNK" || t=="MTNK" || t=="LTNK" || t=="APOC";
            float u=float(obj["x"].integer())/cx, w=float(obj["y"].integer())/cy;
            float hp=float(obj["health"].integer(100))*.01f;
            int b=foe?17:8;
            x[b + (mining?0:building?1:air?2:c=="infantry"?3:4)] += .1f;
            if (armor) x[b+5]+=.1f;
            if (t=="GAWEAP" || t=="NAWEAP" || t=="YAWEAP") x[b+6]+=.33f;
            if (t=="GATECH" || t=="NATECH" || t=="YATECH") x[b+7]=1;
            x[b+8]+=(1-hp)*.1f;
            if (foe) {
                enemyMiner |= mining;
                mobileEnemy |= !building && !mining;
            } else combat |= !building && !mining && t!="SMCV" && t!="AMCV" && t!="PCV";
            plot(foe?1:0,u,w,.25f+.25f*hp);
            int i = foe?contacts++:friendly++;
            int base=foe?32:0;
            if (prioritize) {
                // Retain the most consequential contacts. Global counts and planes include everyone.
                float score=1+float(armor)*5+float(air)*4+float(mining)*3+float(building)*2;
                if (t=="YURI" || t=="MIND" || t=="YURIPR" || t.ends_with("CNST") || t.ends_with("WEAP")) score+=7;
                if (i>=32) {
                    auto first=priority.begin()+base;
                    auto worst=std::min_element(first,first+32);
                    if (*worst>=score) return;
                    i=int(worst-first);
                }
                priority[base+i]=score;
            } else if (i>=32) return;
            auto dst=x.data()+32+(i+base)*8;
            std::array<float,8> row={foe?-1.f:1.f, u-1, w-1, hp,
                float(building), float(mining), float(air), armor?1.f:c=="infantry"?-1.f:0.f};
            std::copy(row.begin(),row.end(),dst);
        };
        for(auto& o:v["buildings"].array()) add(o,false);
        for(auto& o:v["units"].array()) add(o,false);
        for(auto& o:v["enemies"].array()) add(o,true);
        for(auto& o:v["terrain"].array()) {
            float u=float(o["x"].integer())/cx, w=float(o["y"].integer())/cy;
            plot(3,u,w,.1f);
            if (o["kind"].integer()==5) plot(2,u,w,o["gems"].boolean()?.5f:.2f);
        }
        mask.fill(1);
        if (!enemyMiner) mask[7]=0;
        if (!mobileEnemy) mask[8]=0;
        if (!combat) { mask[9]=0; mask[11]=0; }
    }
};
}
