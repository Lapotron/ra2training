#pragma once
#include "ra_arena_bot.hpp"
#include <algorithm>
#include <iterator>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

// RA Arena has no resign action. Use only sell actions offered on this tick
// and let the engine adjudicate Short Game. Intended for solo Iraq skirmishes.
class ShortGame {
    using V = ra_arena::Value;
    using S = std::string_view;
    using Orders = std::vector<std::string>;
    static constexpr std::int64_t grace = 480;
    std::int64_t since = -1, last = -1, cash = -1;
    static bool expendable(S type) {
        // Preserve unknown or captured assets, income-generating tech, all
        // production buildings, special weapons and anything able to redeploy.
        constexpr S passive[] = {"NAPOWR","NAREFN","NARADR","NATECH","NANRCT","NAINDP",
            "NADEPT","NAWALL","NALASR","NAFLAK","TESLA","NABNKR"};
        return std::find(std::begin(passive), std::end(passive), type) != std::end(passive);
    }
    static Orders plan(const V& v) {
        for (S key : {"units","production","superweapons"})
            if (!v[key].is_array() || v[key].size()) return {};
        if (v["allies"].size() || !v["actions"].is_array()) return {};
        const auto& buildings=v["buildings"].array();
        auto limit=v["maxOrdersPerStep"].integer(0);
        if (buildings.empty() || limit<1 || buildings.size()>static_cast<size_t>(std::min<std::int64_t>(128,limit)))
            return {};
        for (const auto& a:v["actions"].array()) {
            auto k=a["kind"].string();
            if (k=="produce" || k=="place" || k=="deploy" || k=="undeploy" ||
                k=="attack" || k=="unload" || k=="resume" || k=="superweapon") return {};
        }
        Orders orders;
        size_t bytes=80;
        for (const auto& b:buildings) {
            auto type=b["type"].string(), unit=b["id"].string();
            if (unit.empty() || !expendable(type) || b["underConstruction"].boolean() ||
                b["canFireAtTarget"].boolean() || b["targetInRange"].boolean() ||
                b["cargo"].size()) return {};
            const auto& actions=v["actions"].array();
            const auto sale=std::find_if(actions.begin(),actions.end(),[&](const auto& a) {
                return a["kind"].string()=="sell" && a["unit"].string()==unit &&
                       a["type"].string()==type && a["category"].string()=="building";
            });
            if (sale==actions.end()) return {};
            auto id=(*sale)["id"].string();
            bytes+=id.size()+3;
            if (id.empty() || bytes>16384 || std::find(orders.begin(),orders.end(),id)!=orders.end())
                return {};
            orders.emplace_back(id);
        }
        return orders;
    }
public:
    Orders tick(const V& v) {
        auto now=v["frame"].integer(-1), credits=v["economy"]["credits"].integer(-1);
        auto orders=plan(v);
        // Missing observations and new income both restart the timer. The
        // local arena profile asks for orders once every 16 simulation frames.
        if (now<0 || credits<0 || orders.empty()) {since=-1; return {};}
        if (since<0 || now!=last+16 || credits>cash) since=now;
        cash=credits;
        last=now;
        if (now-since<grace) return {};
        since=-1;
        return orders;
    }
};
