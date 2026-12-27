#pragma once
#include "ra_arena_bot.hpp"
#include <array>
#include <cstdint>

// A callback-local sparse view. The backing table stores indices only, never
// borrowed values or player information between observations. Scan up to the
// first match on demand. Any later query can resume where the scan stopped.
class TerrainLookup {
    using V=ra_arena::Value;
    const V& view;
    struct Scratch {
        std::array<std::uint64_t,512*512> entries{};
        std::uint32_t serial=0;
    };
    static Scratch& table() { static thread_local Scratch data; return data; }
    std::array<int,512> rows;
    std::size_t scanned=0;
    std::uint32_t generation=0;
    bool mapped=false;
    bool single=true;
    static bool valid(int x,int y) {return unsigned(x)<512 && unsigned(y)<512;}
public:
    explicit TerrainLookup(const V& source):view(source) {}

    ra_arena::ExploredCell explored(int x,int y) {
        if(!valid(x,y)) return ra_arena::explored_cell_at(view,x,y);
        const auto& list=view["exploredTerrain"].array();
        if(!mapped) {
            rows.fill(0);
            int n=0;
            for(const V& span:list) {
                ++n;
                auto row=span["y"].integer(-1);
                if(row>=0 && row<512) rows[row]=rows[row] ? -1 : n;
            }
            mapped=true;
        }
        int i=rows[y];
        if(i<0) return ra_arena::explored_cell_at(view,x,y); // multiple spans
        if(!i) return {};
        const auto& row=list[static_cast<std::size_t>(i-1)];
        const auto offset=std::int64_t(x)-row["x"].integer(512);
        const auto cells=row["cells"].string();
        if(offset<0 || static_cast<std::size_t>(offset)>=cells.size()) return {};
        return ra_arena::decode_explored_cell(cells[static_cast<std::size_t>(offset)]);
    }

    const V* sample(int x,int y) {
        if(!valid(x,y)) return nullptr;
        const auto& cells=view["terrain"].array();
        // A lone, short outbound check is cheaper as a direct lookup. Only
        // pay for the index when a second query actually arrives.
        if(single) {
            single=false;
            for(const auto& cell:cells)
                if(cell["x"].integer(-1)==x && cell["y"].integer(-1)==y) return &cell;
            return nullptr;
        }
        auto& index=table();
        if(!generation || generation!=index.serial) {
            if(!++index.serial) { index.entries.fill(0); ++index.serial; }
            generation=index.serial;
            scanned=0;
        }
        std::uint64_t prior=index.entries[y*512+x];
        if((prior>>32)==generation) return &cells[static_cast<std::uint32_t>(prior)];
        while(scanned<cells.size()) {
            auto i=scanned++;
            const auto& cell=cells[i];
            auto cx=cell["x"].integer(-1), cy=cell["y"].integer(-1);
            if(cx<0 || cx>=512 || cy<0 || cy>=512) continue;
            auto& entry=index.entries[cy*512+cx];
            if((entry>>32)!=generation) entry=(std::uint64_t(generation)<<32)|i;
            if(cx==x && cy==y) return &cell;
        }
        return nullptr;
    }
};
