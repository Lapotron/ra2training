// Standalone player-visible Strategy::act fixtures. No game installation.
#include "strategy.hpp"
#include <cstdlib>
#include <iostream>

namespace {
using std::string;
using std::to_string;
using Orders=std::vector<string>;
enum class Case { Plain, Dry, NearlyDry, Blocked, Cliff, Zone, Gap, Fog, Danger,
                  NoTrack, Entrance, Crowded, NoSites, OreOnly, Compact, Far, Bypass };

void expect(bool ok,const char* message) {
    if(!ok) {std::cerr<<"FAILED: "<<message<<'\n';std::exit(1);}
}

Orders sample(Strategy& bot, Case variant=Case::Plain, int ox=42,int oy=40,int tick=0) {
    auto point=[&](int x,int y) {
        return R"("x":)"+to_string(ox+x)+R"(,"y":)"+to_string(oy+y);
    };
    // Two legal foundation offers. The ordinary field has nine full
    // cells and the high-value field has only two at a similar distance.
    string terrain;
    for(int y=-9;y<=12;++y) for(int x=-3;x<=17;++x) {
        bool barrier=x==6 && y>=1;
        if(variant==Case::Gap && barrier) continue;
        bool ore=x>=7 && x<=9 && y>=-5 && y<=-3;
        int gx=variant==Case::Far?15:7;
        bool gem=x>=gx && x<=gx+1 && y==7;
        int amount=gem?480:ore?240:0;
        if(gem && variant==Case::Dry) amount=0;
        if(gem && variant==Case::NearlyDry) amount=10;
        bool blocked=(x>=0 && x<=3 && y>=0 && y<=3) ||
                     (variant==Case::Blocked && barrier) ||
                     (variant==Case::Bypass && barrier && y==7) ||
                     (variant==Case::Entrance && x==4 && y==7) ||
                     (variant==Case::Crowded && x==4 && (y==6 || y==8));
        if(!terrain.empty()) terrain+=",";
        terrain+="{"+point(x,y)+R"(,"kind":)"+to_string(ore||gem?5:0);
        if(gem) terrain+=R"(,"gems":true)";
        if(variant!=Case::Compact) {
            terrain+=R"(,"ore":)"+to_string(amount);
            terrain+=R"(,"passable":)"+to_string(variant==Case::NoTrack && barrier?1:3);
            if(blocked) terrain+=R"(,"obstructed":true)";
            if(variant==Case::Cliff && barrier) terrain+=R"(,"height":4)";
            else terrain+=R"(,"height":0)";
            if(variant==Case::Zone)
                terrain+=(x>=6 && y>=1)?R"(,"zones":[1,2])":R"(,"zones":[1,1])";
        }
        terrain+="}";
    }
    string row=R"({"tick":)"+to_string(tick)+R"(,"maxOrdersPerStep":2,"rally":[90,90],
        "economy":{"credits":0},"buildings":[{"type":"NACNST","category":"building","id":"yard",)"+
        point(0,0)+R"(}],"production":[{"type":"NAREFN","category":"building","state":"ready"}],
        "terrain":[)"+terrain+R"(],"actions":[)";
    if(variant!=Case::NoSites) {
        row+=R"({"id":"north","kind":"place","type":"NAREFN","category":"building",)"+point(0,-5)+"}";
        if(variant!=Case::OreOnly)
            row+=R"(,{"id":"south","kind":"place","type":"NAREFN","category":"building",)"+point(0,6)+"}";
    }
    row+="]";
    if(variant==Case::Fog) row+=R"(,"exploredTerrain":[{"cells":"55",)"+point(7,7)+"}]";
    if(variant==Case::Danger)
        row+=R"(,"enemies":[{"id":"tank","category":"vehicle","type":"MTNK",)"+point(14,7)+"}]";
    if(tick==1) row+=R"(,"orderResults":[{"tick":0,"index":0,"status":"refused"}])";
    auto view=ra_arena::detail::parser(row+"}").run();
    return bot.act(view,ra_arena::MatchCache{},{0,0,0,1});
}
}

int main() {
    Strategy legacy,bot;
    legacy.fieldDocks=bot.fieldDocks=true;
    bot.gemPolicy=true;
    const Orders ordinary{"north"},gems{"south"};
    expect(sample(legacy)==ordinary,"default kept density scoring");
    Strategy refusal=bot;
    expect(sample(refusal)==gems,"short gem trips beat a large ordinary field");
    expect(sample(refusal,Case::Plain,42,40,1)==ordinary,"respect refused site cooldown");
    expect(sample(bot,Case::Plain,315,286,7)==gems,"translated visible deposits");
    expect(sample(bot,Case::Compact,12,12)==gems,"compact observations without ore extension");
    expect(sample(bot,Case::Bypass)==gems,"short safe detour around one obstacle");
    expect(sample(bot,Case::Dry)==ordinary,"empty resource tiles");
    expect(sample(bot,Case::NearlyDry)==ordinary,"remaining credits matter");
    expect(sample(bot,Case::Far)==ordinary,"long haul cancels gem advantage");
    expect(sample(bot,Case::Blocked)==ordinary,"wall excludes shortcut");
    expect(sample(bot,Case::Cliff)==ordinary,"no cliff shortcuts");
    expect(sample(bot,Case::Zone)==ordinary,"conflicting visible crusher zones");
    expect(sample(bot,Case::Gap)==ordinary,"no route through missing samples");
    expect(sample(bot,Case::Fog)==ordinary,"no fogged resources");
    expect(sample(bot,Case::NoTrack)==ordinary,"tracked movement required");
    expect(sample(bot,Case::Danger)==ordinary,"safe queue, exposed gems");
    expect(sample(bot,Case::Entrance)==ordinary,"blocked eastern queue");
    expect(sample(bot,Case::Crowded)==ordinary,"avoid a one-cell loading lane");
    expect(sample(bot,Case::OreOnly)==ordinary,"only the current offers");
    expect(sample(bot,Case::NoSites).empty(),"do not create a placement order");
    std::cout<<"Gem placement tests passed\n";
}
