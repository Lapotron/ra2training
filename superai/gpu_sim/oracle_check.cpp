#include "combat.cuh"
#include "economy.cuh"
#include <iostream>
int main() {
    using namespace warp;
    std::cout << depositValue(1,0) << ' ' << depositValue(1,1) << ' ' << HARV_CAPACITY << '\n';
    for (int i=1; i<TYPES; ++i) {
        auto u=stat(i);
        std::cout << u.hp << ' ' << u.cost << ' ' << u.build << ' ' << stageFrames(u.build)
                  << ' ' << u.speed << ' ' << u.range << ' ' << u.damage << ' ' << u.rof;
        for(int j=1;j<TYPES;++j) std::cout << ' ' << hit(i,j);
        std::cout << '\n';
    }
    int attacker,x,y;
    while(std::cin >> attacker >> x >> y)
        std::cout << reaches(stat(attacker).range,0,0,x,y) << '\n';
    return 0;
}
