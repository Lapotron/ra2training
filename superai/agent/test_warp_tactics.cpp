#define CHECK_SKIRMISH
#include "warp_tactics.hpp"
#include <iostream>
int main() {
    float err=0;
    for(int i=0;i<12;++i) {
        auto y=skirmish::forward(skirmish::probe+i*32);
        for(int j=0;j<6;++j) {
            if(!std::isfinite(y[j])) return 1;
            err=std::max(err,std::abs(y[j]-skirmish::expected[i*6+j]));
        }
    }
    std::cout<<"Skirmish deployment max logit error "<<err<<'\n';
    return err>0.0002f;
}
