#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include "warp_weights.hpp"

namespace skirmish {
// The unmasked indices 0-2 and 3-5 are the three legal postures and targets.
// Inputs already use the same scaling as the PyTorch inference path.
inline std::array<float,6> forward(const float* x) {
    auto dense=[](float* out,int n,const float* w,const float* b,const float* input,int k,bool silu) {
        for(int j=0;j<n;++j) {
            float z=b[j];
            for(int i=0;i<k;++i) z+=w[j*k+i]*input[i];
            out[j]=silu ? z/(1.0f+std::exp(-z)) : z;
        }
    };
    float a[128],b[128];
    std::array<float,6> y{};
    dense(a,128,W0,B0,x,32,true);
    dense(b,128,W1,B1,a,128,true);
    dense(y.data(),6,W2,B2,b,128,false);
    return y;
}
}
