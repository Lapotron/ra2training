#pragma once

#include "strategy.hpp"
#include <array>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// Local training diagnostic. Each fork sees exactly the same player-visible
// callbacks as the real actor until its first different output. No hypothetical
// order ever reaches the host, and only strategy state survives between ticks.
class IntentTrace {
    using Choice = std::array<int,4>;
    struct Fork {
        Strategy brain;
        Choice choice;
        unsigned bit;
        Fork(const Strategy& initial, Choice alternate, unsigned head)
            : brain(initial), choice(alternate), bit(1u << head) {
            brain.traceGems=false; // Only measure pickups for the actor that actually plays.
        }
    };
    std::ofstream stream;
    std::vector<Fork> forks;
    Choice chosen{};
    unsigned active=0;
    int nextTick=0, remaining=0;

public:
    void open(const std::string& path) {
        if (stream.is_open()) throw std::logic_error("Intent trace already open");
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream.open(path,std::ios::app | std::ios::binary | std::ios::ate);
        if (stream.tellp()!=0) throw std::runtime_error("Refusing to append to a previous intent trace");
        forks.reserve(8);
        stream<<"tick,frame,a0,a1,a2,a3,active\n"<<std::flush;
    }

    void begin(const Strategy& initial, const Choice& intent, const std::array<float,12>& mask, int tick) {
        if (!stream.is_open()) return;
        if (tick!=nextTick || tick%8!=0 || remaining)
            throw std::logic_error("Nonconsecutive intent decisions");
        for (float v:mask)
            if (v!=0.f && v!=1.f) throw std::invalid_argument("Invalid intent support");
        forks.clear();
        for (unsigned h=0;h<4;++h) {
            if (intent[h]<0 || intent[h]>2 || !mask[3*h+intent[h]])
                throw std::invalid_argument("Chosen intent outside legal support");
            for (int action=0;action<3;++action) {
                if (intent[h]==action || !mask[3*h+action]) continue;
                auto alternate=intent;
                alternate[h]=action;
                forks.emplace_back(initial,alternate,h);
            }
        }
        chosen=intent;
        active=0;
        nextTick=tick;
        remaining=8;
    }

private:
    void observeIndexed(const ra_arena::Value& v, const ra_arena::MatchCache& cache,
                        const std::vector<std::string>& actual,bool forcedSale,
                        const Strategy::ObservationIndex* shared) {
        if (!stream.is_open()) return;
        auto frame=v["frame"].integer(-1);
        if (!remaining || v["tick"].integer(-1)!=nextTick || frame!=16LL*nextTick)
            throw std::logic_error("Missing or out-of-order intent observation");
        // The actor's view dies at the end of this callback. Index it only
        // when at least one head still needs a counterfactual comparison.
        std::optional<Strategy::ObservationIndex> input;
        for (auto& f:forks) {
            if (active & f.bit) continue;
            if(!shared) shared=&input.emplace(v);
            auto counts=shared->count;
            // ShortGame overrides every policy equally. Advance the fork's
            // private memory, but a sale cannot prove any intent influential.
            auto alternative=f.brain.actIndexed(*shared,counts,cache,f.choice);
            if (!forcedSale && alternative!=actual) active|=f.bit;
        }
        // Flush every step because the worker may terminate mid-decision.
        stream<<nextTick<<','<<frame;
        for (int action:chosen) stream<<','<<action;
        stream<<','<<active<<'\n'<<std::flush;
        ++nextTick;
        if (!--remaining) forks.clear();
    }
public:
    // Kept for callers that already used Strategy::act on the current view.
    void observe(const ra_arena::Value& v, const ra_arena::MatchCache& cache,
                 const std::vector<std::string>& actual, bool forcedSale=false) {
        observeIndexed(v,cache,actual,forcedSale,nullptr);
    }

    // Stack-only index for the real actor plus all alternate strategies.
    // This object must stay inside one tick, with v and cache still alive.
    class Callback {
        IntentTrace& trace;
        const ra_arena::MatchCache& cache;
        Strategy::ObservationIndex input;
    public:
        Callback(IntentTrace& owner,const ra_arena::Value& v,const ra_arena::MatchCache& c)
            : trace(owner),cache(c),input(v) {}
        Callback(const Callback&)=delete;
        Callback& operator=(const Callback&)=delete;
        std::vector<std::string> act(Strategy& brain,const Choice& choice,Strategy::MicroLog* micro=nullptr) {
            if(!trace.stream.is_open() || trace.forks.empty())
                return brain.actIndexed(input,input.count,cache,choice,micro);
            auto counts=input.count;
            return brain.actIndexed(input,counts,cache,choice,micro);
        }
        void observe(const std::vector<std::string>& actual,bool forcedSale=false) {
            trace.observeIndexed(input.view,cache,actual,forcedSale,&input);
        }
    };
    [[nodiscard]] Callback callback(const ra_arena::Value& v,const ra_arena::MatchCache& cache) {
        return Callback(*this,v,cache);
    }
};
