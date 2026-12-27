// Synthetic Windows IPC peer. No CUDA runtime, Arena host or model required.
#include "cuda_client.hpp"
#ifdef _WIN32
#include <array>
#include <chrono>
#include <exception>
#include <iostream>
#include <thread>

namespace {
void check(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }

template<class F> void rejects(F f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("Expected CUDA client rejection");
}

// Address the mapping by byte offsets independently of the client layout.
struct Peer {
    static inline int next=0;
    std::string name="Local\\ra2-ipc-test-"+std::to_string(GetCurrentProcessId())+
                     "-"+std::to_string(++next);
    HANDLE mapping=nullptr,request=nullptr,reply=nullptr;
    std::byte* memory=nullptr;
    void create(DWORD bytes=24820) {
        mapping=CreateFileMappingA(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,bytes,(name+"-data").c_str());
        check(mapping && GetLastError()!=ERROR_ALREADY_EXISTS,"cannot create unique mapping");
        memory=static_cast<std::byte*>(MapViewOfFile(mapping,FILE_MAP_ALL_ACCESS,0,0,bytes));
        check(memory!=nullptr,"cannot map test buffer");
        header()[0]=0x38415243u;
        header()[3]=1;
        if (bytes==24820) std::fill_n(hidden(),1536,7.f);
        request=CreateEventA(nullptr,FALSE,FALSE,(name+"-request").c_str());
        reply=CreateEventA(nullptr,FALSE,FALSE,(name+"-reply").c_str());
        check(request && reply,"cannot create test events");
    }
    ~Peer() {
        if (memory) UnmapViewOfFile(memory);
        if (mapping) CloseHandle(mapping);
        if (request) CloseHandle(request);
        if (reply) CloseHandle(reply);
    }
    std::uint32_t* header() { return reinterpret_cast<std::uint32_t*>(memory); }
    float* input() { return reinterpret_cast<float*>(memory+64); }
    float* hidden() { return reinterpret_cast<float*>(memory+18624); }
    float* output() { return reinterpret_cast<float*>(memory+24768); }
};

using Input=std::array<float,4640>;
using Scores=std::array<float,13>;

void startup() {
    Input x{};
    Scores y{};
    CudaClient absent;
    rejects([&]{absent.forward(x.data(),y.data());});
    for (const char* name:{"", "Local\\", "Global\\wrong", "Local\\bad\\name", "Local\\bad\n"}) {
        rejects([&]{CudaClient client; client.open(name);});
    }
    Peer missing;
    rejects([&]{CudaClient client; client.open(missing.name);});
    for (int fault=0; fault<8; ++fault) {
        Peer p;
        p.create(fault==7?4096:24820);
        if (fault<4) ++p.header()[fault];
        if (fault==4) SetEvent(p.request);
        if (fault==5) SetEvent(p.reply);
        if (fault==6) { CloseHandle(p.reply); p.reply=nullptr; }
        rejects([&]{CudaClient client; client.open(p.name);});
    }
    Peer p;
    p.create();
    CudaClient client;
    client.open(p.name);
    x.back()=std::numeric_limits<float>::quiet_NaN();
    rejects([&]{client.forward(x.data(),y.data());});
    check(WaitForSingleObject(p.request,0)==WAIT_TIMEOUT,"invalid input reached service");
}

enum class Fault { None, Seq, Status, Error, Version, Magic, State, Partial, Score };
void exercise(Fault fault) {
    Peer p;
    p.create();
    CudaClient client;
    client.open(p.name);
    const unsigned rounds=fault==Fault::None?64u:2u;
    std::exception_ptr serverFailure;
    std::jthread peer([&] {
        try {
            for (unsigned step=1; step<=rounds; ++step) {
                check(WaitForSingleObject(p.request,3000)==WAIT_OBJECT_0,"request missing");
                auto* h=p.header();
                check(h[0]==0x38415243u && h[1]==step && h[2]==1 && h[3]==1,"bad request header");
                for (int i=0;i<4640;++i) check(p.input()[i]==float(step)+i,"bad observation");
                for (int i=0;i<1536;++i) {
                    check(p.hidden()[i]==(step==1?0.f:float(step-1)+i),"recurrent state mismatch");
                    p.hidden()[i]=float(step)+i;
                }
                for (int i=0;i<13;++i) {
                    if (step==rounds && fault==Fault::Partial && i==12) break;
                    p.output()[i]=float(step)*2-i;
                }
                h[2]=2;
                if (step==rounds) switch (fault) {
                    case Fault::Seq: --h[1]; break;
                    case Fault::Status: h[2]=1; break;
                    case Fault::Error: h[2]=3; break;
                    case Fault::Magic: ++h[0]; break;
                    case Fault::Version: ++h[3]; break;
                    case Fault::State: p.hidden()[1535]=std::numeric_limits<float>::quiet_NaN(); break;
                    case Fault::Score: p.output()[12]=std::numeric_limits<float>::infinity(); break;
                    default: break;
                }
                check(SetEvent(p.reply)!=0,"reply signal failed");
            }
        } catch (...) {serverFailure=std::current_exception();}
    });
    Input x{};
    Scores y{};
    for (unsigned step=1; step<=rounds; ++step) {
        for (int i=0;i<4640;++i) x[i]=float(step)+i;
        auto send=[&]{client.forward(x.data(),y.data());};
        if (step==rounds && fault!=Fault::None) {
            auto prior=y;
            rejects(send);
            check(y==prior,"invalid reply leaked to caller");
            rejects(send);
        } else {
            send();
            for (int i=0;i<13;++i) check(y[i]==float(step)*2-i,"bad result");
        }
    }
    peer.join();
    if (serverFailure) std::rethrow_exception(serverFailure);
}

void timeout() {
    Peer p;
    p.create();
    CudaClient client;
    client.open(p.name);
    Input x{};
    Scores y{};
    auto start=std::chrono::steady_clock::now();
    auto send=[&]{client.forward(x.data(),y.data());};
    rejects(send);
    auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    check(elapsed>=1.8 && elapsed<4.0,"unexpected timeout");
    check(WaitForSingleObject(p.request,0)==WAIT_OBJECT_0,"request was not sent");
    p.header()[2]=2;
    SetEvent(p.reply);
    rejects(send);
    check(WaitForSingleObject(p.request,0)==WAIT_TIMEOUT,"restarted after timeout");
}
}

int main() {
    try {
        startup();
        for (Fault f:{Fault::None,Fault::Seq,Fault::Status,Fault::Error,Fault::Version,
                     Fault::Magic,Fault::State,Fault::Partial,Fault::Score}) exercise(f);
        timeout();
        std::cout<<"CUDA IPC client tests passed\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
#endif
