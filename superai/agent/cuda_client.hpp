#pragma once

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

// One synchronous channel per seat. Only the service writes the recurrent
// state after initialization. Event handoff gives each side exclusive access
// to the payload until the other side signals completion.
class CudaClient final {
    struct Region {
        volatile std::uint32_t magic, seq, status, version;
        std::byte reserved[48];
        float input[4640], hidden[1536], scores[13];
    };
    static_assert(std::endian::native==std::endian::little);
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    static_assert(sizeof(Region)==24820 && offsetof(Region,input)==64 &&
                  offsetof(Region,hidden)==18624 && offsetof(Region,scores)==24768);

    HANDLE mapping_=nullptr, request_=nullptr, reply_=nullptr;
    Region* data_=nullptr;
    std::uint32_t seq_=0;
    bool started_=false;

    void close() noexcept {
        if (data_) UnmapViewOfFile(data_);
        if (reply_) CloseHandle(reply_);
        if (request_) CloseHandle(request_);
        if (mapping_) CloseHandle(mapping_);
        data_=nullptr;
        mapping_=request_=reply_=nullptr;
    }
    [[noreturn]] void fail(const char* reason, DWORD error=0) {
        // Never continue a recurrent game on stale state or a late reply.
        close();
        throw std::runtime_error(std::string("CUDA actor: ")+reason+
                                 (error?" (Win32 "+std::to_string(error)+")":""));
    }
    bool expected(std::uint32_t status) const noexcept {
        return data_->magic==0x38415243u && data_->version==1 &&
               data_->seq==seq_ && data_->status==status;
    }
    static bool finite(const float* values, std::size_t n) {
        return std::all_of(values,values+n,[](float v){return std::isfinite(v);});
    }

public:
    CudaClient()=default;
    ~CudaClient() { close(); }
    CudaClient(const CudaClient&)=delete;
    CudaClient& operator=(const CudaClient&)=delete;

    void open(const std::string& channel) {
        if (started_) fail("channel already opened");
        started_=true;
        if (!channel.starts_with("Local\\") || channel.size()<=6 || channel.size()>MAX_PATH-9 ||
            !std::all_of(channel.begin()+6,channel.end(),[](unsigned char c) {
                return c>=32 && c<=126 && c!='\\';
            }))
            fail("invalid local channel name");

        const auto buffer=channel+"-data", request=channel+"-request", reply=channel+"-reply";
        constexpr DWORD access=FILE_MAP_READ | FILE_MAP_WRITE;
        mapping_=OpenFileMappingA(access,FALSE,buffer.c_str());
        if (!mapping_) fail("cannot open mapping", GetLastError());
        data_=static_cast<Region*>(MapViewOfFile(mapping_,access,0,0,sizeof(Region)));
        if (!data_) fail("cannot map payload", GetLastError());
        request_=OpenEventA(EVENT_MODIFY_STATE | SYNCHRONIZE,FALSE,request.c_str());
        if (!request_) fail("cannot open request event", GetLastError());
        reply_=OpenEventA(SYNCHRONIZE,FALSE,reply.c_str());
        if (!reply_) fail("cannot open reply event", GetLastError());
        if (!expected(0) || WaitForSingleObject(request_,0)!=WAIT_TIMEOUT ||
            WaitForSingleObject(reply_,0)!=WAIT_TIMEOUT)
            fail("invalid or stale initial channel");
        std::fill_n(data_->hidden,1536,0.f);
    }

    void forward(const float* input, float* output) {
        if (!data_ || !expected(seq_ ? 2u : 0u) || seq_==UINT32_MAX)
            fail("channel unavailable or out of sequence");
        if (!input || !output || !finite(input,4640)) fail("invalid inference arguments");
        std::memcpy(data_->input,input,sizeof(data_->input));
        // Detect incomplete score replies, even if an older decision was valid.
        std::fill_n(data_->scores,13,std::numeric_limits<float>::quiet_NaN());
        data_->seq=++seq_;
        data_->status=1;
        if (!SetEvent(request_)) fail("cannot signal request", GetLastError());
        DWORD result=WaitForSingleObject(reply_,2000);
        if (result==WAIT_TIMEOUT) fail("inference timed out");
        if (result!=WAIT_OBJECT_0) fail("cannot wait for reply", GetLastError());
        if (data_->status==3) fail("inference service error");
        if (!expected(2)) fail("invalid inference reply");
        if (!finite(data_->scores,13) || !finite(data_->hidden,1536))
            fail("nonfinite inference reply");
        std::memcpy(output,data_->scores,sizeof(data_->scores));
    }
};
#endif
