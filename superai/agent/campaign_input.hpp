#pragma once
// Local Player process only. Arena writes one request, then waits for a reply.
// A pipe read may return much less than requested. Never fill the rest before
// handing these bytes to the SDK. It still owns framing, quotas and validation.
#include <io.h>
#include <iostream>
#include <cstdio>
#include <array>
#include <cerrno>
#include <streambuf>
class ObservationBuffer final : public std::streambuf {
    std::array<char, 65536> block;
    std::streambuf* previous;
public:
    ObservationBuffer() : previous(std::cin.rdbuf(this)) {}
    ~ObservationBuffer() override { std::cin.rdbuf(previous); }
    ObservationBuffer(const ObservationBuffer&) = delete;
    ObservationBuffer& operator=(const ObservationBuffer&) = delete;

    int_type underflow() override {
        if (gptr() && gptr() < egptr()) return traits_type::to_int_type(*gptr());
        int n;
        do {
            n = _read(_fileno(stdin), block.data(), static_cast<unsigned>(block.size()));
        } while(n < 0 && errno == EINTR);
        if(n < 0) throw std::ios_base::failure("input pipe read");
        if(n == 0) return traits_type::eof();
        setg(block.data(),block.data(),block.data()+n);
        return traits_type::to_int_type(*gptr());
    }
};
