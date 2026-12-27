#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// CPU inference for learner.Policy. One instance and one recurrent state per seat.
// Extra strategic features are appended after the original entity and spatial channels.
template<int Extra, int Outputs, int Hidden = 256>
struct RecurrentModel {
    static_assert(Hidden == 256 ||
                  ((Hidden == 512 || Hidden == 768 || Hidden == 1536) && Extra == 0 && Outputs == 13),
                  "Experimental GRU widths are only supported for the V1 observation and action layout");
    static constexpr int gates = 3 * Hidden;
    static constexpr const char* magic = Extra ? "RA2GRU02" :
        Hidden == 512 ? "RA2GR512" : Hidden == 768 ? "RA2GR768" :
        Hidden == 1536 ? "RA2G1536" : "RA2GRU01";
    static constexpr int feature_count = 32 + 64 * 8 + 4 * 32 * 32 + Extra;

    void load(const std::string& path) {
        static_assert(std::endian::native == std::endian::little);
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        std::ifstream stream(path, std::ios::binary);
        char header[8];
        if (!stream.read(header, sizeof(header)) ||
            !std::equal(header, header + 8, magic))
            throw std::runtime_error("Cannot open model or unsupported model version: " + path);
        std::vector<float> parameters(parameter_count);
        if (!stream.read(reinterpret_cast<char*>(parameters.data()), parameter_count * sizeof(float)) ||
            stream.peek() != std::char_traits<char>::eof() ||
            !std::all_of(parameters.begin(), parameters.end(), [](float f) { return std::isfinite(f); }))
            throw std::runtime_error("Corrupt model parameters: " + path);
        weights_.swap(parameters);
        hidden_.fill(0);
        economy_.clear();
    }

    // Retain only the three new output rows. Their inputs must be exactly
    // the same recurrent states, with no hidden change to any other output.
    void loadEconomy(const std::string& path) {
        if (weights_.empty()) throw std::logic_error("Load the parent model first");
        RecurrentModel student;
        student.load(path);
        constexpr int base=parameter_count-(Hidden+1)*Outputs;
        constexpr int bias=parameter_count-Outputs;
        for(int i=0;i<parameter_count;++i) {
            if((i>=base && i<base+3*Hidden) || (i>=bias && i<bias+3)) continue;
            if(weights_[i]!=student.weights_[i])
                throw std::runtime_error("Opening student changed other parameters");
        }
        const auto& w=student.weights_;
        economy_.assign(w.begin()+base,w.begin()+base+3*Hidden);
        economy_.insert(economy_.end(),w.begin()+bias,w.begin()+bias+3);
    }

    void readEconomy(std::array<float,Outputs>& scores) const {
        if(economy_.empty()) throw std::logic_error("Missing economy readout");
        dense<Hidden,3>(hidden_.data(),economy_.data(),economy_.data()+3*Hidden,scores.data());
    }

    std::array<float, Outputs> forward(const float* features) {
        if (weights_.empty()) throw std::logic_error("Model weights are not loaded");
        const float* p = weights_.data();
        float encoded[160]{};
        std::array<float,32+Extra> scalars;
        std::copy_n(features, 32, scalars.begin());
        if constexpr (Extra) std::copy_n(features + feature_count - Extra, Extra, scalars.begin()+32);
        dense<32+Extra, 32>(scalars.data(), p, p + (32+Extra)*32, encoded);
        p += 32 * (33+Extra);
        for (int i = 0; i < 32; ++i) encoded[i] = relu(encoded[i]);

        int count = 0;
        for (int i = 0; i < 64; ++i) {
            const float* row = features + 32 + 8 * i;
            if (std::all_of(row, row + 8, [](float f) { return f == 0; })) continue;
            ++count;
            float embedding[32];
            dense<8, 32>(row, p, p + 8 * 32, embedding);
            for (int j = 0; j < 32; ++j) {
                const float v = relu(embedding[j]);
                encoded[32 + j] += v;
                if (v > encoded[64 + j]) encoded[64 + j] = v;
            }
        }
        if (count) {
            for (int i = 32; i < 64; ++i) encoded[i] /= static_cast<float>(count);
        }
        p += 9 * 32;

        float first[8 * 16 * 16], second[16 * 8 * 8];
        conv<4, 8, 32>(features + 32 + 64 * 8, p, first);
        conv<8, 16, 16>(first, p, second);
        for (int c = 0; c < 16; ++c)
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x)
                    encoded[96 + c * 4 + (y / 4) * 2 + x / 4] += second[(c * 8 + y) * 8 + x] / 16;

        // torch.nn.GRU stores the reset, update and new gates in this order.
        const float* w_ih = p;
        const float* w_hh = w_ih + gates * 160;
        const float* b_ih = w_hh + gates * Hidden;
        const float* b_hh = b_ih + gates;
        float input[gates], rec[gates];
        dense<160, gates>(encoded, w_ih, b_ih, input);
        dense<Hidden, gates>(hidden_.data(), w_hh, b_hh, rec);
        for (int i = 0; i < Hidden; ++i) {
            const float reset = sigmoid(input[i] + rec[i]);
            const float update = sigmoid(input[i + Hidden] + rec[i + Hidden]);
            const float candidate = std::tanh(input[i + 2*Hidden] + reset * rec[i + 2*Hidden]);
            hidden_[i] = candidate + update * (hidden_[i] - candidate);
        }
        p = b_hh + gates;
        std::array<float, Outputs> result;
        dense<Hidden, Outputs>(hidden_.data(), p, p + Hidden * Outputs, result.data());
        return result;
    }

private:
    static constexpr int parameter_count = (33+Extra) * 32 + 9 * 32 + (4 * 9 + 1) * 8 +
        (8 * 9 + 1) * 16 + (160 + Hidden + 2) * gates + (Hidden + 1) * Outputs;
    std::vector<float> weights_;
    std::vector<float> economy_;
    std::array<float, Hidden> hidden_{};

    static float relu(float v) { return v > 0 ? v : 0; }
    static float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

    template<int In, int Out>
    static void dense(const float* x, const float* w, const float* b, float* y) {
        static_assert(In % 4 == 0);
        for (int i = 0; i < Out; ++i, w += In) {
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int j = 0; j < In; j += 4) {
                a0 += x[j] * w[j];
                a1 += x[j + 1] * w[j + 1];
                a2 += x[j + 2] * w[j + 2];
                a3 += x[j + 3] * w[j + 3];
            }
            y[i] = (a0 + a1) + (a2 + a3) + b[i];
        }
    }

    // CHW cross-correlation with kernel 3, stride 2, zero padding 1.
    template<int In, int Out, int Side>
    static void conv(const float* x, const float*& p, float* y) {
        const float* bias = p + Out * In * 9;
        for (int c = 0; c < Out; ++c) {
            for (int row = 0; row < Side; row += 2) {
                for (int col = 0; col < Side; col += 2) {
                    float sum = bias[c];
                    for (int i = 0; i < In; ++i) {
                        const float* kernel = p + (c * In + i) * 9;
                        for (int dy = row == 0 ? 0 : -1; dy <= 1; ++dy) {
                            const float* cell = x + (i * Side + row + dy) * Side + col;
                            const float* k = kernel + (dy + 1) * 3;
                            if (col) sum += cell[-1] * k[0];
                            sum += cell[0] * k[1] + cell[1] * k[2];
                        }
                    }
                    *y++ = relu(sum);
                }
            }
        }
        p = bias + Out;
    }
};

#ifndef ICE_V2_MODEL
#ifdef EXPERIMENTAL_GRU
using Model = RecurrentModel<0,13,EXPERIMENTAL_GRU>;
#else
using Model = RecurrentModel<0,13>;
#endif
#endif
