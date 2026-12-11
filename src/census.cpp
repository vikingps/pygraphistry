#include <algorithm>
#include <cstdint>
#include <omp.h>

// Return number of visited arcs, sum of destination identities, and self arcs.
extern "C" void census_raw(const uint32_t* data, const uint64_t* edge, uint64_t nodes,
                           int workers, uint64_t* out) {
    uint64_t arcs = 0, checksum = 0, loops = 0;
    #pragma omp parallel for schedule(static) num_threads(workers) reduction(+:arcs,checksum,loops)
    for (uint64_t src = 0; src < nodes; ++src) {
        uint64_t hits = 0, sum = 0;
        const uint64_t start = edge[src], end = edge[src + 1];
        #pragma omp simd reduction(+:hits,sum)
        for (uint64_t i = start; i < end; ++i) {
            const uint32_t dst = data[i];
            hits += (src == dst);
            sum += dst;
        }
        arcs += end - start;
        checksum += sum;
        loops += hits;
    }
    out[0] = arcs; out[1] = checksum; out[2] = loops;
}

extern "C" void census_packed(const uint8_t* data, const uint64_t* edge, const uint64_t* byte,
                              uint64_t nodes, int workers, uint64_t* out) {
    uint64_t arcs = 0, checksum = 0, loops = 0;
    #pragma omp parallel for schedule(static) num_threads(workers) reduction(+:arcs,checksum,loops)
    for (uint64_t src = 0; src < nodes; ++src) {
        const uint64_t size = edge[src + 1] - edge[src];
        const uint8_t* group = data + byte[src];
        for (uint64_t i = 0; i < size; i += 32) {
            const unsigned count = std::min<uint64_t>(size - i, 32);
            const uint8_t* p = group + (count + 3) / 4;
            uint32_t dst = 0;
            for (unsigned lane = 0; lane < count; ++lane) {
                const unsigned width = 1 + ((group[lane / 4] >> (2 * (lane % 4))) & 3);
                uint32_t gap = p[0];
                if (width >= 2) gap |= uint32_t(p[1]) << 8;
                if (width >= 3) gap |= uint32_t(p[2]) << 16;
                if (width == 4) gap |= uint32_t(p[3]) << 24;
                dst += gap;
                checksum += dst;
                loops += (src == dst);
                p += width;
            }
            arcs += count;
            group = p;
        }
    }
    out[0] = arcs; out[1] = checksum; out[2] = loops;
}

#if defined(__SSSE3__)
#include <array>
#include <immintrin.h>
#include <cstring>

struct alignas(16) DecodeFour {
    uint8_t shuffle[16]{};
    uint8_t bytes{};
};

constexpr auto make_decode_table() {
    std::array<DecodeFour, 256> table{};
    for (unsigned h = 0; h < 256; ++h) {
        auto& e = table[h];
        for (unsigned lane = 0; lane < 4; ++lane) {
            const unsigned width = 1 + ((h >> (2 * lane)) & 3);
            for (unsigned j = 0; j < 4; ++j)
                e.shuffle[4 * lane + j] = j < width ? e.bytes + j : 0x80;
            e.bytes += width;
        }
    }
    return table;
}

extern "C" void census_packed_simd(const uint8_t* data, const uint64_t* edge, const uint64_t* byte,
                                    uint64_t nodes, int workers, uint64_t* out) {
    static constexpr auto table = make_decode_table();
    const uint8_t* end = data + byte[nodes];
    uint64_t arcs = 0, checksum = 0, loops = 0;
    #pragma omp parallel for schedule(static) num_threads(workers) reduction(+:arcs,checksum,loops)
    for (uint64_t src = 0; src < nodes; ++src) {
        const uint64_t size = edge[src + 1] - edge[src];
        const uint8_t* group = data + byte[src];
        const auto source = _mm_set1_epi32((int)src);
        auto total = _mm_setzero_si128();
        for (uint64_t i = 0; i < size; i += 32) {
            const unsigned count = std::min<uint64_t>(size - i, 32);
            const uint8_t* payload = group + (count + 3) / 4;
            auto carry = _mm_setzero_si128();
            unsigned lane = 0;
            for (; lane + 4 <= count; lane += 4) {
                const auto& e = table[group[lane / 4]];
                __m128i encoded;
                if (end - payload >= 16) {
                    encoded = _mm_loadu_si128(reinterpret_cast<const __m128i*>(payload));
                } else {
                    alignas(16) uint8_t tail[16]{};
                    std::memcpy(tail, payload, e.bytes);
                    encoded = _mm_load_si128(reinterpret_cast<const __m128i*>(tail));
                }
                auto v = _mm_shuffle_epi8(encoded, _mm_load_si128(reinterpret_cast<const __m128i*>(e.shuffle)));
                v = _mm_add_epi32(v, _mm_slli_si128(v, 4));
                v = _mm_add_epi32(v, _mm_slli_si128(v, 8));
                v = _mm_add_epi32(v, carry);
                carry = _mm_shuffle_epi32(v, _MM_SHUFFLE(3, 3, 3, 3));
                const auto zero = _mm_setzero_si128();
                total = _mm_add_epi64(total, _mm_unpacklo_epi32(v, zero));
                total = _mm_add_epi64(total, _mm_unpackhi_epi32(v, zero));
                loops += __builtin_popcount(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v, source))));
                payload += e.bytes;
            }
            uint32_t value = (uint32_t)_mm_cvtsi128_si32(carry);
            for (; lane < count; ++lane) {
                const unsigned width = 1 + ((group[lane / 4] >> (2 * (lane % 4))) & 3);
                uint32_t gap = 0;
                for (unsigned k = 0; k < width; ++k) gap |= uint32_t(payload[k]) << (8 * k);
                value += gap;
                checksum += value;
                loops += value == src;
                payload += width;
            }
            arcs += count;
            group = payload;
        }
        alignas(16) uint64_t pair[2];
        _mm_store_si128(reinterpret_cast<__m128i*>(pair), total);
        checksum += pair[0] + pair[1];
    }
    out[0] = arcs; out[1] = checksum; out[2] = loops;
}
#endif
