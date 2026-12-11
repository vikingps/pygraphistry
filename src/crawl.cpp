#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>
#ifdef __SSSE3__
#include <tmmintrin.h>

struct ShuffleTable {
    alignas(16) uint8_t select[256][16];
    uint8_t bytes[256];
    ShuffleTable() {
        for (unsigned ctrl=0; ctrl<256; ctrl++) {
            unsigned offset=0;
            for (unsigned k=0; k<4; k++) {
                unsigned count=1+((ctrl>>(2*k))&3);
                for (unsigned b=0; b<4; b++)
                    select[ctrl][4*k+b]=b<count ? uint8_t(offset+b) : 0x80;
                offset+=count;
            }
            bytes[ctrl]=offset;
        }
    }
};
static const ShuffleTable shuffles;
#endif

extern "C" void gather(int mode, const uint32_t *raw, const uint8_t *pack, const uint64_t *row,
        const uint64_t *bytes, const int32_t *seeds, int n, const uint64_t *outptr,
        uint32_t *out, int threads) {
    #pragma omp parallel for schedule(dynamic, 32) num_threads(threads) if(n >= 128 && threads > 1)
    for (int i=0; i<n; i++) {
        const int s = seeds[i];
        uint64_t size = row[s+1]-row[s], start = outptr[i];
        if (!size) continue;
        if (!mode) {
            std::memcpy(out+start, raw+row[s], size*4);
            continue;
        }
        const uint8_t *p = pack+bytes[s];
        for (uint64_t j=0; j<size; j+=32) {
            const int count = std::min<uint64_t>(32,size-j);
            const uint8_t *control=p;
            p+=(count+3)/4;
            uint32_t dst=0;
            int lane=0;
#ifdef __SSSE3__
            const uint8_t *end=pack+bytes[s+1];
            for (; lane+4<=count && end-p>=16; lane+=4) {
                uint8_t c=control[lane/4];
                __m128i data=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                __m128i mask=_mm_load_si128(reinterpret_cast<const __m128i*>(shuffles.select[c]));
                __m128i v=_mm_shuffle_epi8(data,mask);
                v=_mm_add_epi32(v,_mm_slli_si128(v,4));
                v=_mm_add_epi32(v,_mm_slli_si128(v,8));
                v=_mm_add_epi32(v,_mm_set1_epi32(static_cast<int>(dst)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out+start+j+lane),v);
                dst=uint32_t(_mm_cvtsi128_si32(_mm_srli_si128(v,12)));
                p+=shuffles.bytes[c];
            }
#endif
            for (; lane<count; lane++) {
                const int width=1+((control[lane/4] >> (2*(lane%4))) & 3);
                uint32_t gap=0;
                for (int k=0; k<width; k++) gap |= uint32_t(p[k]) << (8*k);
                dst += gap; p+=width;
                out[start+j+lane]=dst;
            }
        }
    }
}

extern "C" void urls(const uint8_t *src, const uint64_t *offsets, const int32_t *ids,
        const int32_t *starts, int n, uint8_t *out, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads) if(n >= 1024 && threads > 1)
    for (int i=0; i<n; i++) {
        const auto size=starts[i+1]-starts[i];
        if (size) std::memcpy(out+starts[i], src+offsets[ids[i]], size);
    }
}

extern "C" void pack_selected(const uint8_t *source, const uint64_t *rowptr,
        const int32_t *seeds, const uint64_t *destptr, int n, uint8_t *dest, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads) if(n >= 128 && threads > 1)
    for (int i=0; i<n; i++) {
        uint64_t len=destptr[i+1]-destptr[i];
        if (len) std::memcpy(dest+destptr[i], source+rowptr[seeds[i]], len);
    }
}

extern "C" void packed_urls(const uint8_t *payload, const uint64_t *offsets, const uint16_t *prefix,
        const int32_t *ids, const int32_t *starts, int n, uint8_t *out, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads) if(n >= 1024 && threads > 1)
    for (int i=0; i<n; i++) {
        const int id=ids[i], group=id/16*16;
        const unsigned p=prefix[id];
        if (p) std::memcpy(out+starts[i],payload+offsets[group],p);
        const int tail=starts[i+1]-starts[i]-p;
        if (tail) std::memcpy(out+starts[i]+p,payload+offsets[id],tail);
    }
}
