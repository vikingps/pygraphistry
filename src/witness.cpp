// One bit per bound node. A summary selects nonempty 64-word blocks for sorted output.
#include <cstdint>
#include <cstddef>
extern "C" void columns(const int32_t* seeds, int n, const uint64_t* starts, const uint64_t* runs,
                        uint64_t* eid, int32_t* src) {
    for (int i=0; i<n; i++) {
        for (uint64_t pos=runs[i]; pos<runs[i+1]; pos++) {
            src[pos]=seeds[i];
            eid[pos]=starts[i]+(pos-runs[i]);
        }
    }
}

extern "C" size_t witness(const int32_t *dst, size_t m, const int32_t *seeds, const uint64_t *runs,
                         int n, uint64_t *bits, uint64_t *summary, size_t groups, int32_t *out) {
    auto mark=[&](uint32_t id) {
        uint32_t w=id/64;
        if (!bits[w]) summary[w/64] |= uint64_t(1) << (w%64);
        bits[w] |= uint64_t(1) << (id%64);
    };
    for (int i=0; i<n; i++) if (runs[i+1]>runs[i]) mark(seeds[i]);
    for (size_t i=0; i<m; i++) mark(dst[i]);
    size_t size=0;
    for (size_t g=0; g<groups; g++) {
        uint64_t set=summary[g];
        while (set) {
            size_t w=g*64+__builtin_ctzll(set);
            uint64_t word=bits[w];
            while (word) {
                out[size++]=static_cast<int32_t>(w*64+__builtin_ctzll(word)); word &= word-1;
            }
            bits[w]=0; set &= set-1;
        }
        summary[g]=0;
    }
    return size;
}
