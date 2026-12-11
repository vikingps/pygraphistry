// Each warp scans source lists and reduces three unsigned 64-bit census totals.
extern "C" __global__ void census(const unsigned char* data, const unsigned long long* edge,
    const unsigned long long* byte, unsigned first_src, unsigned num_src,
    unsigned long long first_edge, unsigned long long first_byte, int packed,
    unsigned long long* partial) {
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int stride = (gridDim.x * blockDim.x) >> 5;
    unsigned long long arcs = 0, sum = 0, loops = 0;
    for (unsigned s = warp; s < num_src; s += stride) {
        const unsigned long long n = edge[s + 1] - edge[s];
        unsigned long long pos = packed ? byte[s] - first_byte : edge[s] - first_edge;
        for (unsigned long long j = 0; j < n; j += 32) {
            const int k = n - j < 32 ? (int)(n - j) : 32;
            unsigned int dst = 0;
            if (packed) {
                const int width = lane < k ? 1 + ((data[pos + lane / 4] >> (2 * (lane % 4))) & 3) : 0;
                int prefix = width;
                for (int d = 1; d < 32; d *= 2) {
                    const int add = __shfl_up_sync(0xffffffffu, prefix, d);
                    if (lane >= d) prefix += add;
                }
                pos += (k + 3) / 4;
                for (int b = 0; b < width; ++b)
                    dst |= (unsigned)data[pos + prefix - width + b] << (8 * b);
                for (int d = 1; d < 32; d *= 2) {
                    const unsigned add = __shfl_up_sync(0xffffffffu, dst, d);
                    if (lane >= d) dst += add;
                }
                pos += __shfl_sync(0xffffffffu, prefix, 31);
            } else if (lane < k) {
                dst = ((const unsigned int*)data)[pos + j + lane];
            }
            if (lane < k) {
                ++arcs;
                sum += dst;
                loops += (dst == first_src + s);
            }
        }
    }
    for (int d = 16; d; d /= 2) {
        arcs += __shfl_down_sync(0xffffffffu, arcs, d);
        sum += __shfl_down_sync(0xffffffffu, sum, d);
        loops += __shfl_down_sync(0xffffffffu, loops, d);
    }
    if (lane == 0) {
        partial[3 * warp] = arcs;
        partial[3 * warp + 1] = sum;
        partial[3 * warp + 2] = loops;
    }
}
