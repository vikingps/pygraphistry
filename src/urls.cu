// One warp reconstructs one complete byte string into Arrow's contiguous values buffer.
extern "C" __global__ void urls(const unsigned char *bytes, const unsigned long long *ptr,
    const unsigned short *prefix, const int *ids, const int *starts, unsigned char *out, int n) {
    unsigned long long t=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x, r=t/32;
    if (r>=n) return;
    int lane=t%32, id=ids[r], p=prefix[id], start=starts[r], length=starts[r+1]-start;
    unsigned long long a=ptr[(id/16)*16], b=ptr[id];
    for(int k=lane;k<length;k+=32) out[start+k]=k<p ? bytes[a+k] : bytes[b+k-p];
}
