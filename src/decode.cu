// One warp decodes one source. All 32 lanes participate in each shuffle, including tails.
extern "C" __global__ void gather(const unsigned char* packed, const unsigned long long* offsets,
    const unsigned long long* ptr, const int* seeds, const unsigned long long* outptr,
    unsigned int* output, int n) {
    unsigned long long t=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    int lane=t%32;
    unsigned long long row=t/32;
    if (row>=n) return;
    int s=seeds[row];
    unsigned long long pos=offsets[s], out=outptr[row], size=ptr[s+1]-ptr[s];
    for (unsigned long long j=0; j<size; j+=32) {
        int count=size-j < 32 ? (int)(size-j) : 32;
        int width=0;
        if (lane<count) width=1+((packed[pos+lane/4]>>(2*(lane%4)))&3);
        int prefix=width;
        for(int step=1;step<=16;step*=2) {
            int v=__shfl_up_sync(0xffffffffu,prefix,step);
            if(lane>=step) prefix+=v;
        }
        unsigned long long payload=pos+(count+3)/4;
        unsigned int value=0;
        for(int k=0;k<width;k++) value |= ((unsigned int)packed[payload+prefix-width+k])<<(8*k);
        for(int step=1;step<=16;step*=2) {
            unsigned int v=__shfl_up_sync(0xffffffffu,value,step);
            if(lane>=step) value+=v;
        }
        if(lane<count) output[out+j+lane]=value;
        pos=payload+__shfl_sync(0xffffffffu,prefix,31);
    }
}
