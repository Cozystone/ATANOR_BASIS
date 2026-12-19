// 128 bytes: 24 transfer words, 8 signed int16 readouts, length + reserved.
// World is [group, time, 2]. One launch advances a chunk, never a whole population lineage.
__device__ float gate(int v,int phase,float val,float state) {
    int h=(v>>6)&15;
    float g=h<8?state:(h==10?1.f:val);
    if((h==8||h==9)&&h!=phase) return 0;
    return (v&1024)?1-g:g;
}
__device__ float readw(unsigned word,int i){
    return (short)(word>>(16*(i&1)))/32767.f;
}
extern "C" __global__ void scalar(const unsigned *genes,const float2* world,
    float* state,float* loss,int n,int group,int T,int begin,int end){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n)return;
    float q[8],next[8],w[8];
    for(int i=0;i<8;i++){
        q[i]=state[id*8+i];
        w[i]=readw(genes[(24+i/2)*n+id],i);
    }
    float err=0;
    for(int t=begin;t<end;t++){
        float2 xy=world[(id/group)*T+t];
        for(int p=8;p<=9;p++){
            float val=.5f+.5f*(p==8?xy.x:xy.y);
            for(int i=0;i<8;i++)next[i]=q[i];
            #pragma unroll 4
            for(int j=0;j<24;j++){
                unsigned v=genes[j*n+id];
                int a=v&7,b=(v>>3)&7,h=(v>>6)&7;
                float f=(v>>11)*(1.f/32768)*q[a]*gate(v,p,val,q[h]);
                next[a]-=f; next[b]+=f;
            }
            float out=0;
            for(int i=0;i<8;i++){q[i]=next[i];out+=q[i]*w[i];}
            if(p==8)err+=(out-xy.y)*(out-xy.y);
        }
    }
    for(int i=0;i<8;i++)state[id*8+i]=q[i];
    loss[id]+=err;
}
#define SH(v,i) __shfl_sync(0xffffffffu,v,i)
extern "C" __global__ void warp(const unsigned *genes,const float2* world,
    float* state,float* loss,int n,int group,int T,int begin,int end){
    int tid=blockIdx.x*blockDim.x+threadIdx.x,id=tid>>5,l=tid&31;
    if(id>=n)return;
    unsigned v=l<24?genes[id*32+l]:0;
    float q=l<8?state[id*8+l]:0;
    float w=l<8?readw(genes[id*32+24+l/2],l):0;
    // Each state lane records its incoming/outgoing line masks once.
    unsigned in=0, out=0;
    #pragma unroll
    for(int j=0;j<24;j++){
        unsigned u=SH(v,j);
        if((u&7)==l)out|=1u<<j;
        if(((u>>3)&7)==l)in|=1u<<j;
    }
    float err=0;
    for(int t=begin;t<end;t++){
        float2 xy=world[(id/group)*T+t];
        for(int p=8;p<=9;p++){
            float val=.5f+.5f*(p==8?xy.x:xy.y);
            float f=(v>>11)*(1.f/32768)*SH(q,v&7)*gate(v,p,val,SH(q,(v>>6)&7));
            #pragma unroll
            for(int j=0;j<24;j++){
                float z=SH(f,j);
                if(out&(1u<<j))q-=z;
                if(in&(1u<<j))q+=z;
            }
            if(p==8){
                float y=q*w;
                for(int i=4;i;i>>=1)y+=__shfl_down_sync(0xffffffffu,y,i);
                err+=(y-xy.y)*(y-xy.y);
            }
        }
    }
    if(l<8)state[id*8+l]=q;
    if(l==0)loss[id]+=err;
}
