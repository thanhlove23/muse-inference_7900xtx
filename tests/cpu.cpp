#include "dispatch.h"
#include "uniform.h"
#include <fstream>

#include <cassert>
#include <cstdio>
#include <utility>
#include <initializer_list>
void dispatch_tests() {
    using namespace muse;
    assert(parse(nullptr)==K256 && parse("")==K256 && parse("0")==Base && parse("base")==Base && parse("bad")==Base);
    assert(parse("1a")==Lt && parse("1b")==K256);
    assert(minimum(nullptr)==64 && minimum("8")==64 && minimum("512")==512 && minimum("128q")==64);
    for(auto mode:{Lt,K256}) {
        auto check=[&](int m,int k,int n,int bad=0,long threshold=64){
            return eligible(mode,threshold,m,k,n,!(bad&1),!(bad&2),!(bad&4),bad&8,bad&16,bad&32,!(bad&64),!(bad&128));
        };
        for (auto shape:{std::pair{6656,19968},{19968,6656},{6656,4096},{4096,6656},{6656,256}}) {
            auto [k,n]=shape;
            for (int m:{64,510,1024,2048}) {
                assert(check(m,k,n));
                for(int b=1;b<=128;b*=2) assert(!check(m,k,n,b));
            }
            for(int m:{1,4,5,8,12,16,17,32,63}) assert(!check(m,k,n));
            assert(!check(510,k,n,0,512));
        }
        assert(!check(2048,6656,202048) && !check(510,6655,4096));
    }
    assert(!eligible(Base,64,510,6656,19968,true,true,true,false,false,false,true,true));
    for(int a=0;a<64;++a) for(int b=0;b<64;++b) {
        uint8_t s[12];
        for(int i=0;i<4;++i) {
            s[i]=a|((a>>4)<<6);
            s[i+4]=b|((b>>4)<<6);
            s[i+8]=(a&15)|((b&15)<<4);
        }
        assert(!nonuniform_scales(s));
        for(int bit=0;bit<96;++bit) {
            s[bit/8]^=1<<(bit%8);
            assert(nonuniform_scales(s));
            s[bit/8]^=1<<(bit%8);
        }
    }
    for(auto role:{"gate","up","down"}) {
        std::ifstream f(std::string("./")+role+".q4k",std::ios::binary);
        uint8_t block[144];
        int count=0;
        while(f.read((char*)block,144)) {
            assert(!nonuniform_scales(block+4));
            ++count;
        }
        assert(count==519168);
    }
    puts("4096 scale pairs, 393216 corruptions, 1557504 fixture blocks OK");
    using D=DecodeMode;
    using K=Kernel;
    assert(decode_config(nullptr,nullptr,nullptr,nullptr).mode==D::Full);
    for(auto s:{"0","3","01","bad"})
        assert(decode_config(s,nullptr,nullptr,nullptr).mode==D::Off);
    auto custom=decode_config("1","19","2","64","4");
    assert(custom.min_m==16 && custom.max_m==16 && custom.min_n==64 && custom.force_parts==4);
    assert(decode_config("2","-1","88","0").min_m==1);
    struct Shape {int k,n; K kind; int parts;};
    for(int i=0;i<=2;i++) {
        auto d=decode_config(i==0?"0":i==1?"1":"2",nullptr,nullptr,nullptr);
        assert(d.mode==D(i) && d.min_m==5 && d.max_m==16 && d.min_n==1024 && !d.force_parts);
        auto check=[&](int64_t m,int64_t k,int64_t n,int bad=0){
            return eligible_decode(d,m,k,n,!(bad&1),!(bad&2),!(bad&4),bad&8,bad&16,
                                   !(bad&32),!(bad&64),bad&128?0x1004:0x1000);
        };
        for(auto [k,n,kind,p]:{Shape{6656,19968,K::V3_N64,2},{19968,6656,K::V3_N64,4},
            {6656,4096,K::V2_PIPE,4},{4096,6656,K::V2_PIPE,4},{6656,256,K::V2_PIPE,4},
            {6656,1024,K::V2_PIPE,4},{6656,6656,K::V2_PIPE,4},{6656,202048,K::V3_N128,1},
            {256,65536,K::V3_N128,1},{2048,16384,K::V3_N64,2},{1792,65472,K::V3_N64,1},
            {12288,16320,K::V3_N64,4},{12032,16320,K::V2_PIPE,4},{2048,1024,K::V2_PIPE,2},
            {512,1024,K::V2_PIPE,1},{256,1024,K::V2_PIPE,1}}) {
            bool active=i && !(i==2 && n>=16384 && n<65536);
            for(int f:{-1,0,1,2,3,4,8}) {
                d.force_parts=f;
                auto plan=decode_plan(d.mode,n,k,f);
                assert(plan.kind==(active?kind:K::None));
                int want=(f==1||f==2||f==4)&&f<=k/256?f:p;
                assert(plan.parts==(active?want:1));
                for(int m=-1;m<=65;m++)
                    assert(check(m,k,n)==(active && n>=1024 && m>=5 && m<=16));
                for(int b=1;b<=128;b*=2) assert(!check(8,k,n,b));
            }
        }
        assert(!check(16,0,1024)&&!check(8,6655,1024)&&!check(8,6656,1025));
        assert(!check(16,1LL<<27,1024)&&!check(16,256,1LL<<27)&&!check(8,65536,1LL<<23));
    }
    assert(eligible_decode(custom,16,6656,256,true,true,true,false,false,true,true,0));
    puts("prefill, decode modes 0/1/2, Muse/Draft shapes, overrides, exclusions and overflow OK");
}
#include "layout.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
using namespace std;
using Vec=vector<float>;
using Ref=vector<double>;
using Weights=vector<Block>;
template<class T> vector<T> read_data(string name,size_t n) {
    vector<T> v(n);
    ifstream f("./"+name,ios::binary);
    if(!f.read((char*)v.data(),sizeof(T)*n)) throw runtime_error(name);
    return v;
}
bool uniform(const Weights &w) {
    for(auto &b:w) for(int g=1;g<8;g++)
        if(b.scale(g)!=b.scale(0)||b.minimum(g)!=b.minimum(0)) return false;
    return true;
}
double oracle(const Block &b,int k) {
    int g=k/32, sc,mn;
    if(g<4) { sc=b.s[g]%64; mn=b.s[g+4]%64; }
    else {
        sc=b.s[g+4]%16+16*(b.s[g-4]/64);
        mn=b.s[g+4]/16+16*(b.s[g]/64);
    }
    int byte=b.q[g/2*32+k%32];
    return double(b.d)*sc*(g%2?byte/16:byte%16)-double(b.dm)*mn;
}
struct Result { Ref ref; Vec sim; };
Result mat(const Vec &a,const Weights &w,int M,int N,int K,int parts) {

    Result res{Ref(M*N),Vec(M*N)};
    int B=K/256;
    // Transpose only the CPU model to vectorize independent tokens.
    Vec ah(K*16),s(B*8*16);
    for(int b=0;b<B;b++) for(int l=0;l<8;l++) for(int j=0;j<32;j++){
        int k=b*256+local_k(false,l,j);
        for(int m=0;m<M;m++){
            ah[k*16+m]=float((_Float16)a[m*K+k]);
            s[(b*8+l)*16+m]+=ah[k*16+m];
        }
    }
    for(int b=0;b<B;b++) for(int r=4;r;r/=2)
        for(int i=0;i<r*16;i++) s[b*128+i]+=s[b*128+r*16+i];
    Vec packed(B*16), partial(size_t(parts)*M*N);
    for(int b=0;b<B;b++) for(int m=0;m<16;m++)
        packed[b*16+8*(m%2)+m/2]=s[b*128+m];
    #pragma omp parallel for
    for(int n=0;n<N;n++){
        double total[16]={};
        float result[16]={};
        for(int p=0;p<parts;p++){
            float acc[16]={};
            for(int b=B*p/parts;b<B*(p+1)/parts;b++){
                const Block &v=w[n*B+b];
                double wt[256];
                for(int k=0;k<256;k++) wt[k]=oracle(v,k);
                for(int m=0;m<M;m++){
                    double ref=0;
                    #pragma omp simd reduction(+:ref)
                    for(int k=0;k<256;k++) ref+=wt[k]*a[m*K+b*256+k];
                    total[m]+=ref;
                }
                {
                    float dot[16]={};
                    for(int j=0;j<256;j+=2){
                        int k=j;
                        int t=k/16,ix=16*chunk16(t)+k%16,sh=4*(t/2%2);
                        float q=(v.q[ix]>>sh)&15,q1=(v.q[ix+1]>>sh)&15;
                        const float *x=&ah[(b*256+k)*16];
                        #pragma omp simd
                        for(int m=0;m<16;m++) dot[m]+=q*x[m]+q1*x[16+m];
                    }
                    int g=0;
                    float d=float(v.d)*v.scale(g),mn=float(v.dm)*v.minimum(g);
                    for(int m=0;m<16;m++)
                        acc[m]=fmaf(d,dot[m],fmaf(-mn,packed[b*16+8*(m%2)+m/2],acc[m]));
                }
            }
            for(int m=0;m<M;m++) {
                result[m]+=acc[m];
                partial[(size_t(p)*M+m)*N+n]=acc[m];
            }
        }
        for(int m=0;m<M;m++){
            res.ref[m*N+n]=total[m]; res.sim[m*N+n]=result[m];
        }
    }
    const size_t count=size_t(M)*N;
    for(size_t i=0;i<count;i+=4) {
        float v[4];
        memcpy(v,&partial[i],sizeof v);
        for(int p=1;p<parts;p++) for(int j=0;j<4;j++) v[j]+=partial[p*count+i+j];
        assert(!memcmp(v,&res.sim[i],sizeof v));
    }
    return res;
}
void fuse(Result &g,const Result &u) {
    for(size_t i=0;i<g.ref.size();i++) {
        double x=g.ref[i]; float y=g.sim[i];
        g.ref[i]=x/(1+exp(-x))*u.ref[i];
        g.sim[i]=y/(1+exp(-y))*u.sim[i];
    }
}
double rel(const Ref &r,const Vec &y,int len) {
    double e=0,p=0;
    for(int i=0;i<len;i++) { double d=r[i]-y[i]; e+=d*d; p+=r[i]*r[i]; }
    return sqrt(e/p);
}
bool report(string name,const Result &r,int N) {
    bool ok=true;
    printf("%s",name.c_str());
    for(int m:{5,8,12,16}) {
        double v=rel(r.ref,r.sim,m*N);
        printf(" M%d=%.7f%%",m,100*v);
        ok &= v<.00025;
    }
    puts(""); return ok;
}
// Reconstruct both operand replicas, then read each WMMA output by lane.
void fragments() {
    for(int M:{5,8,12,16}) {
        int a[32][16],b[32][16],y[16][16]={};
        for(int l=0;l<32;l++) for(int k=0;k<16;k++) {
            a[l][k]=l%16<M?17*(l%16)+k+1:0;
            b[l][k]=1+3*(l%16)+5*k;
        }
        for(int l=0;l<32;l++) for(int i=0;i<8;i++) {
            int m=token(l,i);
            for(int k=0;k<16;k++)
                y[m][l%16]+=a[m+16*(l/16)][k]*b[l][k];
        }
        for(int m=0;m<16;m++) for(int n=0;n<16;n++) {
            int ref=0;
            if(m<M) for(int k=0;k<16;k++) ref+=(17*m+k+1)*(1+3*n+5*k);
            assert(y[m][n]==ref);
        }
    }
}
// Simulate each wave's four vector stores and four transposed reads.
Weights transpose(const Weights &w,int N,int B,int T){
    Weights dst(w.size());
    vector<int> coverage(N);
    int groups=(N+64*T-1)/(64*T);
    for(int wg=0;wg<groups;wg++) for(int wave=0;wave<4;wave++){
        int n=base_row(wg,wave,T);
        if(n>=N) continue;
        assert(n+16*T<=N);
        for(int i=0;i<16*T;i++) assert(++coverage[n+i]==1);
    }
    assert(count(coverage.begin(),coverage.end(),1)==N);
    #pragma omp parallel for
    for(int wg=0;wg<groups;wg++) for(int wave=0;wave<4;wave++){
        int n=base_row(wg,wave,T);
        if(n>=N) continue;
        for(int b=0;b<B;b++) for(int j=0;j<T;j++){
            uint8_t buf[128][16];
            int base=(n+16*j)*B+b;
            for(int i=0;i<4;i++) for(int l=0;l<32;l++){
                int r=4*i+l/8;
                memcpy(buf[slot(r,l%8)],w[base+r*B].q+16*(l%8),16);
            }
            for(int l=0;l<32;l++){
                int r=l%16,idx=base+r*B;
                memcpy((char*)&dst[idx],&w[idx],16);
                for(int i=0;i<4;i++){
                    int c=2*i+l/16;
                    memcpy(dst[idx].q+c*16,buf[slot(r,c)],16);
                }
            }
        }
    }
    assert(!memcmp(dst.data(),w.data(),w.size()*144));
    return dst;
}
struct Case {int n,k; Vec a; Weights w;};
Case fixture(string op,int m){
    int k=6656,n=19968;
    string src=op;
    if(op=="down") swap(k,n);
    else if(op=="attn_q"||op=="attn_gate") {
        n=4096; src=op=="attn_q"?"gate":"up";
    } else if(op=="attn_o") {
        k=4096; n=6656; src="down";
    } else if(op=="lm_head"){n=202048;src="gate";}
    else if(op!="gate"&&op!="up") throw runtime_error(op);
    auto w=read_data<Block>(src+".q4k",min(n,19968)*k/256);
    if(op=="lm_head"){
        int period=w.size();
        w.resize(n*k/256);
        for(int i=period;i<int(w.size());i++) w[i]=w[i%period];
    }
    if(!uniform(w)) throw runtime_error("nonuniform W");
    auto a=read_data<float>("activation.f32",m*6656);
    if(op=="down") {
        auto input=[&](string name){
            auto x=read_data<Block>(name+".q4k",n*k/256);
            if(!uniform(x)) throw runtime_error("nonuniform FFN");
            return mat(a,x,m,k,n,1);
        };
        auto g=input("gate"); fuse(g,input("up")); a=move(g.sim);
    } else if(op=="attn_o") {
        for(int i=1;i<m;i++) memmove(a.data()+i*k,a.data()+i*6656,k*4);
        a.resize(m*k);
    }
    return {n,k,move(a),move(w)};
}
// Include all tail rows and sample both ends of the vocabulary.
int rows(int n){return n==202048?4096:n;}
int source(int n,int i){return i<rows(n)/2?i:n-rows(n)+i;}
Result sample(const Case &c,const Weights &w,int m,int p){
    if(rows(c.n)==c.n) return mat(c.a,w,m,c.n,c.k,p);
    int B=c.k/256;
    Weights subset(rows(c.n)*B);
    for(int i=0;i<rows(c.n);i++) copy_n(&w[source(c.n,i)*B],B,&subset[i*B]);
    return mat(c.a,subset,m,rows(c.n),c.k,p);
}
// Hash the same row-major M16 output checked by memcmp (M5/8/12 are prefixes).
void hash_output(const Vec &y,string label){
    printf("%s sha256 ",label.c_str());
    fflush(stdout);
    FILE *pipe=popen("sha256sum","w");
    if(!pipe) throw runtime_error("sha256sum");
    auto n=fwrite(y.data(),4,y.size(),pipe);
    if(pclose(pipe)||n!=y.size()) throw runtime_error("hash failed");
}
int check(){
    fragments();
    for(int t=0;t<16;t++) for(int l=0;l<32;l++){
        int peer=l%16+16*(t%2);
        assert(peer%16==l%16 && 2*(t/2)+peer/16==t);
    }
    Block bad{}; bad.s[1]=1; assert(!uniform({bad}));
    for(string op:{"gate","up","down","attn_q","attn_gate","attn_o","lm_head"}){
        auto c=fixture(op,16);
        vector<Result> ref;
        for(int p:{1,2,4}){
            ref.push_back(sample(c,c.w,16,p));
            hash_output(ref.back().sim,op+" v2 p"+to_string(p));
        }
        for(int T:{1,2}){
            auto x=transpose(c.w,c.n,c.k/256,T);
            int i=0;
            for(int p:{1,2,4}){
                auto r=sample(c,x,16,p);
                assert(!memcmp(r.sim.data(),ref[i++].sim.data(),r.sim.size()*4));
                hash_output(r.sim,op+" n"+to_string(T*64)+" p"+to_string(p));
                if(!report(op+" N"+to_string(c.n)+" n"+to_string(T*64)+" p"+to_string(p)+" bitexact",r,rows(c.n))) return 1;
            }
        }
        fflush(stdout);
    }
    return 0;
}
int main(){ dispatch_tests(); return check(); }
