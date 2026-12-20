#pragma once
#include "dispatch.h"
namespace muse {
inline bool projection(const ggml_tensor *t,const ggml_tensor *x,int n) {
    if(!t || t->op!=GGML_OP_MUL_MAT || !x || t->src[1]!=x || t->src[2] ||
       t->view_src || t->op_params[0] || t->op_params[1] || t->op_params[3] ||
       !(t->flags&GGML_TENSOR_FLAG_COMPUTE)) return false;
    auto w=t->src[0];
    return w && w->op==GGML_OP_NONE && w->type==GGML_TYPE_Q4_K &&
        w->ne[0]==6656 && w->ne[1]==n && x->ne[0]==6656 &&
        x->type==GGML_TYPE_F32 && t->type==GGML_TYPE_F32 &&
        t->ne[0]==n && t->ne[1]==x->ne[1];
}
// Before allocation only. Move immutable leaf projections to the first use
// of x, retaining every other node and its relative order.
template<class Immutable>
inline bool group_attention(ggml_cgraph *g,int i,Immutable immutable) {
    auto a=g->nodes+i;
    auto x=a[0]->src[1];
    if(!projection(a[0],x,4096) && !projection(a[0],x,256)) return false;
    int pos[4],large=0,small=0;
    for(int j=0;j<64 && i+j<g->n_nodes;j++) {
        auto t=a[j];
        if(t->view_src && t->op!=GGML_OP_VIEW && t->op!=GGML_OP_RESHAPE &&
           t->op!=GGML_OP_PERMUTE && t->op!=GGML_OP_TRANSPOSE &&
           (t->view_src==x || t->view_src==x->view_src)) return false;
        if(projection(t,x,4096) && large<2) pos[large++]=j;
        if(projection(t,x,256) && small<2) pos[2+small++]=j;
        if(large==2 && small==2) {
            // No earlier writes into pre-assigned output storage. Leaf weights
            // must already be immutable; no dependency may be pulled forward.
            for(int k:pos) {
                auto node=a[k];
                auto w=node->src[0];
                if(node->data || !immutable(w) || w->view_src || !ggml_is_contiguous(w) ||
                   w->ne[2]!=1 || w->ne[3]!=1) return false;
                for(int h=0;h<k;h++)
                    if(a[h]->view_src==w || a[h]==w || a[h]==x) return false;
            }
            ggml_tensor *order[64];
            int end=4;
            for(int k=0;k<4;k++) order[k]=a[pos[k]];
            for(int k=0;k<=j;k++)
                if(std::find(pos,pos+4,k)==pos+4) order[end++]=a[k];
            std::copy(order,order+end,a);
            return true;
        }
    }
    return false;
}
template<class Device,class Uses>
bool match(ggml_cgraph *g,int i,bool glu,bool fusion,Device device,Uses uses) {
    int count=glu?2:4;
    if(fusion || i<0 || i+(glu?3:4)>g->n_nodes) return false;
    auto a=g->nodes+i;
    auto x=a[0]->src[1];
    if(!x || x->ne[1]<5 || (x->ne[1]>16 && !prefill_group(glu,x->ne[1]))) return false;
    const ggml_tensor *list[10]={x};
    int len=1;
    for(int j=0;j<count;j++) {
        if(!projection(a[j],x,glu?19968:j<2?4096:256)) return false;
        int consumers=uses(i+j);
        bool output=a[j]->flags&GGML_TENSOR_FLAG_OUTPUT;
        if(glu ? (consumers!=1 || output) : (consumers<1 && !output)) return false;
        list[len++]=a[j]->src[0];
        list[len++]=a[j];
    }
    if(glu) {
        auto y=a[2];
        if(y->op!=GGML_OP_GLU || y->op_params[0]!=GGML_GLU_OP_SWIGLU ||
           y->op_params[1] || y->op_params[2] || y->op_params[3] ||
           y->src[0]!=a[0] || y->src[1]!=a[1] || y->src[2] || y->view_src ||
           !(y->flags&GGML_TENSOR_FLAG_COMPUTE) || y->type!=GGML_TYPE_F32 ||
           y->ne[0]!=19968 || y->ne[1]!=x->ne[1]) return false;
        list[len++]=y;
    }
    for(int j=0;j<len;j++) {
        auto t=list[j];
        if(t->ne[2]!=1 || t->ne[3]!=1 || !t->data || (uintptr_t(t->data)&15) ||
           !ggml_is_contiguous(t) || !device(t)) return false;
        for(int k=0;k<j;k++) {
            auto u=list[k];
            auto b=uintptr_t(t->data),c=uintptr_t(u->data);
            if(b>=c?b-c<ggml_nbytes(u):c-b<ggml_nbytes(t)) return false;
        }
    }
    return true;
}
}
