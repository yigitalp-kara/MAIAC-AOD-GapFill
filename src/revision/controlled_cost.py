"""Deterministic dense masked patch choice, no prediction-dependent sampling."""
import numpy as np


def choose_patch(tokens,geometry,observed5,mask,allowed,shape,side=64):
    size=int(np.prod(shape));ny,nx=shape;gy,gx=ny//side,nx//side
    if len(tokens)!=len(geometry) or observed5.shape!=geometry.shape or mask.size*8<size or len(allowed)!=size or len(set(tokens))!=len(tokens) or not gy or not gx:raise ValueError('Invalid bitmap/grid contract')
    mask=np.unpackbits(mask,count=size,bitorder='little').astype(bool)&allowed;allowed=np.asarray(allowed,bool)
    best=None
    def blocks(v):return v.reshape(shape)[:gy*side,:gx*side].reshape(gy,side,gx,side).sum(axis=(1,3))
    for i,token in enumerate(tokens):
        g=np.unpackbits(geometry[i],count=size,bitorder='little').astype(bool)&allowed;o=np.unpackbits(observed5[i],count=size,bitorder='little').astype(bool)&allowed
        if (o&~g).any():raise ValueError('Observed bitmap outside geometry')
        q=blocks(g&mask);s=blocks(o&~mask);score=np.minimum(q,s)
        for y,x in np.argwhere(score>0):
            key=(-int(score[y,x]),-int(q[y,x]),str(token),int(y),int(x))
            if best is None or key<best[0]:best=(key,i,int(q[y,x]),int(s[y,x]))
    if best is None:raise ValueError('No dense mask boundary patch')
    key,i,nq,ns=best;row,col=key[-2]*side,key[-1]*side
    patch=(np.arange(row,row+side)[:,None]*nx+np.arange(col,col+side)[None,:]).ravel();geo=np.unpackbits(geometry[i],count=size,bitorder='little').astype(bool)&allowed;query=patch[geo[patch]&mask[patch]]
    if len(query)!=nq:raise ValueError('Patch query count differs')
    return dict(token=str(tokens[i]),token_index=i,row=row,col=col,side=side,masked_query_rows=nq,retained_n5_patch_rows=ns,score=min(nq,ns)),patch,query
