import numpy as np

def softmax(attn):
    maxi = np.max(attn,axis = -1)
    maxi = maxi[...,np.newaxis]
    attn = attn - maxi
    summ = np.sum(np.exp(attn),axis=-1,keepdims = True)
    return np.exp(attn) / summ


def additive_attention(query, keys, W_q, W_k, v):
    e_i = v.T @ np.tanh((W_q @ query.T)[:,np.newaxis] + W_k @ keys.T)
    alpha = softmax(e_i)
    return alpha , keys.T @ alpha