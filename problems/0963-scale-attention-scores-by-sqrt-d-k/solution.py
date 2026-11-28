import numpy as np


def stable_softmax_2d_rowwise(logits):
    maxi = np.max(logits,axis = -1)
    maxi = maxi[...,np.newaxis]
    logits = logits - maxi
    softmax = np.exp(logits)/np.sum(np.exp(logits),axis = -1 , keepdims = True)
    return softmax

def scaled_attention_weights(Q: np.ndarray, K: np.ndarray) -> list:
    d_k = Q.shape[-1]
    attention_scores = (Q @ K.T) / np.sqrt(d_k)
    attention_weights = stable_softmax_2d_rowwise(attention_scores)
    return attention_weights
