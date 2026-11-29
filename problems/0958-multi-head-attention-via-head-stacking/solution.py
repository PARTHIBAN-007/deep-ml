import numpy as np

def softmax(attn):
    maxi = np.max(attn, axis=-1, keepdims=True)
    attn = attn - maxi
    summ = np.sum(np.exp(attn), axis=-1, keepdims=True)
    return np.exp(attn) / summ

def multi_head_attention_stack(x, heads):
    x = np.array(x)
    heads = np.array(heads)
    
    batch_size, seq_len, d_model = x.shape
    num_heads, _, _, d_k = heads.shape
    
    qkv = x[:, np.newaxis, np.newaxis, :, :] @ heads[np.newaxis, :, :, :, :]
    
    q, k, v = np.split(qkv, 3, axis=2)
    
    q = q[:, :, 0, :, :]
    k = k[:, :, 0, :, :]
    v = v[:, :, 0, :, :]
    
    attn_scores = q @ np.transpose(k, axes=(0, 1, 3, 2))
    attn_scores = attn_scores / np.sqrt(d_k)
    
    mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9
    attn_scores = attn_scores + mask
    
    attn_weights = softmax(attn_scores)
    
    context_vector = attn_weights @ v
    
    context_vector = np.transpose(context_vector, axes=(0, 2, 1, 3))
    return context_vector.reshape(batch_size, seq_len, -1)