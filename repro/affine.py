"""Batch/head-wise S' = S + D @ S + B in the checkout's [K,V] state layout."""
import torch


def summarize(key, value, g, beta, dtype=torch.float32):
    # The Qwen kernel normalizes in the input dtype before promoting to FP32.
    key = key * torch.rsqrt((key * key).sum(-1, keepdim=True) + 1e-6)
    kdim = key.size(-1)
    a = torch.eye(kdim, device=key.device).expand(*key[:, 0].shape, kdim)
    b = key.new_zeros(*key[:, 0].shape, value.size(-1), dtype=torch.float32)
    for k, v, decay, gate in zip(key.float().unbind(1), value.float().unbind(1),
                                 g.float().exp().unbind(1), beta.float().unbind(1)):
        k = k.unsqueeze(-1)
        decay = decay[..., None, None]
        write = gate[..., None, None] * k
        a = decay * (a - write @ (k.mT @ a))
        b = decay * b
        b = b + write @ (v.unsqueeze(-2) - k.mT @ b)
    return (a - torch.eye(kdim, device=a.device)).to(dtype), b.to(dtype)


def compose(left, right):
    if left is None:
        return right
    if right is None:
        return left
    dtype = left[0].dtype
    d, b = (x.float() for x in left)
    e, c = (x.float() for x in right)
    return (d + e + e @ d).to(dtype), (b + e @ b + c).to(dtype)


def apply(state, summary):
    d, b = summary
    return state + d.float() @ state + b.float()


class Tree:
    def __init__(self, capacity):
        self.size = 1 << (capacity - 1).bit_length()
        self.nodes = [None] * (2 * self.size)

    def put(self, slot, summary):
        i = self.size + slot
        self.nodes[i] = summary
        while i > 1:
            i //= 2
            self.nodes[i] = compose(*self.nodes[2*i:2*i+2])

    def covering(self, start, stop):
        left, right = [], []
        start += self.size
        stop += self.size
        while start < stop:
            if start % 2:
                left.append(self.nodes[start])
                start += 1
            if stop % 2:
                stop -= 1
                right.append(self.nodes[stop])
            start //= 2
            stop //= 2
        return left + right[::-1]
