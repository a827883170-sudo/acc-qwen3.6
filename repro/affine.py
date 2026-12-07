"""Batch/head-wise S' = S + D @ S + B in the checkout's [K,V] state layout."""
import torch


def summarize(key, value, g, beta, dtype=torch.float32):
    # The Qwen kernel normalizes in the input dtype before promoting to FP32.
    key = key * torch.rsqrt((key * key).sum(-1, keepdim=True) + 1e-6)
    # Solve the causal delta updates within each chunk as one lower-triangular
    # system. The two RHS blocks track dependence on incoming state and values.
    keys = key.transpose(1, 2).float()
    values = value.transpose(1, 2).float()
    gates = beta.transpose(1, 2).float().unsqueeze(-1)
    logs = g.transpose(1, 2).float()
    identity = torch.eye(keys.size(-1), device=key.device)
    total = None
    for start in range(0, keys.size(-2), 32):
        span = slice(start, start + 32)
        k, v, gate = keys[..., span, :], values[..., span, :], gates[..., span, :]
        cumulative = logs[..., span].cumsum(-1)
        # Only causal differences are needed; mask before exp to avoid overflow.
        decay = (cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2)).tril().exp()
        system = ((gate * k) @ k.mT * decay).tril(-1)
        rhs = torch.cat((gate * cumulative.exp().unsqueeze(-1) * k, gate * v), -1)
        solved = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
        weighted = k * (cumulative[..., -1:] - cumulative).exp().unsqueeze(-1)
        correction, bias = (weighted.mT @ solved).split((k.size(-1), v.size(-1)), dim=-1)
        residual = cumulative[..., -1, None, None].expm1() * identity - correction
        total = compose(total, (residual, bias))
    return tuple(t.to(dtype) for t in total)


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
