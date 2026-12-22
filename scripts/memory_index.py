"""Per-video Qwen retrieval index. The automatic path uses only the first Q and stem embeddings."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from memory_rank import shortlist


@contextmanager
def capture(modules):
    outputs = {}
    handles = []

    def watch(i):
        def record(module, inputs, out):
            outputs[i] = out[0].detach()

        return record

    try:
        for i, module in enumerate(modules):
            handles.append(module.register_forward_hook(watch(i)))
        yield outputs
    finally:
        for handle in handles:
            handle.remove()


def grouped(q, attn):
    return (
        q.float().reshape(len(q), -1, attn.num_key_value_groups, attn.head_dim).mean(2)
    )


def regions(x, tokens):
    # Two 10x18 merged patch grids, excluding the two frame delimiters.
    x = x.reshape(2, tokens, -1)
    if tokens == 182:
        return x[:, 1:-1].reshape(2, 2, 5, 2, 9, -1).float().mean((2, 4)).reshape(8, -1)
    return x.float().mean(1)


def cosine_max(k, q):
    # [blocks,visual tokens,dim] x [question tokens,dim]. Max over the visual tokens.
    k = F.normalize(k.float(), dim=-1)
    q = F.normalize(q.float(), dim=-1)
    return (k @ q.T).amax(1).mean(-1)


def late(keys, q, groups):
    # Token MaxSim with aligned GQA groups; head-wise version allows different patches per head.
    x = keys.float()
    pooled = q.reshape(len(q), x.size(2), groups, -1).mean(2)
    token = cosine_max(x.flatten(2), pooled.flatten(1))
    k = F.normalize(x, dim=-1).permute(2, 0, 1, 3).flatten(1, 2)
    query = F.normalize(q.reshape(len(q), x.size(2), groups, -1), dim=-1)
    query = query.permute(1, 3, 0, 2).flatten(2)
    head = (
        torch.bmm(k, query)
        .reshape(x.size(2), len(x), x.size(1), -1)
        .amax(2)
        .mean((0, 2))
    )
    return token, head


class VideoIndex:
    def __init__(self, lm, tokens, count):
        layers = [layer.self_attn for layer in lm.layers if hasattr(layer, "self_attn")]
        self.attn = [layers[j] for j in sorted({0, len(layers) // 2, len(layers) - 1})]
        self.tokens = tokens
        self.count = count
        self.i = 0

    def append(self, embeds, keys):
        if len(embeds) != 2 * self.tokens or self.i >= self.count:
            raise ValueError("Expected a complete block")
        key = keys[0].float()
        parts = regions(key, self.tokens)
        frames = embeds.reshape(2, self.tokens, -1)
        if self.tokens > 2:
            frames = frames[:, 1:-1]
            key = key.reshape(2, self.tokens, *key.shape[1:])[:, 1:-1].flatten(0, 1)
        visual = frames.float().mean(1)
        means = torch.stack(
            [keys[i].float().mean(0).flatten() for i in range(len(self.attn))]
        )
        # A positive scale shared across all heads of one token cancels in cosine scoring.
        codes = (
            (key * (127 / key.abs().amax((1, 2), keepdim=True).clamp_min(1e-8)))
            .round()
            .clamp(-127, 127)
            .to(torch.int8)
        )
        if self.i == 0:
            self.bank = {
                k: torch.empty((self.count, *v.shape), device=v.device, dtype=v.dtype)
                for k, v in zip(
                    ("codes", "parts", "visual", "means"),
                    (codes, parts, visual, means),
                    strict=True,
                )
            }
        for k, v in zip(
            ("codes", "parts", "visual", "means"),
            (codes, parts, visual, means),
            strict=True,
        ):
            self.bank[k][self.i].copy_(v)
        self.i += 1

    def seal(self):
        if self.i != self.count or not self.count:
            raise ValueError("Unexpected index length")
        for name in ("parts", "visual"):
            x = self.bank[name]
            x.sub_(x.mean((0, 1), keepdim=True))
        self.nbytes = sum(x.numel() * x.element_size() for x in self.bank.values())

    def rank(self, q, stem, cold):
        # All automatic query features precede the first full-attention lookup.
        bank = self.bank
        pooled = grouped(q, self.attn[0]).flatten(1)
        mean = F.cosine_similarity(bank["means"][:, 0], pooled.mean(0)[None], dim=-1)
        local = cosine_max(bank["parts"], pooled)
        visual = cosine_max(bank["visual"], stem)
        scores = dict(
            zip(
                ("mean", "local", "visual"),
                torch.stack((mean, local, visual)).cpu().numpy(),
                strict=True,
            )
        )
        ids = shortlist(scores, cold)
        scores["short"] = ids
        chosen = bank["codes"].index_select(0, torch.as_tensor(ids, device=q.device))
        # Bound the temporary similarity tensor even for unusually long question stems.
        step = max(1, min(32, 4_000_000 // (chosen.size(1) * q.size(1) * len(q))))
        mats = [
            torch.stack(late(k, q.float(), self.attn[0].num_key_value_groups))
            for k in chosen.split(step)
        ]
        scores["token"], scores["head"] = torch.cat(mats, dim=1).cpu().numpy()
        return scores

    def multilayer(self, queries, length):
        # Diagnostic only. Later Qs come from a full resident pass, never from the answer labels.
        scores = []
        for i, a in enumerate(self.attn):
            q = grouped(queries[i][:length], a).mean(0).flatten()
            s = F.cosine_similarity(self.bank["means"][:, i], q[None], dim=-1)
            scores.append((s - s.mean()) / s.std(unbiased=False).clamp_min(1e-7))
        return torch.stack(scores).mean(0).cpu().numpy()
