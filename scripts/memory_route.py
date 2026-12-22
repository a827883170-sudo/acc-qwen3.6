"""Serving path for a single video stream. No benchmark metadata or previous predictions."""

import copy
import time
from collections import defaultdict
from itertools import islice
from types import SimpleNamespace

import numpy as np
import torch
from deltas_events import EventBatch, History
from history_memory import join
from lvbench_answer_eval import AnswerExperiment, Views
from memory_index import VideoIndex, capture
from memory_rank import WINDOWS, route

from repro.run import q as qwen


def pack_page(x):
    """Symmetric int8 per KV head with a float32 scale stored inline as 4 bytes."""
    value = x.float()
    scale = value.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
    codes = (value / scale).round().clamp(-127, 127).to(torch.int8)
    return torch.cat([codes, scale.contiguous().view(torch.int8)], dim=-1)


def unpack_page(page, dtype):
    codes = page[..., :-4]
    scale = page[..., -4:].contiguous().view(torch.float32)
    return (codes.float() * scale).to(dtype)


class Archive(History):
    def __init__(self, sink, codec):
        super().__init__(sink)
        self.codec = codec

    def archive(self, keep, drop, page):
        super().archive(keep, drop, pack_page(page) if self.codec == "int8" else page)


def isolated(cache):
    # Shallow copy immutable attention tensors, clone the mutable state before any GDN update.
    out = copy.copy(cache)
    out.layers = []
    for src in cache.layers:
        layer = copy.copy(src)
        if hasattr(src, "recurrent_states"):
            for attr in ("conv_states", "recurrent_states"):
                setattr(
                    layer, attr, {i: t.clone() for i, t in getattr(src, attr).items()}
                )
        out.layers.append(layer)
    return out


class Router(Views):
    def __init__(self, h, sink, tokens):
        super().__init__(h, sink, tokens)
        n = (h.clock - sink) // (2 * tokens)
        self.events = (np.asarray(h.hot[sink:]) - sink) // (2 * tokens)
        self.cold = 2 * tokens - np.bincount(self.events, minlength=n)[:n]
        self.pool = np.flatnonzero(self.cold > 0)
        # Hot rows are in absolute time order. Keep their query-independent
        # component on the CPU so reranking needs only one stable vector sort.
        priority = {token: i for i, token in enumerate(self.order)}
        self.rows = np.asarray(h.hot[sink:])
        self.base = 0.6 * (
            1 - np.asarray([priority[i] for i in self.rows]) / len(self.hot)
        )
        self.victim_blocks = [
            (i - sink) // (2 * tokens)
            for i in reversed(self.order)
            if i not in self.pinned
        ]

    def choose(self, scores):
        order, tail, k, utility = route(scores, self.cold)
        # Compare incoming and outgoing rows at equal width *before* further pruning.
        # A single mostly-resident block cannot earn credit for its already hot rows.
        u = np.append(utility, 0.0)  # an odd final frame is protected

        gain = 0.0
        while k:
            pick = order[:k]
            # Count each missing row once. The lowest-priority unprotected rows
            # outside the selected blocks are exactly the W90 replacement victims.
            needed = int(self.cold[pick].sum())
            selected = set(pick.tolist())
            victims = list(
                islice((j for j in self.victim_blocks if j not in selected), needed)
            )
            if not needed or len(victims) != needed:
                raise ValueError("Invalid replacement")
            gain = float((self.cold[pick] @ u[pick] - u[victims].sum()) / needed)
            if gain > 0:
                break
            k -= 1
        blocks = order[:k].tolist()
        width = WINDOWS[k]
        if not k or width == 11:
            ids = self.select(width, blocks)
        else:
            # Prioritize residents by within-video ranks, avoiding incomparable raw scales.
            fixed = self.pinned.copy()
            for j in blocks:
                fixed.update(range(self.h.events[j].start, self.h.events[j].stop))
            rank = np.searchsorted(np.sort(utility), u, side="left") / len(utility)
            scores = self.base + 0.4 * rank[self.events]
            free = (self.rows < self.h.clock - 5 * self.tokens) & ~np.isin(
                self.events, blocks
            )
            remaining = self.sink + width * self.tokens - len(fixed)
            keep = np.argsort(-scores[free], kind="stable")[:remaining]
            ids = sorted(fixed.union(self.rows[free][keep].tolist()))
        return {"blocks": blocks, "frames": width, "tail": tail, "gain": gain}, ids

    def fill(self, cache, ids, device):
        # Execute on a private cache. GDN layers before the first attention may already
        # have processed the question. Do not overwrite their updated states.
        if ids is self.h.hot:
            # DynamicLayer.update replaces K/V by torch.cat. Avoid relying on shared writes.
            for layer in cache.layers:
                if hasattr(layer, "keys"):
                    layer.keys = layer.keys.clone()
                    layer.values = layer.values.clone()
            return 0, 0
        cold = defaultdict(list)
        take = []
        for dst, i in enumerate(ids):
            if i not in self.hot:
                page, j = self.h.location[i]
                cold[page].append((dst, j))
            take.append(self.hot.get(i, 0))
        take = torch.tensor(take, device=device)
        transfer = 0
        dest = []
        if cold:
            pages = []
            for page, rows in cold.items():
                where, j = zip(*rows)
                pages.append(self.h.pages[page][list(j)])
                dest.extend(where)
            scatter = torch.tensor(dest, device=device)
            payload = torch.cat(pages).to(device)
            transfer = payload.numel() * payload.element_size()
            if self.h.codec == "int8":
                dtype = next(l.keys.dtype for l in cache.layers if hasattr(l, "keys"))
                payload = unpack_page(payload, dtype)
        layers = [l for l in cache.layers if hasattr(l, "keys")]
        for j, layer in enumerate(layers):
            for kv, name in enumerate(("keys", "values")):
                view = getattr(layer, name).index_select(2, take)
                if cold:
                    view.index_copy_(
                        2, scatter, payload[:, j, kv].transpose(0, 1).unsqueeze(0)
                    )
                setattr(layer, name, view)
        if cache.get_seq_length() != len(ids):
            raise ValueError("Bad answer cache length")
        return len(dest), transfer


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Memory(AnswerExperiment):
    """One prefix trajectory and an independent query-time adaptive read."""

    def ingest_index(self, frames, codec):
        args = SimpleNamespace(
            sink=self.sink,
            budget=self.short,
            recent=5 * self.tokens,
            buckets=4,
            event_blocks=1,
        )
        batch = EventBatch(self.model, [self.prefix], args)
        history = Archive(self.sink, codec)
        history.rng.seed(self.seed)
        batch.histories = [history]
        index = VideoIndex(self.lm, self.tokens, len(frames) // 2)
        last = time.monotonic()
        with capture([a.k_norm for a in index.attn]) as keys:
            for i in range(0, len(frames), 2):
                x, p = join(frames[i : i + 2])
                x = x.to(self.model.device)
                keys.clear()
                batch.append([(x, p)])
                if i + 1 < len(frames):
                    index.append(x[0], keys)
                if time.monotonic() - last >= 30:
                    print(
                        f"  DeltaS + index {min(i + 2, len(frames))}/{len(frames)} · CPU KV {history.bytes / 2**30:.2f} GiB"
                    )
                    last = time.monotonic()
        index.seal()
        return batch, index, Router(history, self.sink, self.tokens)

    def adaptive(self, batch, index, router, prompt, stem, offset):
        """The model sees only the question. Decide before reading any attention KV."""
        device = self.model.device
        sync(device)
        start = time.perf_counter()
        x, pos = self.probe(prompt, offset)
        length = len(self.tok.encode(stem, add_special_tokens=False))
        if not 0 < length <= x.size(1):
            raise ValueError("Bad question stem")
        cache = isolated(batch.cache)
        lm = self.lm
        rotary = lm.rotary_emb(x, pos)
        mask_args = {
            "config": lm.config,
            "inputs_embeds": x,
            "attention_mask": None,
            "past_key_values": cache,
            "position_ids": None,
        }
        linear = qwen.create_recurrent_attention_mask(**mask_args)
        first = index.attn[0].layer_idx
        hidden = x
        for layer in lm.layers[:first]:
            hidden = layer(
                hidden,
                position_embeddings=rotary,
                past_key_values=cache,
                attention_mask=linear,
                use_cache=True,
            )
        # Project only the first query tap twice. No decoder block or GDN step is replayed.
        a = index.attn[0]
        inp = lm.layers[first].input_layernorm(hidden)
        query = a.q_proj(inp).view(1, x.size(1), -1, 2 * a.head_dim).chunk(2, -1)[0]
        query = a.q_norm(query)[0, :length]
        sync(device)
        before_rank = time.perf_counter()
        scores = index.rank(query, x[0, :length], router.cold)
        decision, ids = router.choose(scores)
        ranked = time.perf_counter()
        n, size = router.fill(cache, ids, device)
        # The mask is built AFTER the cache resize, with absolute multimodal positions intact.
        full = qwen.create_causal_mask(**mask_args)
        sync(device)
        ready = time.perf_counter()
        for layer in lm.layers[first:]:
            hidden = layer(
                hidden,
                position_embeddings=rotary,
                past_key_values=cache,
                attention_mask=full if hasattr(layer, "self_attn") else linear,
                use_cache=True,
            )
        logits = (
            self.model.lm_head(lm.norm(hidden)[:, -1])[0, self.labels].float().cpu()
        )
        stop = time.perf_counter()
        if not logits.isfinite().all():
            raise ValueError("Nonfinite option logits")
        pred = dict(
            prediction="ABCD"[int(logits.argmax())],
            logits=logits.tolist(),
            query_ms=1000 * (stop - start),
            rank_ms=1000 * (ranked - before_rank),
            prepare_ms=1000 * (ready - ranked),
            restored=n,
            bytes=size,
            **decision,
        )
        return pred, ids, scores
