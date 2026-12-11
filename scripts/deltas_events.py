"""Query-time restoration of complete visual events on the existing DeltaS carry backbone."""

import copy
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice

import torch
from deltas_stream import selection
from torch.nn import functional as F


@dataclass(frozen=True)
class Event:
    start: int
    stop: int
    blocks: int
    key_sum: torch.Tensor


class History:
    def __init__(self, prefix_length):
        self.hot = list(range(prefix_length))
        self.clock = prefix_length
        self.times = [-1] * prefix_length
        self.priority = [(0.0, 0.0)] * prefix_length
        self.rng = random.Random(7)
        self.events = []
        self.pages = []
        self.location = {}
        self.bytes = 0
        self.evictions = 0

    def fork(self):
        # Archive pages and Event records are immutable. Odd-frame branches only append.
        other = copy.copy(self)
        other.rng = copy.deepcopy(self.rng)
        for name in ("hot", "times", "priority", "events", "pages", "location"):
            setattr(other, name, getattr(self, name).copy())
        return other

    def advance(self, n, key, score, step, args):
        start = self.clock
        self.clock += n
        last = self.events[-1] if self.events else None
        if (
            last
            and last.blocks < args.event_blocks
            and F.cosine_similarity(last.key_sum, key, dim=0).item() >= args.event_cos
        ):
            self.events[-1] = Event(last.start, self.clock, last.blocks + 1, last.key_sum + key)
        else:
            self.events.append(Event(start, self.clock, 1, key))
        self.hot.extend(range(start, self.clock))
        self.times.extend([step] * n)
        self.priority.extend((score, self.rng.random()) for _ in range(n))
        return list(
            selection(
                self.times,
                self.priority,
                args.budget,
                args.sink,
                args.recent,
                args.buckets,
                "deltas",
            )
        )

    def archive(self, keep, drop, page):
        page_id = len(self.pages)
        self.location.update((self.hot[i], (page_id, j)) for j, i in enumerate(drop))
        self.pages.append(page)
        self.bytes += page.numel() * page.element_size()
        self.evictions += 1
        self.hot = [self.hot[i] for i in keep]
        self.times = [self.times[i] for i in keep]
        self.priority = [self.priority[i] for i in keep]

    def plan(self, query, args):
        """Select whole eligible events. Account for resident fragments in the same budget."""
        if not args.topk or not self.pages:
            return self.hot, []
        scores = F.cosine_similarity(
            torch.stack([e.key_sum for e in self.events]), query[None], dim=1
        )
        protected = set(self.hot[: args.sink] + self.hot[-args.recent :])
        chosen = []
        for j in torch.argsort(scores, descending=True, stable=True).tolist():
            event = self.events[j]
            ids = range(event.start, event.stop)
            if not any(i in self.location for i in ids):
                continue
            required = protected.union(ids)
            if len(required) > args.budget:
                continue
            chosen.append(
                {
                    "event_id": j,
                    "start": event.start,
                    "stop": event.stop,
                    "blocks": event.blocks,
                    "score": float(scores[j]),
                }
            )
            protected = required
            if len(chosen) == args.topk:
                break
        if not chosen:
            return self.hot, []
        slots = args.budget - len(protected)
        survivors = sorted(zip(self.priority, self.hot), reverse=True)
        extras = (i for _, i in survivors if i not in protected)
        return sorted(protected.union(islice(extras, slots))), chosen

    def materialize(self, cache, target):
        """Transfer only cold rows and merge with resident rows in absolute token order."""
        hot = {token: i for i, token in enumerate(self.hot)}
        missing = [i for i in target if i not in hot]
        if not missing:
            return 0, 0
        by_page = defaultdict(list)
        for token in missing:
            page, pos = self.location[token]
            by_page[page].append((token, pos))
        payloads, cold_ids = [], []
        for page, entries in by_page.items():
            ids, offsets = zip(*entries)
            payloads.append(self.pages[page][list(offsets)])
            cold_ids.extend(ids)
        layers = [layer for layer in cache.layers if hasattr(layer, "keys")]
        device = layers[0].keys.device
        payload = torch.cat(payloads).to(device)
        lookup = dict(hot)
        lookup.update((token, len(hot) + i) for i, token in enumerate(cold_ids))
        order = torch.tensor([lookup[i] for i in target], device=device)
        for j, layer in enumerate(layers):
            for kv, attr in enumerate(("keys", "values")):
                restored = payload[:, j, kv].transpose(0, 1).unsqueeze(0)
                merged = torch.cat((getattr(layer, attr), restored), dim=2)
                setattr(layer, attr, merged.index_select(2, order))
        return len(missing), payload.numel() * payload.element_size()


def batch_cache(cache, rows):
    """Independent subset of a populated Qwen3.5 dynamic hybrid cache."""
    out = copy.copy(cache)
    out.layers = []
    for src in cache.layers:
        layer = copy.copy(src)
        if hasattr(src, "keys"):
            layer.keys = src.keys.index_select(0, rows)
            layer.values = src.values.index_select(0, rows)
        if hasattr(src, "recurrent_states"):
            for name in ("recurrent_states", "conv_states"):
                states = getattr(src, name)
                setattr(layer, name, {k: v.index_select(0, rows) for k, v in states.items()})
        out.layers.append(layer)
    return out


def gather_tokens(tensor, indices):
    return tensor.gather(
        2, indices[:, None, :, None].expand(-1, tensor.size(1), -1, tensor.size(3))
    )


def forward(lm, parts, cache):
    device = next(lm.parameters()).device
    return lm(
        inputs_embeds=torch.cat([x for x, _ in parts], 0).to(device),
        position_ids=torch.cat([p for _, p in parts], 1).to(device),
        past_key_values=cache,
        use_cache=True,
    )


class EventBatch:
    """Each GPU batch row owns its own hot selection, GDN states and CPU index."""

    def __init__(self, model, prefixes, args):
        self.model = model
        self.lm = model.model.language_model
        self.attn = next(l.self_attn for l in self.lm.layers if hasattr(l, "self_attn"))
        self.cache = forward(self.lm, prefixes, None).past_key_values
        self.histories = [History(x.size(1)) for x, _ in prefixes]
        self.step = 0
        self.args = args

    def subset(self, rows, *, fork_history=False):
        other = copy.copy(self)
        ids = torch.tensor(rows, device=self.model.device)
        other.cache = batch_cache(self.cache, ids)
        other.histories = [
            self.histories[i].fork() if fork_history else self.histories[i] for i in rows
        ]
        return other

    def append(self, parts):
        states = [
            l.recurrent_states[0] for l in self.cache.layers if hasattr(l, "recurrent_states")
        ]
        before = [x.clone() for x in states]
        keys = []

        # q_norm/k_norm see normalized heads before multimodal rotary encoding.
        def collect(_module, _inputs, out):
            keys.append(F.normalize(out.float().mean(1).flatten(1), dim=1).cpu())

        handle = self.attn.k_norm.register_forward_hook(collect)
        try:
            self.cache = forward(self.lm, parts, self.cache).past_key_values
        finally:
            handle.remove()
        after = [l.recurrent_states[0] for l in self.cache.layers if hasattr(l, "recurrent_states")]
        ratios = [
            (y.float() - x.float()).flatten(1).norm(dim=1)
            / x.float().flatten(1).norm(dim=1).clamp_min(1e-12)
            for x, y in zip(before, after)
        ]
        scores = torch.stack(ratios).mean(0).tolist()
        del before
        n = parts[0][0].size(1)
        keep = [
            h.advance(n, key, score, self.step, self.args)
            for h, key, score in zip(self.histories, keys[0], scores)
        ]
        self.step += 1
        length = len(self.histories[0].hot)
        if length <= self.args.budget:
            return
        drop = [sorted(set(range(length)).difference(k)) for k in keep]
        kept = torch.tensor(keep, device=self.model.device)
        lost = torch.tensor(drop, device=self.model.device)
        tiles = []
        for layer in self.cache.layers:
            if hasattr(layer, "keys"):
                pair = []
                for attr in ("keys", "values"):
                    old = getattr(layer, attr)
                    pair.append(gather_tokens(old, lost).transpose(1, 2))
                    setattr(layer, attr, gather_tokens(old, kept))
                tiles.append(torch.stack(pair, dim=2))
        pages = torch.stack(tiles, dim=2)  # B, dropped, layers, K/V, heads, head_dim
        for h, k, d, page in zip(self.histories, keep, drop, pages):
            h.archive(k, d, page.to("cpu", copy=True).contiguous())

    def answer(self, row, probe, stem_tokens):
        """Paired logits. Charge the initial query pass, rerank, transfer and reread."""

        def sync():
            if probe[0].is_cuda:
                torch.cuda.current_stream().synchronize()

        def read(cache):
            out = forward(self.lm, [probe], cache)
            return self.model.lm_head(out.last_hidden_state[:, -1]).float().cpu()[0]

        history = self.histories[row]
        sync()
        start = time.perf_counter()
        queries = []
        branch = self.subset([row])
        handle = self.attn.q_norm.register_forward_hook(lambda m, inp, out: queries.append(out))
        try:
            hot = read(branch.cache)
        finally:
            handle.remove()
        del branch
        sync()
        base_ms = 1000 * (time.perf_counter() - start)
        chosen = []
        restored = byte_count = 0
        result = hot
        if self.args.topk and history.evictions:
            # Grouped-query heads share a KV head. Only the question stem drives retrieval.
            q = queries[0][0, :stem_tokens].float().mean(0)
            q = q.reshape(-1, self.attn.num_key_value_groups, self.attn.head_dim).mean(1)
            target, chosen = history.plan(q.flatten().cpu(), self.args)
            if chosen:
                branch = self.subset([row])
                restored, byte_count = history.materialize(branch.cache, target)
                result = read(branch.cache)
        sync()
        event_ms = 1000 * (time.perf_counter() - start)
        return (
            hot,
            result,
            {
                "events": chosen,
                "restored_tokens": restored,
                "h2d_bytes": byte_count,
                "archive_kv_bytes": history.bytes,
                "hot_ms": base_ms,
                "event_ms": event_ms,
            },
        )
