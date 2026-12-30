"""Frozen self-retrieval targets, one DeltaS trajectory, layer-specific answer KV."""

import random
import time
from contextlib import contextmanager
from types import SimpleNamespace

import torch
from lvbench_expand_eval import materialize
from lvbench_joint_eval import state
from lvbench_p12_eval import Study as Parent
from lvbench_p12_policy import FRAME, SINK, digest
from lvbench_p13a_views import PREFIX, decode_target
from memory_route import isolated, sync


class SuffixPages:
    """Slice the attention dimension on CPU, before packing and transfer."""

    def __init__(self, pages, count):
        self.pages = pages
        self.count = count

    def __getitem__(self, index):
        return self.pages[index][:, -self.count :]


class AttentionSubset:
    def __init__(self, layers):
        self.layers = layers

    def get_seq_length(self):
        return self.layers[0].keys.size(2)


def restore(batch, router, ids, count):
    cache = isolated(batch.cache)
    slots = [i for i, l in enumerate(cache.layers) if hasattr(l, "keys")]
    if not 0 <= count <= len(slots):
        raise ValueError("Invalid suffix")
    if not count:
        return cache, 0, 0.0
    slots = slots[-count:]
    subset = AttentionSubset([cache.layers[i] for i in slots])
    h = SimpleNamespace(
        location=router.h.location, pages=SuffixPages(router.h.pages, count)
    )
    selected, size, h2d = materialize(
        subset, SimpleNamespace(hot=router.hot, h=h), ids, batch.model.device
    )
    for i, layer in zip(slots, selected.layers, strict=True):
        cache.layers[i] = layer
    return cache, size, h2d


@contextmanager
def suffix_masks(attn, count, past):
    """HF builds a shared mask from the first attention layer. For suffix
    layers keep original RoPE positions but align causality to their own KV."""
    handles = []
    masks = {}

    def adjust(module, args, kwargs):
        x = kwargs["hidden_states"]
        q = x.shape[1]
        original = kwargs["attention_mask"]
        if original is None and q == 1:
            return
        if original is None or original.ndim != 4 or original.shape[-2] != q:
            raise ValueError("Expected unpadded eager/SDPA attention")
        key = (x.device, original.dtype)
        if key not in masks:
            allowed = torch.ones(
                (1, 1, q, past + q), device=x.device, dtype=torch.bool
            ).tril(past)
            if original.dtype == torch.bool:
                masks[key] = allowed
            else:
                masks[key] = original.new_zeros(allowed.shape).masked_fill_(
                    ~allowed, torch.finfo(original.dtype).min
                )
        kwargs["attention_mask"] = masks[key]

    try:
        if 0 < count < len(attn):
            for a in attn[-count:]:
                handles.append(a.register_forward_pre_hook(adjust, with_kwargs=True))
        yield
    finally:
        for h in handles:
            h.remove()


class Study(Parent):
    def read_suffix(self, batch, router, attn, ids, count, item, offset):
        device = self.model.device
        sync(device)
        start = time.perf_counter()
        cache, size, h2d = restore(batch, router, ids, count)
        probe = self.probe(item["prompt"], offset)
        sync(device)
        ready = time.perf_counter()
        with suffix_masks(attn, count, len(ids)):
            pred = self.predict(cache, probe)
        sync(device)
        end = time.perf_counter()
        lengths = [
            l.keys.size(2) - probe[0].size(1)
            for l in cache.layers
            if hasattr(l, "keys")
        ]
        if lengths != [len(router.hot)] * (len(attn) - count) + [len(ids)] * count:
            raise ValueError("KV lengths changed unexpectedly")
        return dict(
            **pred,
            lengths=lengths,
            h2d_bytes=size,
            h2d_ms=h2d,
            prepare_ms=1000 * (ready - start),
            forward_ms=1000 * (end - ready),
            answer_ms=1000 * (end - start),
        )

    def replay(self, frames, items, source, counts):
        clock = SINK + FRAME * len(frames)
        targets = [decode_target(r, clock) for r in source["records"]]
        device = self.model.device
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        batch, router, attn, _, _ = self.ingest_phase(
            frames, "deltas", set().union(*targets)
        )
        h = router.h
        if len(attn) != max(counts):
            raise ValueError("Unexpected number of attention layers")
        changed = len(set(h.hot).difference(source["hot"]))
        if changed:
            print(
                f"  Compared to the old run {changed} hot rows changed. Using the same new trajectory for all suffixes."
            )
        meta, tensors = state(batch)
        snapshot = [t.clone() for t in tensors]
        rows = []
        offset = int(frames[-1][1].max()) + 1
        for j, (q, target, old) in enumerate(
            zip(items, targets, source["records"], strict=True)
        ):
            ids = PREFIX + sorted(target)
            order = list(counts)
            random.Random(f"{self.seed}:{q['question_id']}").shuffle(order)
            modes = {
                str(k): self.read_suffix(batch, router, attn, ids, k, q, offset)
                for k in order
            }
            rows.append(
                dict(
                    **q,
                    modes=modes,
                    cold=len(target.difference(router.hot)),
                    target_hash=digest(target),
                    previous=old["modes"]["Eself-D"]["prediction"],
                    probe=old["probe"],
                )
            )
            print(f"  QA {j + 1}/{len(items)} {q['question_id']}")
        after, current = state(batch)
        if meta != after or any(
            not torch.equal(x, y) for x, y in zip(snapshot, current, strict=True)
        ):
            raise RuntimeError("Live stream was modified")
        return {
            "records": rows,
            "changed": changed,
            "layers": [a.layer_idx for a in attn],
            "selected_bytes": h.bytes,
            "peak": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else 0,
        }
