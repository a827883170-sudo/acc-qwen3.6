"""Frame-aligned Recent replay and interventions on archived full-attention KV."""

import copy
import hashlib
import random
import time
from types import SimpleNamespace

import torch
from deltas_events import Event, EventBatch, History, forward
from deltas_stream import selection
from torch.nn import functional as F

from repro.benchmark import letter_ids
from repro.full_stream import pair_frames
from repro.run import positions


def join(parts):
    x, p = zip(*parts)
    return torch.cat(x, 1), torch.cat(p, -1)


def frame_limits(budgets, prefix, tokens):
    return {b: (b - prefix) // tokens for b in budgets}


class RecentHistory(History):
    """One two-frame block per candidate, so random and ranked swaps cost the same."""

    def __init__(self, prefix, horizon):
        super().__init__(prefix)
        self.horizon = horizon
        self.first_page = 0
        self.page_start = prefix

    def archive(self, keep, drop, page):
        # Recent evicts contiguous ranges. Release complete pages older than the
        # expanded control. Forked odd-frame queries have private lists and maps.
        super().archive(keep, drop, page)
        while self.first_page < len(self.pages):
            old = self.pages[self.first_page]
            stop = self.page_start + len(old)
            if stop > self.clock - self.horizon:
                break
            for token in range(self.page_start, stop):
                del self.location[token]
            self.bytes -= old.numel() * old.element_size()
            self.pages[self.first_page] = None
            self.first_page += 1
            self.page_start = stop

    def advance(self, n, key, score, step, args):
        start = self.clock
        self.clock += n
        self.events.append(Event(start, self.clock, 1, key))
        self.hot.extend(range(start, self.clock))
        self.times.extend([step] * n)
        self.priority.extend((i, 0) for i in range(start, self.clock))
        return list(selection(self.times, self.priority, args.budget, args.sink, 0, 1, "recent"))


def eligible(history, block_tokens, start=0):
    # A question after an odd frame can leave one block straddling the hot/cold boundary.
    return [
        i
        for i, event in enumerate(history.events)
        if event.start >= start
        and event.stop - event.start == block_tokens
        and event.stop - 1 in history.location
    ]


def target_ids(history, selected, prefix, *, remove=False):
    cold = [
        i for j in sorted(selected) for i in range(history.events[j].start, history.events[j].stop)
    ]
    if (
        len(set(cold)) != len(cold)
        or not all(i in history.location for i in cold)
        or len(cold) >= len(history.hot) - prefix
    ):
        raise ValueError("Expected distinct cold blocks with room for recent context")
    return history.hot[:prefix] + ([] if remove else cold) + history.hot[prefix + len(cold) :]


def restrict(cache, prefix, keep):
    for layer in cache.layers:
        if hasattr(layer, "keys") and layer.keys.size(2) > prefix + keep:
            for attr in ("keys", "values"):
                x = getattr(layer, attr)
                setattr(layer, attr, torch.cat([x[:, :, :prefix], x[:, :, -keep:]], dim=2))


class Experiment:
    def __init__(self, model, tokenizer, prefix, tokens, args):
        self.model = model
        self.tok = tokenizer
        self.lm = model.model.language_model
        self.labels = letter_ids(tokenizer)
        self.prefix = prefix
        self.sink = prefix[0].size(1)
        self.tokens = tokens
        self.limits = frame_limits(args.budgets, self.sink, tokens)
        self.short = args.short
        self.long = max(args.budgets)
        self.topk = args.topk
        self.seed = args.seed
        if min(self.limits.values()) < 1 or self.limits[self.short] <= 2 * self.topk:
            raise ValueError(
                f"Frame capacities {self.limits} cannot fit topk={self.topk} and recent context"
            )

    def start(self, *, min_frames=0):
        args = SimpleNamespace(
            sink=self.sink, budget=self.sink + self.tokens * self.limits[self.short]
        )
        batch = EventBatch(self.model, [self.prefix], args)
        batch.histories = [
            RecentHistory(self.sink, max(min_frames, self.limits[self.long]) * self.tokens)
        ]
        return batch

    def probe(self, prompt, offset):
        text = prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = self.tok.encode(text, add_special_tokens=False, return_tensors="pt").to(
            self.model.device
        )
        return self.model.get_input_embeddings()(ids), positions(ids, offset)

    def predict(self, cache, probe):
        # This consumes a private cache. Questions never mutate the video stream.
        out = forward(self.lm, [probe], cache)
        scores = self.model.lm_head(out.last_hidden_state[:, -1])[0, self.labels].float().cpu()
        if not scores.isfinite().all():
            raise ValueError("Non-finite option logits")
        return {"prediction": "ABCD"[int(scores.argmax())], "logits": scores.tolist()}

    def reset(self, frames, prompt):
        # Fresh GDN, convolution and KV. Rebase all three position axes with the same shift.
        cache = forward(self.lm, [self.prefix], None).past_key_values
        offset = self.sink
        if frames:
            shift = int(frames[0][1].min()) - self.sink
            chunk = max(1, 2048 // self.tokens)
            for start in range(0, len(frames), chunk):
                x, p = join(frames[start : start + chunk])
                cache = forward(self.lm, [(x, p - shift)], cache).past_key_values
            offset = int(frames[-1][1].max()) + 1 - shift
        return self.predict(cache, self.probe(prompt, offset))

    def intervention(self, batch, item, probe, modes, forced=None, alternate=None):
        h = batch.histories[0]
        queries = []
        hook = batch.attn.q_norm.register_forward_hook(lambda m, x, out: queries.append(out))
        try:
            base = self.predict(batch.subset([0]).cache, probe)
        finally:
            hook.remove()
        modes[f"recent_{self.short}"] = base
        # Rank and ablate over the same horizon as the expanded cache.
        start = max(self.sink, h.clock - h.horizon)
        candidates = eligible(h, 2 * self.tokens, start)
        selected, random_ids = [], []
        if candidates:
            stem = item["prompt"].partition("\nA. ")[0]
            length = len(self.tok.encode(stem, add_special_tokens=False))
            query = queries[0][0, : max(1, length)].float().mean(0)
            query = query.reshape(-1, batch.attn.num_key_value_groups, batch.attn.head_dim).mean(1)
            scores = F.cosine_similarity(
                torch.stack([h.events[j].key_sum for j in candidates]),
                query.flatten().cpu()[None],
                dim=1,
            )
            order = torch.argsort(scores, descending=True, stable=True).tolist()
            selected = [candidates[i] for i in order[: self.topk]]
            seed = hashlib.sha256(f"{self.seed}:{item['id']}".encode()).digest()
            random_ids = random.Random(seed).sample(candidates, len(selected))

        def read(ids):
            if ids == h.hot:
                return base
            cache = batch.subset([0]).cache
            if all(i not in h.location for i in ids):
                restrict(cache, self.sink, len(ids) - self.sink)
            else:
                h.materialize(cache, ids)
            return self.predict(cache, probe)

        modes["event"] = read(target_ids(h, selected, self.sink))
        modes["random"] = read(target_ids(h, random_ids, self.sink))
        modes["trim"] = read(target_ids(h, selected, self.sink, remove=True))
        extended = [*range(self.sink), *range(start, h.clock)]
        if extended == h.hot:
            modes["restore"] = base
        else:
            cache = batch.subset([0]).cache
            h.materialize(cache, extended)
            if selected and alternate is None:
                # Hold GDN and all unmasked KV fixed. Compare deleting the retrieved
                # evidence from the expanded branch with deleting equally many random rows.
                for name, group in (("without_event", selected), ("without_random", random_ids)):
                    drop = {i for j in group for i in range(h.events[j].start, h.events[j].stop)}
                    keep = torch.tensor(
                        [k for k, i in enumerate(extended) if i not in drop],
                        device=self.model.device,
                    )
                    ablated = copy.deepcopy(cache)
                    for layer in ablated.layers:
                        if hasattr(layer, "keys"):
                            layer.keys = layer.keys.index_select(2, keep)
                            layer.values = layer.values.index_select(2, keep)
                    modes[name] = self.predict(ablated, probe)
                    del ablated
            modes["restore"] = self.predict(cache, probe)
            del cache
        audit = {
            "candidates": len(candidates),
            "selected": selected,
            "random": random_ids,
            "restored_tokens": 2 * self.tokens * len(selected),
        }
        if forced is not None:
            if forced not in candidates:
                raise ValueError("Oracle block is not fully evicted")
            hit = forced in selected
            oracle = selected if hit else [*selected[:-1], forced]
            ids = target_ids(h, oracle, self.sink)
            modes["oracle"] = modes["event"] if hit else read(ids)
            audit.update(
                target=forced,
                hit=hit,
                random_hit=forced in random_ids,
                chance=len(selected) / len(candidates),
                oracle=oracle,
            )
            if alternate is not None:
                # Causal intervention: replace only the indicated post-RoPE K and V,
                # preserving the original question positions, hot rows, GDN and all other blocks.
                cache = batch.subset([0]).cache
                h.materialize(cache, ids)
                offset = ids.index(h.events[forced].start)
                for layer, (k, v) in zip(
                    (l for l in cache.layers if hasattr(l, "keys")), alternate, strict=True
                ):
                    layer.keys[:, :, offset : offset + k.size(2)].copy_(k)
                    layer.values[:, :, offset : offset + v.size(2)].copy_(v)
                modes["flip"] = self.predict(cache, probe)
        return audit

    def natural(self, frames, items, evidence):
        schedule = {}
        for item in items:
            schedule.setdefault(item["at"], []).append(item)
        batch = self.start()
        caches = {b: copy.deepcopy(batch.cache) for b in self.limits if b != self.short}
        records = []

        def ask(at, branch, states):
            for item in schedule.get(at, []):
                prompt = item["prompt"]
                probe = self.probe(prompt, int(frames[at - 1][1].max()) + 1)
                modes = {"text": self.reset([], prompt)}
                # Unexpired reset windows with identical inputs share one forward.
                fresh = {}
                for b, limit in self.limits.items():
                    n = min(at, limit)
                    if n not in fresh:
                        fresh[n] = self.reset(frames[at - n : at], prompt)
                    modes[f"reset_{b}"] = fresh[n]
                    if b != self.short:
                        modes[f"recent_{b}"] = self.predict(copy.deepcopy(states[b]), probe)
                idx = evidence.get(item["id"])
                start = self.sink + (at - self.limits[self.long]) * self.tokens
                cold = idx is not None and idx in eligible(
                    branch.histories[0], 2 * self.tokens, start
                )
                audit = self.intervention(branch, item, probe, modes, idx if cold else None)
                records.append(
                    {
                        "question_id": item["id"],
                        "task": item["task"],
                        "video": item["video"],
                        "clue": item["clue"],
                        "at": at,
                        "answer": item["answer"],
                        "window": self.short,
                        "expired": branch.histories[0].evictions,
                        "evidence_block": idx,
                        "retrieval": audit,
                        "modes": modes,
                    }
                )

        def advance(states, part):
            for b in states:
                cache = forward(self.lm, [part], states[b]).past_key_values
                restrict(cache, self.sink, self.tokens * self.limits[b])
                states[b] = cache

        last_log = time.monotonic()
        for t in range(0, len(frames), 2):
            if time.monotonic() - last_log >= 60:
                print(
                    f"  replay {t}/{len(frames)} frames, {len(records)}/{len(items)} questions",
                    flush=True,
                )
                last_log = time.monotonic()
            if t + 1 in schedule:
                odd = batch.subset([0], fork_history=True)
                odd.append([frames[t]])
                states = copy.deepcopy(caches)
                advance(states, frames[t])
                ask(t + 1, odd, states)
                del states, odd
            if t + 2 <= len(frames):
                part = join(frames[t : t + 2])
                batch.append([part])
                advance(caches, part)
                ask(t + 2, batch, caches)
        if len(records) != len(items):
            raise ValueError("Missing question in chronological replay")
        return records

    def control(self, frames, cards, video, index):
        # A separate stream with a known visual fact in a uniformly chosen cold block.
        # Never inject cards into the real evaluation stream.
        count = self.limits[self.short]
        n = 2 * ((count + 1) // 2 + max(8, self.topk * 3))
        if len(frames) < n:
            return None
        rng = random.Random(f"{self.seed}:{index}")
        candidate_count = (n - count) // 2
        target, distractor = rng.sample(range(candidate_count), 2)
        color = index % 4
        foil = (color + rng.randint(1, 3)) % 4
        shape = rng.choice(["circle", "triangle"])
        other = "circle" if shape == "triangle" else "triangle"
        prompt = (
            f"What color was the large solid {shape} on the white card in the video?\n"
            "A. Red\nB. Green\nC. Blue\nD. Yellow\nAnswer with one letter (A, B, C or D)."
        )
        item = {"id": f"card_{index}", "prompt": prompt}
        clip = frames[:n].copy()

        def card_pair(j, kind, value):
            return [(cards[kind, value], frames[t][1]) for t in (2 * j, 2 * j + 1)]

        clip[2 * target : 2 * target + 2] = card_pair(target, shape, color)
        clip[2 * distractor : 2 * distractor + 2] = card_pair(distractor, other, rng.randrange(4))
        batch = self.start(min_frames=n)
        alternate = []
        for j, block in enumerate(pair_frames(clip)):
            if j == target:
                alt = batch.subset([0], fork_history=True)
                alt.append([join(card_pair(target, shape, foil))])
                alternate = [
                    (
                        l.keys[:, :, -2 * self.tokens :].clone(),
                        l.values[:, :, -2 * self.tokens :].clone(),
                    )
                    for l in alt.cache.layers
                    if hasattr(l, "keys")
                ]
                del alt
            batch.append([block])
        modes = {
            "visible": self.reset(clip[2 * target : 2 * target + 2], prompt),
            "full": self.reset(clip, prompt),
            "visible_foil": self.reset(card_pair(target, shape, foil), prompt),
        }
        probe = self.probe(prompt, int(clip[-1][1].max()) + 1)
        audit = self.intervention(batch, item, probe, modes, target, alternate)
        return {
            "question_id": item["id"],
            "video": video,
            "at": n,
            "window": self.short,
            "expired": batch.histories[0].evictions,
            "answer": "ABCD"[color],
            "foil": "ABCD"[foil],
            "shape": shape,
            "retrieval": audit,
            "modes": modes,
        }
