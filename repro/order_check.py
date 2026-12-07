"""Same-input attention replay after eviction; outputs are taken before gating."""
from unittest.mock import patch

import torch

from .run import q, run_mode


def dense_fp32(query, key, value, mask, scale):
    # CPU FP32 keeps the reference independent of CUDA fused kernels and TF32.
    query, key, value = (t.detach().to("cpu", torch.float32) for t in (query, key, value))
    groups = query.size(1) // key.size(1)
    scores = (query @ key.repeat_interleave(groups, 1).mT) * scale
    if mask is not None:
        mask = mask.cpu()
        if mask.dtype == torch.bool:
            scores.masked_fill_(~mask, float("-inf"))
        else:
            scores += mask.float()
    output = scores.softmax(-1) @ value.repeat_interleave(groups, 1)
    return output.transpose(1, 2).contiguous()


def tail_order(slots, expired):
    """Map physical positions after compaction to the same live logical tokens."""
    end = len(slots) - len(expired)
    donors = iter(token for token in slots[end:] if token not in expired)
    return [next(donors) if token in expired else token for token in slots[:end]]


def check_attention_order(lm, head, prefix, blocks, probe, window, emit):
    from .diagnose import error

    lengths = [part.size(1) for part, _ in blocks]
    end = prefix[0].size(1)
    slots = list(range(end))
    block_ids = []
    for n in lengths:
        block_ids.append(list(range(end, end+n)))
        end += n
    permutation = None
    checking = None
    seen = set()
    registry = q.ALL_ATTENTION_FUNCTIONS
    expected_layers = {idx for idx, layer in enumerate(lm.layers) if hasattr(layer, "self_attn")}

    def observe(event, step, cache, offset):
        nonlocal slots, permutation, checking
        if event == "evict":
            slots = tail_order(slots, set(block_ids[step-window]))
            physical = slots + block_ids[step]
            logical = {token: i for i, token in enumerate(sorted(physical))}
            permutation = [logical[token] for token in physical]
            checking = step
        else:
            slots.extend(block_ids[step])
            permutation = checking = None

    class Replay:
        def get_interface(self, name, fallback):
            native = registry.get_interface(name, fallback)
            if checking is None:
                return native

            def compare(module, query, key, value, mask, **kw):
                if name not in ("sdpa", "eager") or kw.get("dropout", 0) or kw.get("position_bias") is not None:
                    raise ValueError(f"Unsupported attention settings for replay: {name}")
                if mask is None and query.size(-2) > 1 and module.is_causal:
                    raise ValueError("Cached multiframe replay requires an explicit causal mask")
                if len(permutation) != key.size(-2):
                    raise ValueError("Logical token count differs from KV length")
                order = torch.tensor(permutation, device=key.device)
                if mask is not None and not torch.equal(mask.index_select(-1, order), mask):
                    raise ValueError("Tail permutation changed query visibility")
                logical, weights = native(module, query, key, value, mask, **kw)
                repeat, _ = native(module, query, key, value, mask, **kw)
                pk, pv = key.index_select(-2, order), value.index_select(-2, order)
                physical, _ = native(module, query, pk, pv, mask, **kw)
                ref = dense_fp32(query, key, value, mask, kw["scaling"])
                ref_phys = dense_fp32(query, pk, pv, mask, kw["scaling"])
                emit(dict(kind="attention_order", block=checking, layer=module.layer_idx,
                          backend=name, dtype=str(query.dtype), q_tokens=query.size(-2),
                          kv_tokens=len(order), moved_slots=sum(i != j for i,j in enumerate(permutation)),
                          native_repeat=error(repeat, logical), native_permutation=error(physical, logical),
                          fp32_permutation=error(ref_phys, ref), logical_vs_fp32=error(logical.cpu(), ref),
                          physical_vs_fp32=error(physical.cpu(), ref_phys)))
                seen.add((checking, module.layer_idx))
                return logical, weights
            return compare

    with patch.object(q, "ALL_ATTENTION_FUNCTIONS", Replay()):
        run_mode(lm, head, prefix, blocks, probe, window, "tree", observer=observe)
    if not expected_layers or seen != {(i, l) for i in range(window, len(blocks)) for l in expected_layers}:
        raise RuntimeError("Incomplete post-eviction attention replay")
