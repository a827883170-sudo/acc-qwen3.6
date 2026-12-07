"""Spool section 3.4 for a single HF DynamicCache stream."""
import torch


def fill_tail(cache, owners, expired):
    """Track the block occupying each physical slot after repeated relocations."""
    keep = len(owners) - owners.count(expired)
    holes = [i for i in range(keep) if owners[i] == expired]
    tail = [i for i in range(keep, len(owners)) if owners[i] != expired]
    assert len(tail) == len(holes)
    for layer in cache.layers:
        if hasattr(layer, "keys"):
            for name in ("keys", "values"):
                t = getattr(layer, name)
                if holes:
                    t[..., holes, :] = t[..., tail, :]
                setattr(layer, name, t[..., :keep, :])
    for dst, src in zip(holes, tail):
        owners[dst] = owners[src]
    del owners[keep:]


def rotate_keys(cache, rotary, delta):
    for layer in cache.layers:
        if not hasattr(layer, "keys"):
            continue
        keys = layer.keys
        pos = torch.full((3, 1, 1), -delta, device=keys.device)
        cos, sin = rotary(torch.empty(0, device=keys.device), pos)
        cos = cos / rotary.attention_scaling
        sin = sin / rotary.attention_scaling
        part = keys[..., :cos.size(-1)]
        first, second = part.float().chunk(2, -1)
        part.copy_(part.float() * cos + torch.cat((-second, first), -1) * sin)
