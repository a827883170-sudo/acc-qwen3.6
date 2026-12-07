"""Layerwise diagnostics on fixed GDN inputs and logical attention-cache slots."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import torch

from .affine import apply, summarize
from .run import positions, q, run_mode, tiny, video_blocks


def error(actual, expected):
    diff = actual.float() - expected.float()
    if not torch.isfinite(diff).all():
        raise FloatingPointError("Nonfinite diagnostic tensor")
    norm = expected.float().norm().item()
    return {"max_abs": diff.abs().max().item(), "relative_frobenius": diff.norm().item() / norm if norm else None}


def gdn_check(lm, prefix, blocks, emit):
    # Run an uninterrupted stream; preserve each kernel's exact initial state.
    cache = lm(inputs_embeds=prefix[0], position_ids=prefix[1], use_cache=True).past_key_values
    accumulated = {}

    def wrap(fn, idx):
        def compare(query, key, value, **kw):
            initial = kw["initial_state"].float().clone()
            _, ref = q.torch_recurrent_gated_delta_rule(
                query.float(), key.float(), value.float(), kw["g"].float(), kw["beta"].float(),
                initial, True, use_qk_l2norm_in_kernel=True)
            full = summarize(key, value, kw["g"], kw["beta"])
            rounded = tuple(x.bfloat16() for x in full)
            approx = apply(initial, full)
            propagated = apply(accumulated.get(idx, initial), rounded)
            accumulated[idx] = propagated
            out, live = fn(query, key, value, **kw)
            emit(dict(kind="gdn", block=step, layer=idx, tokens=key.size(1),
                      kernel=f"{fn.__module__}.{fn.__name__}", initial_norm=initial.norm().item(),
                      kernel_vs_fp32=error(live, ref), summary_vs_fp32=error(approx, ref),
                      summary_vs_kernel=error(approx, live),
                      bf16_storage_vs_fp32_storage=error(apply(initial, rounded), approx),
                      accumulated_bf16_vs_kernel=error(propagated, live)))
            return out, live
        return compare

    with ExitStack() as stack:
        for idx, layer in enumerate(lm.layers):
            if hasattr(layer, "linear_attn"):
                for name in ("chunk_gated_delta_rule", "recurrent_gated_delta_rule"):
                    fn = getattr(layer.linear_attn, name)
                    stack.enter_context(patch.object(layer.linear_attn, name, wrap(fn, idx)))
        # A genuine cached single-token continuation also exercises the recurrent kernel.
        x, pos = blocks[-1]
        probe_pos = positions(pos[0, :, :1], int(pos.max()) + 1)
        for step, (x, pos) in enumerate([*blocks, (x[:, -1:], probe_pos)]):
            cache = lm(inputs_embeds=x, position_ids=pos, past_key_values=cache, use_cache=True).past_key_values


def shifted_keys(keys, inv_freq, offset):
    """Independent common-shift rotation oracle for default Qwen M-RoPE."""
    angle = -offset * inv_freq.float().cpu()
    n = angle.numel()
    a, b = keys.float()[..., :2*n].chunk(2, -1)
    return torch.cat((a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos(),
                      keys[..., 2*n:].float()), -1)


def kv_check(lm, head, prefix, blocks, probe, window, limit, emit):
    # The oracle tracks unique token IDs, including intra-block order. Cached
    # reference append deltas suffice for both append and eviction comparisons.
    reference = {}
    lengths = [x.size(1) for x, _ in blocks]
    start = prefix[0].size(1)
    ids = []
    for length in lengths:
        ids.append(list(range(start, start + length)))
        start += length
    prefix_ids = list(range(prefix[0].size(1)))
    sequential, _ = run_mode(lm, head, prefix, blocks, probe, window, "scan")
    for mode, threshold in [("tree", None), ("tree_fill", None), ("tree_fill", limit)]:
        slots = prefix_ids.copy()
        previous = {}
        def observe(event, step, cache, offset):
            if event == "evict":
                expired = set(ids[step-window])
                kept = len(slots) - len(expired)
                if mode == "tree":
                    slots[:] = [i for i in slots if i not in expired]
                else:
                    holes = [j for j in range(kept) if slots[j] in expired]
                    surviving_tail = [i for i in slots[kept:] if i not in expired]
                    assert len(holes) == len(surviving_tail)
                    for j, token in zip(holes, surviving_tail):
                        slots[j] = token
                    del slots[kept:]
            else:
                slots.extend(ids[step])
            order = sorted(range(len(slots)), key=slots.__getitem__)
            for idx, layer in enumerate(cache.layers):
                if not hasattr(layer, "keys"):
                    continue
                k, v = (t.detach().cpu().clone() for t in (layer.keys, layer.values))
                assert len(slots) == k.shape[-2] == v.shape[-2]
                if event == "evict":
                    old_slots, old_k, old_v = previous[idx]
                    old_index = {token: j for j, token in enumerate(old_slots)}
                    take = [old_index[token] for token in slots]
                    if not torch.equal(k, old_k[..., take, :]) or not torch.equal(v, old_v[..., take, :]):
                        raise AssertionError(f"KV relocation changed token payload: {mode}, block {step}, layer {idx}")
                else:
                    previous[idx] = (slots.copy(), k, v)
                if mode == "tree":
                    if event == "append":
                        new_ids = slots if step == 0 else ids[step]
                        n = len(new_ids)
                        reference.setdefault(idx, []).append((k[..., -n:, :].clone(), v[..., -n:, :].clone()))
                    continue
                # Index only the retained blocks; slot zero always starts the prefix.
                first = max(0, step-window+1)
                last = step+1 if event == "append" else step
                chunks = reference[idx]
                def aligned(component):
                    sequence = [chunks[0][component][..., :len(prefix_ids), :]]
                    for j in range(first, last):
                        sequence.append(chunks[j][component][..., -lengths[j]:, :])
                    return torch.cat(sequence, -2)
                ref_k = aligned(0)
                if offset:
                    ref_k = shifted_keys(ref_k, lm.rotary_emb.inv_freq, offset)
                emit(dict(kind="kv", phase=event, block=step, layer=idx, offset=offset,
                          forced_rebase=threshold is not None,
                          keys=error(k[..., order, :], ref_k), values=error(v[..., order, :], aligned(1))))
        logits, _ = run_mode(lm, head, prefix, blocks, probe, window, mode, threshold, observer=observe)
        if mode == "tree":
            baseline = logits
            emit(dict(kind="tree_vs_scan", per_block_and_question=[error(a, b) for a, b in zip(logits, sequential)]))
        else:
            emit(dict(kind="logits", forced_rebase=threshold is not None,
                      per_block_and_question=[error(a,b) for a,b in zip(logits, baseline)]))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--video")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--question", default="What is happening in this video?")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attention-order", action="store_true", help="Run isolated same-Q/K/V attention replay")
    args = parser.parse_args()
    if not 1 <= args.window < args.blocks or bool(args.model) != bool(args.video):
        parser.error("require window < blocks and both --model and --video for the GPU check")
    torch.manual_seed(7)
    if args.model:
        model = q.Qwen3_5ForConditionalGeneration.from_pretrained(args.model, local_files_only=True,
                                                                  dtype=torch.bfloat16).eval().to("cuda")
        lm = model.model.language_model
        prefix, blocks, probe = video_blocks(model, args)
    else:
        model = tiny()
        lm = model.model
        def part(n, offset):
            ids = torch.randint(1,60,(1,n))
            return lm.embed_tokens(ids), positions(ids,offset)
        prefix = part(3,0)
        blocks = []
        offset = 3
        for i in range(args.blocks):
            n = 4 + i % 3
            blocks.append(part(n,offset))
            offset += n
        probe = part(1,offset)
    limit = max(int(p.max()-p.min())+1 for _,p in [prefix,*blocks,probe])
    limit = max(limit, int(blocks[0][1].max())+1)
    worst = {}
    first_kv_difference = {}
    with args.output.open("x") as stream:
        def emit(row):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if row["kind"] == "gdn":
                for metric, values in row.items():
                    if isinstance(values, dict):
                        value = values["relative_frobenius"]
                        if value is not None and (metric not in worst or value > worst[metric]["relative"]):
                            worst[metric] = dict(relative=value, layer=row["layer"], block=row["block"])
            if row["kind"] == "kv" and max(row["keys"]["max_abs"], row["values"]["max_abs"]) > 0:
                first_kv_difference.setdefault(str(row["forced_rebase"]), row)
        emit(dict(kind="config", model=args.model or "tiny", video=args.video, window=args.window,
                  lengths=[x.size(1) for x,p in blocks], rebase_limit=limit, torch=torch.__version__))
        if args.attention_order:
            from .order_check import check_attention_order
            worst_order = {}
            first = None
            count = 0
            def record_order(row):
                nonlocal first, count
                emit(row)
                count += 1
                for name in ("native_repeat", "native_permutation", "fp32_permutation",
                             "logical_vs_fp32", "physical_vs_fp32"):
                    metric = row[name]["relative_frobenius"]
                    if metric is not None and (name not in worst_order or metric > worst_order[name]["relative"]):
                        worst_order[name] = dict(relative=metric, block=row["block"], layer=row["layer"])
                if first is None and row["native_permutation"]["max_abs"] > 0:
                    first = row
            check_attention_order(lm, model.lm_head, prefix, blocks, probe, args.window, record_order)
            summary = dict(kind="complete", comparisons=count, first_native_difference=first,
                           worst_relative_errors=worst_order)
            emit(summary)
            print(json.dumps(summary, indent=2))
            return
        gdn_check(lm, prefix, blocks, emit)
        kv_check(lm, model.lm_head, prefix, blocks, probe, args.window, limit, emit)
        summary = dict(kind="complete", worst_relative_errors=worst, first_nonidentical_kv=first_kv_difference)
        emit(summary)
        print(json.dumps(summary, indent=2))
    print(f"Diagnostic completed: {args.output}")


if __name__ == "__main__":
    main()
