"""Single-stream diagnostic, local weights only. Run via scripts/run_repro.sh."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import torch
import transformers.models

from .affine import Tree, apply, summarize
from .attention import fill_tail, rotate_keys

ROOT = Path(__file__).resolve().parents[1]
transformers.models.__path__.insert(0, str(ROOT))
from transformers.models.qwen3_5 import modeling_qwen3_5 as q
assert Path(q.__file__).resolve().parent == ROOT / "qwen3_5"


def tiny():
    cfg = q.Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"])
    # GDN chooses its kernels at construction based on installed packages.
    # The tiny correctness check always runs on CPU, including on CUDA hosts.
    with patch.multiple(q, causal_conv1d_fn=None, causal_conv1d_update=None,
                        chunk_gated_delta_rule=None, fused_recurrent_gated_delta_rule=None,
                        FusedRMSNormGated=None):
        return q.Qwen3_5ForCausalLM(cfg).eval()


def video_blocks(model, args, *, tokenizer=None, processor=None, cutoff=None, answer_prefix="", start_second=0, cpu_frames=False, log_progress=False):
    from transformers import Qwen2VLImageProcessorPil, AutoTokenizer
    from PIL import Image
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    processor = processor or Qwen2VLImageProcessorPil.from_pretrained(args.model, local_files_only=True)
    device = model.device
    prefix = tokenizer.encode("<|im_start|>user\n", return_tensors="pt").to(device)
    embed = model.get_input_embeddings()
    offset = prefix.size(1)
    blocks = []
    duration = [] if cutoff is None else ["-t", str(cutoff)]
    seek = ["-ss", str(start_second)] if start_second else []
    cmd = ["ffmpeg", "-v", "error", *seek, *duration, "-i", args.video, "-vf", "fps=1,scale=224:224",
           "-frames:v", str(args.blocks), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    frames = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    stride = 224 * 224 * 3
    last_log = time.monotonic()
    for start in range(0, len(frames), stride):
        img = Image.frombytes("RGB", (224, 224), frames[start:start+stride])
        data = processor(images=[img], return_tensors="pt").to(device)
        count = int(data.image_grid_thw.prod()) // model.config.vision_config.spatial_merge_size**2
        ids = torch.tensor([[model.config.vision_start_token_id, *([model.config.image_token_id] * count),
                             model.config.vision_end_token_id]], device=device)
        emb = embed(ids).clone()
        mask = ids == model.config.image_token_id
        feats = model.model.get_image_features(data.pixel_values.to(model.dtype),
                                               data.image_grid_thw).pooler_output
        emb[mask] = torch.cat(feats).to(emb.dtype)
        pos, _ = model.model.get_rope_index(input_ids=ids, mm_token_type_ids=mask.long(),
                                            image_grid_thw=data.image_grid_thw)
        pos += offset
        offset = int(pos.max()) + 1
        blocks.append((emb.cpu(), pos.cpu()) if cpu_frames else (emb, pos))
        if log_progress and time.monotonic()-last_log >= 15:
            print(f"Vision encoder: {len(blocks)}/{len(frames)//stride} frames", flush=True)
            last_log = time.monotonic()
    if not blocks:
        raise ValueError(f"No frames available before query: {args.video}")
    if cutoff is None and len(blocks) <= args.window:
        raise ValueError("Video too short for an eviction at 1 fps")
    question = tokenizer.encode(args.question + "<|im_end|>\n<|im_start|>assistant\n" + answer_prefix,
                                     add_special_tokens=False, return_tensors="pt").to(device)
    probe = (embed(question), positions(question, offset))
    return (embed(prefix), positions(prefix, 0)), blocks, probe


def positions(ids, offset):
    return torch.arange(offset, offset + ids.size(1), device=ids.device).view(1,1,-1).expand(3,1,-1)


def run_mode(lm, head, prefix, blocks, probe, window, mode, rebase_limit=None, *, question_only=False, state_sink=None, observer=None, profile=None, stream_query=None):
    cache = None
    capture = {}
    dtype = torch.bfloat16 if prefix[0].is_cuda else torch.float32
    owners = [-1] * prefix[0].size(1)
    offset = 0
    originals = []
    stores = {}
    def wrap(fn, idx):
        def record(query, key, value, **kw):
            if querying:
                return fn(query, key, value, **kw)
            if profile is not None:
                profile.begin("summary_build")
            capture[idx] = summarize(key, value, kw["g"], kw["beta"], dtype)
            if profile is not None:
                profile.end("summary_build")
            return fn(query, key, value, **kw)
        return record

    def forward(parts, current):
        nonlocal offset
        x, p = zip(*parts)
        device = prefix[0].device
        pos = torch.cat([part.to(device) for part in p], -1) - offset
        if mode == "tree_fill" and rebase_limit and int(pos.max()) >= rebase_limit:
            delta = int(pos.min())
            if delta <= 0 or int(pos.max()) - delta >= rebase_limit:
                raise ValueError("RoPE limit must exceed a single input block")
            if current is not None:
                rotate_keys(current, lm.rotary_emb, delta)
            offset += delta
            pos = pos - delta
        return lm(inputs_embeds=torch.cat([part.to(device) for part in x], 1), position_ids=pos,
                  past_key_values=current, use_cache=True)

    querying = False

    def query(index, phase):
        nonlocal querying
        if stream_query is None:
            return
        querying = True
        try:
            stream_query(index, phase, cache, forward)
        finally:
            querying = False

    def finish(results, answer, started):
        elapsed = time.perf_counter() - started
        if state_sink is not None:
            for idx, layer in enumerate(answer.past_key_values.layers):
                if hasattr(layer, "recurrent_states"):
                    state_sink[idx] = layer.recurrent_states[0].detach().float().cpu().clone()
        return results, elapsed

    # For question-time recomputation, include the entire retained window
    # inside the timed request. Visual embeddings are shared by all modes.
    if question_only and mode == "recompute" and stream_query is None:
        if probe[0].is_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = forward([prefix, *blocks[-window:], probe], None)
        logits = head(out.last_hidden_state[:, -1]).float().cpu()
        return finish(logits, out, start)

    results = []
    try:
        cache = forward([prefix], None).past_key_values
        anchors = {}
        if mode in ("scan", "tree", "tree_fill"):
            for idx, layer in enumerate(lm.layers):
                if not hasattr(layer, "linear_attn"):
                    continue
                mod = layer.linear_attn
                anchors[idx] = cache.layers[idx].recurrent_states[0].float().clone()
                stores[idx] = Tree(window) if mode.startswith("tree") else {}
                for name in ("chunk_gated_delta_rule", "recurrent_gated_delta_rule"):
                    fn = getattr(mod, name)
                    originals.append((mod, name, fn))
                    setattr(mod, name, wrap(fn, idx))
        for i, block in enumerate(blocks):
            if profile is not None:
                profile.begin_frame(i)
            if mode == "recompute":
                cache = None
                query(i, "before")
                out = forward([prefix, *blocks[max(0,i-window+1):i+1]], None)
            else:
                if i >= window:
                    if profile is not None:
                        profile.begin("kv_eviction")
                    start = prefix[0].size(1)
                    end = start + blocks[i-window][0].size(1)
                    if mode == "tree_fill":
                        fill_tail(cache, owners, i-window)
                    else:
                        for layer in cache.layers:
                            if hasattr(layer, "keys"):
                                for name in ("keys", "values"):
                                    t = getattr(layer, name)
                                    setattr(layer, name, torch.cat((t[..., :start, :], t[..., end:, :]), -2))
                    if profile is not None:
                        profile.end("kv_eviction")
                    if observer is not None:
                        observer("evict", i, cache, offset)
                    if profile is not None and stores:
                        profile.begin("reconstruct")
                    for idx, store in stores.items():
                        slot = i % window
                        if mode.startswith("tree"):
                            nodes = store.covering(slot+1, window) + store.covering(0, slot)
                        else:
                            nodes = (store[j % window] for j in range(i-window+1, i))
                        state = anchors[idx]
                        for node in nodes:
                            state = apply(state, node)
                        cache.layers[idx].recurrent_states[0].copy_(state)
                    if profile is not None and stores:
                        profile.end("reconstruct")
                query(i, "before")
                out = forward([block], cache)
                if mode == "tree_fill":
                    owners.extend([i] * block[0].size(1))
                if profile is not None and stores:
                    profile.begin("summary_insert")
                for idx, store in stores.items():
                    if mode.startswith("tree"):
                        store.put(i % window, capture.pop(idx))
                    else:
                        store[i % window] = capture.pop(idx)
                if profile is not None and stores:
                    profile.end("summary_insert")
            cache = out.past_key_values
            if observer is not None:
                observer("append", i, cache, offset)
            if not question_only:
                results.append(head(out.last_hidden_state[:, -1]).float().cpu())
            del out
            if profile is not None:
                profile.end_frame()
                if i == len(blocks) - 1:
                    profile.snapshot(cache, stores)
            query(i, "after")
        if stream_query is not None:
            return
        for mod, name, fn in originals:
            setattr(mod, name, fn)
        originals.clear()
        if probe[0].is_cuda:
            torch.cuda.synchronize()
        query_start = time.perf_counter()
        answer = forward([probe], cache)
        results.append(head(answer.last_hidden_state[:, -1]).float().cpu())
        return finish(torch.cat(results), answer, query_start)
    finally:
        for mod, name, fn in originals:
            setattr(mod, name, fn)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--video")
    parser.add_argument("--question", default="What is happening in this video?")
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--rebase-limit", type=int, help="tree_fill coordinate threshold (default: model limit)")
    args = parser.parse_args()
    if not 1 <= args.window < args.blocks:
        parser.error("require 1 <= window < blocks")
    if args.video and not args.model:
        parser.error("--video requires --model")
    torch.manual_seed(7)
    if args.model:
        model = q.Qwen3_5ForConditionalGeneration.from_pretrained(args.model,
            local_files_only=True, dtype=torch.bfloat16).eval().to("cuda")
        lm = model.model.language_model
    else:
        model = tiny()
        lm = model.model
    if args.video:
        prefix, blocks, probe = video_blocks(model, args)
    else:
        def make(n, offset):
            ids = torch.randint(1, 60, (1, n), device=model.device)
            return lm.embed_tokens(ids), positions(ids, offset)
        prefix = make(3, 0)
        blocks = [make(4, 3+4*i) for i in range(args.blocks)]
        probe = make(1, 3+4*args.blocks)
    print(json.dumps(dict(model=args.model or "tiny", video=args.video, window=args.window,
                          tokens=[x.size(1) for x,p in blocks])), flush=True)
    outputs = {}
    for mode in ("recompute", "carry", "scan", "tree", "tree_fill"):
        if args.model:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        logits, query_seconds = run_mode(lm, model.lm_head, prefix, blocks, probe, args.window, mode, args.rebase_limit or lm.config.max_position_embeddings)
        outputs[mode] = logits
        ref = outputs["recompute"].double().log_softmax(-1)
        kl = (ref.exp() * (ref-logits.double().log_softmax(-1))).double().sum(-1)
        assert torch.isfinite(logits).all()
        print(json.dumps(dict(mode=mode, question_forward_seconds=query_seconds, seconds=time.perf_counter()-start,
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.model else None,
            block_kl=kl[:-1].tolist(), question_first_token_kl=kl[-1].item(),
            max_abs_vs_tree=float((logits - outputs["tree"]).abs().max()) if mode == "tree_fill" else None,
            question_top_token=logits[-1].argmax().item())), flush=True)
    if not args.model:
        for logits in outputs.values():
            torch.testing.assert_close(logits[:args.window], outputs["recompute"][:args.window],
                                       atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(outputs["tree_fill"], outputs["tree"], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(outputs["scan"], outputs["tree"], atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    main()
