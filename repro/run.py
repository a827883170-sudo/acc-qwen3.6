"""Single-stream diagnostic, local weights only. Run via scripts/run_repro.sh."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import torch
import transformers.models

from .affine import Tree, compose, summarize

ROOT = Path(__file__).resolve().parents[1]
transformers.models.__path__.insert(0, str(ROOT))
from transformers.models.qwen3_5 import modeling_qwen3_5 as q
assert Path(q.__file__).resolve().parent == ROOT / "qwen3_5"


def tiny():
    cfg = q.Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"])
    return q.Qwen3_5ForCausalLM(cfg).eval()


def video_blocks(model, args):
    from transformers import Qwen2VLImageProcessorPil, AutoTokenizer
    from PIL import Image
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    processor = Qwen2VLImageProcessorPil.from_pretrained(args.model, local_files_only=True)
    device = model.device
    prefix = tokenizer.encode("<|im_start|>user\n", return_tensors="pt").to(device)
    embed = model.get_input_embeddings()
    offset = prefix.size(1)
    blocks = []
    cmd = ["ffmpeg", "-v", "error", "-i", args.video, "-vf", "fps=1,scale=224:224",
           "-frames:v", str(args.blocks), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    frames = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    stride = 224 * 224 * 3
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
        blocks.append((emb, pos))
    if len(blocks) <= args.window:
        raise ValueError("Video too short for an eviction at 1 fps")
    question = tokenizer.encode(args.question + "<|im_end|>\n<|im_start|>assistant\n",
                                     add_special_tokens=False, return_tensors="pt").to(device)
    probe = (embed(question), positions(question, offset))
    return (embed(prefix), positions(prefix, 0)), blocks, probe


def positions(ids, offset):
    return torch.arange(offset, offset + ids.size(1), device=ids.device).view(1,1,-1).expand(3,1,-1)


def run_mode(lm, head, prefix, blocks, probe, window, mode):
    cache = None
    capture = {}
    originals = []
    stores = {}
    def wrap(fn, idx):
        def record(query, key, value, **kw):
            capture[idx] = summarize(key, value, kw["g"], kw["beta"])
            return fn(query, key, value, **kw)
        return record

    def forward(parts, current):
        x, p = zip(*parts)
        return lm(inputs_embeds=torch.cat(x, 1), position_ids=torch.cat(p, -1),
                  past_key_values=current, use_cache=True)

    results = []
    try:
        cache = forward([prefix], None).past_key_values
        anchors = {}
        if mode in ("scan", "tree"):
            for idx, layer in enumerate(lm.layers):
                if not hasattr(layer, "linear_attn"):
                    continue
                mod = layer.linear_attn
                anchors[idx] = cache.layers[idx].recurrent_states[0].clone()
                stores[idx] = Tree(window) if mode == "tree" else {}
                for name in ("chunk_gated_delta_rule", "recurrent_gated_delta_rule"):
                    fn = getattr(mod, name)
                    originals.append((mod, name, fn))
                    setattr(mod, name, wrap(fn, idx))
        for i, block in enumerate(blocks):
            if mode == "recompute":
                cache = None
                out = forward([prefix, *blocks[max(0,i-window+1):i+1]], None)
            else:
                if i >= window:
                    start = prefix[0].size(1)
                    end = start + blocks[i-window][0].size(1)
                    for layer in cache.layers:
                        if hasattr(layer, "keys"):
                            for name in ("keys", "values"):
                                t = getattr(layer, name)
                                setattr(layer, name, torch.cat((t[..., :start, :], t[..., end:, :]), -2))
                    for idx, store in stores.items():
                        slot = i % window
                        if mode == "tree":
                            pair = compose(store.query(slot+1, window), store.query(0, slot))
                        else:
                            pair = None
                            for j in range(i-window+1, i):
                                pair = compose(pair, store[j % window])
                        state = anchors[idx] if pair is None else pair[0] @ anchors[idx].float() + pair[1]
                        cache.layers[idx].recurrent_states[0].copy_(state)
                out = forward([block], cache)
                for idx, store in stores.items():
                    if mode == "tree":
                        store.put(i % window, capture.pop(idx))
                    else:
                        store[i % window] = capture.pop(idx)
            cache = out.past_key_values
            results.append(head(out.last_hidden_state[:, -1]).float().cpu())
            del out
        answer = forward([probe], cache)
        results.append(head(answer.last_hidden_state[:, -1]).float().cpu())
        return torch.cat(results)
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
    for mode in ("recompute", "carry", "scan", "tree"):
        if args.model:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        logits = run_mode(lm, model.lm_head, prefix, blocks, probe, args.window, mode)
        outputs[mode] = logits
        ref = outputs["recompute"].double().log_softmax(-1)
        kl = (ref.exp() * (ref-logits.double().log_softmax(-1))).double().sum(-1)
        assert torch.isfinite(logits).all()
        print(json.dumps(dict(mode=mode, seconds=time.perf_counter()-start,
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.model else None,
            block_kl=kl[:-1].tolist(), question_first_token_kl=kl[-1].item(),
            question_top_token=logits[-1].argmax().item())), flush=True)
    if not args.model:
        for logits in outputs.values():
            torch.testing.assert_close(logits[:args.window], outputs["recompute"][:args.window],
                                       atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(outputs["scan"], outputs["tree"], atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    main()
