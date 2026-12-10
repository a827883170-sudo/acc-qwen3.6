"""Audit paired StreamingBench answers and optionally replay selected counterfactuals."""
import argparse
from collections import Counter
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPLIT = "Real_Time_Visual_Understanding"


def bucket(row):
    n, w = row["expired"], row["window"]
    return "zero" if n == 0 else "0-1W" if n <= w else "1-2W" if n <= 2*w else ">2W"


def pair(row):
    return tuple(row["modes"][m]["prediction"] == row["answer"] for m in ("recompute", "carry"))


def inspect(root, window, cap, seed):
    rows = []
    seen = set()
    for path in sorted((root/f"w{window}").glob("[0-9]*-[0-9]*.json")):
        session = json.loads(path.read_text())
        for row in session["records"]:
            if row["split"] != SPLIT:
                continue
            qid = row["question_id"]
            if (qid in seen or row["window"] != window or row["answer"] not in list("ABCD")
                    or any(row["modes"][m]["prediction"] not in list("ABCD") for m in ("recompute","carry"))):
                raise ValueError(f"Inconsistent checkpoint: {qid}")
            seen.add(qid)
            rows.append(dict(row, session_frames=session["frames"]))
    if not rows:
        raise ValueError("No completed real-time visual QA checkpoints in selected window")
    rng = random.Random(seed)
    stats, cases = {}, []
    for name in ("all","zero","0-1W","1-2W",">2W"):
        group = [r for r in rows if name=="all" or bucket(r)==name]
        if not group:
            continue
        clusters = defaultdict(list)
        strata = defaultdict(list)
        gains = losses = 0
        for r in group:
            a,b = pair(r)
            delta = int(b)-int(a)
            gains += delta>0
            losses += delta<0
            clusters[r["video"]].append(delta)
            strata["carry_only" if delta>0 else "recompute_only" if delta<0 else "control"].append(r)
        clusters = [(sum(x),len(x)) for x in clusters.values()]
        ci = None
        if len(clusters)>1:
            boot = []
            for _ in range(2000):
                draw = rng.choices(clusters,k=len(clusters))
                boot.append(100*sum(v for v,n in draw)/sum(n for v,n in draw))
            boot.sort()
            ci = [boot[49],boot[1949]]
        stats[name] = dict(questions=len(group),videos=len(clusters),carry_only=gains,recompute_only=losses,
                           net=gains-losses,delta_points=100*(gains-losses)/len(group),video_ci95=ci,
                           mean_carry_kl=statistics.mean(r["modes"]["carry"]["kl"] for r in group))
        if name!="all":
            for kind, pool in sorted(strata.items()):
                for r in rng.sample(pool,min(cap,len(pool))):
                    cases.append(dict(r,stratum=kind,expiry_bin=name))
    return stats,cases


def controlled(model, prefix, frames, t, window, entry):
    from repro.full_stream import pair_frames, replay
    expired = 2*max(0,(t+1)//2-window//2)
    arms = {}
    for name, start, mode in (("A_joint",0,"recompute"),("B_chunk_reset",expired,"carry"),("C_carry",0,"carry")):
        parts = frames[start:]
        probe = {t-start:[entry]}
        outputs,_ = replay(model,prefix,parts,pair_frames(parts),probe,window,mode)
        pred,lp,_ = outputs[entry[0],t-start]
        arms[name] = (pred,lp)
    return arms


def replay_cases(plan, model_path, annotations, dataset):
    import torch
    from transformers import AutoTokenizer, Qwen2VLImageProcessorPil
    from repro.run import positions, q, video_blocks
    from repro.stream_data import read_dataset
    from repro.benchmark import letter_ids
    source = annotations or next(p for p in (dataset/"annotations",dataset/"StreamingBench",dataset)
                                 if (p/(SPLIT+".csv")).is_file())
    items = {r["id"]:r for group in read_dataset(dataset,source).values() for r in group if r["split"]==SPLIT}
    model = q.Qwen3_5ForConditionalGeneration.from_pretrained(model_path,local_files_only=True,
                                                              dtype=torch.bfloat16).eval().to("cuda")
    tok = AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    processor = Qwen2VLImageProcessorPil.from_pretrained(model_path,local_files_only=True)
    ids = letter_ids(tok)
    with torch.inference_mode():
        for case in plan["cases"]:
            item = items[case["question_id"]]
            t = case["at"]
            if (item["at"],item["answer"],item["video"]) != (t,case["answer"],case["video"]):
                raise ValueError(f"Annotation changed: {item['id']}")
            # Preserve the production odd-time query path when the stream continues beyond t.
            n = min(case["session_frames"],t+(t%2))
            args = SimpleNamespace(model=model_path,video=item["video"],blocks=n,
                                   window=case["window"],question=item["prompt"])
            prefix,frames,_ = video_blocks(model,args,tokenizer=tok,processor=processor,cutoff=n,cpu_frames=True)
            if len(frames)!=n:
                raise ValueError(f"Frame mismatch: {item['id']}")
            ids_q = tok.encode(item["prompt"]+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                               add_special_tokens=False,return_tensors="pt").to(model.device)
            probe = model.get_input_embeddings()(ids_q),positions(ids_q,int(frames[t-1][1].max())+1)
            arms = controlled(model,prefix,frames,t,case["window"],(item["id"],probe,"ABCD",ids))
            result = {}
            for name,(pred,lp) in arms.items():
                scores = lp[ids]
                correct = "ABCD".index(case["answer"])
                margin = float(scores[correct]-max(scores[i] for i in range(4) if i!=correct))
                result[name] = dict(prediction=pred,gold_margin=margin,option_logp=scores.tolist())
            match = all(result[a]["prediction"]==case["modes"][m]["prediction"]
                        for a,m in (("A_joint","recompute"),("C_carry","carry")))
            yield dict(id=item["id"],bin=case["expiry_bin"],stratum=case["stratum"],gold=case["answer"],
                       matches_checkpoint=match,arms=result,
                       kl_B_C=float((arms["B_chunk_reset"][1].exp()*(arms["B_chunk_reset"][1]-arms["C_carry"][1])).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--window",type=int,default=128)
    p.add_argument("--per-stratum",type=int,default=2)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--replay",action="store_true")
    p.add_argument("--dataset",type=Path,default=Path("/home/huangboran/jiasu/StreamingBench"))
    p.add_argument("--annotations",type=Path)
    a = p.parse_args()
    if a.replay:
        plan = json.loads(a.plan.read_text())
        effects = Counter()
        with a.plan.with_suffix(".replay.jsonl").open("x") as out:
            for row in replay_cases(plan,plan["model"],a.annotations,a.dataset):
                arms = row["arms"]
                ab = arms["A_joint"]["prediction"] != arms["B_chunk_reset"]["prediction"]
                bc = arms["B_chunk_reset"]["prediction"] != arms["C_carry"]["prediction"]
                effect = ("checkpoint_mismatch" if not row["matches_checkpoint"] else
                          "zero_expiry_control_failed" if row["bin"]=="zero" and bc else
                          {(False,False):"no_choice_change",(True,False):"prefill_path",
                           (False,True):"history_path",(True,True):"both_paths"}[ab,bc])
                row["diagnostic"] = effect
                effects[effect] += 1
                print(json.dumps(row),file=out,flush=True)
                print(row["id"], row["matches_checkpoint"], {k:v["prediction"] for k,v in row["arms"].items()},flush=True)
        print("Selected cases:",json.dumps(effects))
    else:
        manifest = json.loads((a.run/"manifest.json").read_text())
        if manifest["frames_per_block"]!=2 or a.window not in manifest["windows"] or a.per_stratum<1:
            p.error("Require paired frames, a configured window and positive sample size")
        stats,cases = inspect(a.run,a.window,a.per_stratum,a.seed)
        with a.plan.open("x") as f:
            json.dump(dict(model=manifest["model"],manifest=manifest,seed=a.seed,summary=stats,cases=cases),f,indent=2)
        print(json.dumps(stats,indent=2))
        print(f"Selected {len(cases)} controlled replays: {a.plan}")


if __name__=="__main__":
    main()
