"""Read the five main StreamingBench CSVs; retain the published question IDs."""

import ast
import csv
import re
from collections import defaultdict

REVISION = "48872fa707124474ce4c5172ddc58efb8bc88058"

SPLITS = {
    "Real_Time_Visual_Understanding": 2500,
    "Sequential_Question_Answering": 250,
    "Contextual_Understanding": 500,
    "Omni_Source_Understanding": 1000,
    "Proactive_Output": 250,
}


def seconds(stamp):
    total = 0
    for field in stamp.strip().split(":"):
        total = total * 60 + int(field)
    return total


def normalize(name):
    name = re.sub(r"[_ ]\d+-\d+$", "", name)
    return re.sub(r"[^a-z0-9]", "", name.lower())


def video_index(root):
    index = defaultdict(set)
    for path in root.rglob("*.mp4"):
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        m = re.fullmatch(r"sample_(\d+)", path.parent.name, re.IGNORECASE)
        if m:
            index[normalize(path.parent.parent.name), int(m[1])].add(path)
        m = re.fullmatch(r"sample_(\d+)_(.+)", path.stem, re.IGNORECASE)
        if m:
            index[normalize(m[2]), int(m[1])].add(path)
    return index


def read_dataset(root, annotations, *, check_media=True):
    index = video_index(root) if check_media else {}
    groups = defaultdict(list)
    ids = set()
    for split, expected in SPLITS.items():
        with (annotations / (split + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != expected:
            raise ValueError(f"{split}: expected {expected} rows, got {len(rows)}")
        for row in rows:
            qid = row["question_id"]
            family, sample, order = re.fullmatch(r"(.+)_sample_(\d+)_(\d+)", qid).groups()
            if qid in ids:
                raise ValueError(f"Duplicate ID {qid}")
            ids.add(qid)
            family = {
                "Active Output": "Proactive Output",
                "Misleading Context Recognition": "Misleading Context Understanding",
            }.get(family, family)
            aliases = {normalize(family)}
            if split.startswith("Real_Time"):
                aliases.add("real")
            if split.startswith("Sequential"):
                aliases.add("sqa")
            if split.startswith("Proactive"):
                aliases.add("proactive")
            paths = {p for name in aliases for p in index.get((name, int(sample)), ())}
            if check_media and len(paths) != 1:
                raise ValueError(
                    f"{qid}: expected one extracted video for {family}/sample_{sample}, found {paths}"
                )
            video = str(next(iter(paths))) if paths else f"{family}/sample_{sample}"
            item = {
                "id": qid,
                "split": split,
                "video": video,
                "order": int(order),
                "at": seconds(row["time_stamp"]),
                "prompt": row["question"],
                "task": row["task_type"],
            }
            if split == "Proactive_Output":
                item.update(
                    target=seconds(row["ground_truth_time_stamp"]), output=row["ground_truth_output"]
                )
            else:
                options = ast.literal_eval(row["options"])
                # Upstream evaluation formats the first four alternatives even on malformed duplicate rows.
                choices = [
                    f"{letter}. " + re.sub(rf"^{letter}[.)]\s*", "", option.strip())
                    for letter, option in zip("ABCD", options)
                ]
                if len(choices) != 4 or row["answer"].strip() not in list("ABCD"):
                    raise ValueError(f"Invalid options: {qid}")
                item.update(
                    options=choices, answer=row["answer"].strip(), raw_option_count=len(options)
                )
            groups[split, video].append(item)
    proactive = {
        (q["prompt"].strip(), q["at"]): q for items in groups.values() for q in items if "target" in q
    }
    with (annotations / "Proactive_Output_50.csv").open(encoding="utf-8-sig", newline="") as f:
        subset = list(csv.DictReader(f))
    if len(subset) != 50:
        raise ValueError("Expected 50 annotations in Proactive_Output_50")
    for row in subset:
        base = proactive[row["question"].strip(), seconds(row["time_stamp"])]
        item = dict(
            base,
            id=row["question_id"],
            split="Proactive_Output_50",
            target=seconds(row["ground_truth_time_stamp"]),
            output=row["ground_truth_output"],
        )
        groups[item["split"], item["video"]].append(item)
    for items in groups.values():
        history = []
        for item in sorted(items, key=lambda q: (q["at"], q["order"])):
            if "options" in item:
                question = item["prompt"] + "\n" + "\n".join(item["options"])
                item["prompt"] = "\n".join(
                    history + [question, "Answer with one letter (A, B, C or D)."]
                )
                if item["split"] == "Sequential_Question_Answering":
                    history.append(f"Earlier at {item['at']}s: {question}\nAnswer: {item['answer']}")
    return groups
