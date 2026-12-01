"""Build train/val LeRobot v2.1 subsets for one task from a full local dataset.

The split is recomputed from the dataset's own ``meta/`` on every run, so it follows an
updated upstream HF dataset (re-collected or appended episodes) instead of a stale list
of episode indices.

Rule
  1. keep the episodes whose task string equals ``--task`` (or whose task_index equals
     ``--task-index``);
  2. drop ``--exclude-episodes`` and episodes shorter than ``--min-frames``;
  3. val = ``--val-size`` *clean* episodes (empty ``episode_tags``: no DAgger, no
     failure-recovery), sampled evenly over the kept episodes in source order, so every
     recording session is represented in proportion;
  4. train = all remaining kept episodes, tagged ones included.

``data.val_set_proportion`` is not used for this: BaseLerobotDataset splits by a
contiguous suffix (train = [0, split), val = [split, end)), which for a dataset whose
sessions are contiguous blocks puts only the most recent sessions into val.

Each output is a complete v2.1 root. The parquet rows get a new ``episode_index`` /
``task_index`` / ``index``, the videos are symlinked (or copied) under the new episode
index and ``meta/`` is regenerated. Renaming files alone is not enough: the reader takes
``episode_index`` from the parquet column to locate videos and its position in the
episode list (lerobot_dataset.py, LeRobotDataset.__getitem__).

Point training at ``<output-root>/<train-name>`` through G05_DATASET_DIR and at
``<output-root>/<val-name>`` through G05_VAL_DATASET_DIR; leave G05_VAL_PROPORTION unset.

Example (inside the training container, repo venv active, after pulling the HF dataset):
  python scripts/make_665_split.py --dataset /data/BiyiVLA --output-root /data/task1_split --dry-run
  python scripts/make_665_split.py --dataset /data/BiyiVLA --output-root /data/task1_split

Episode indices are only what the local meta says. Once an aborted episode has been removed
upstream and the later episodes re-indexed, do not exclude its old index any more; the report
prints the length and tags of everything excluded so a stale ``--exclude-episodes`` is visible.
``--min-frames`` is the index-independent alternative for a known-short episode.
"""
from __future__ import annotations

import argparse
import filecmp
import importlib.util
import json
import math
import os
import re
import shutil
import sys
from collections import Counter, OrderedDict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASK = "Place the motor into the fixture."
REWRITTEN_COLUMNS = ("episode_index", "task_index", "index")
SUBSET_ENTRIES = ("meta", "data", "videos", "README.md", "split_manifest.json")
ACTION_HORIZON = 32
OBS_HISTORY = 6


# --------------------------------------------------------------------------------------
# source meta
# --------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class Source:
    """Everything the split and the rebuild need from the full dataset's meta/."""

    def __init__(self, root: Path):
        self.root = root
        self.info = json.loads((root / "meta/info.json").read_text())
        if self.info.get("codebase_version") != "v2.1":
            sys.exit(f"{root}: expected a LeRobot v2.1 dataset, got {self.info.get('codebase_version')!r}")
        tasks = {int(r["task_index"]): r["task"] for r in read_jsonl(root / "meta/tasks.jsonl")}
        self.task_to_index = {task: idx for idx, task in tasks.items()}
        self.episodes = {int(r["episode_index"]): r for r in read_jsonl(root / "meta/episodes.jsonl")}
        self.stats = {int(r["episode_index"]): r["stats"] for r in read_jsonl(root / "meta/episodes_stats.jsonl")}
        prov_path = root / "meta/source_provenance.jsonl"
        self.provenance = {}
        if prov_path.exists():
            self.provenance = {int(r["lerobot_episode_index"]): r for r in read_jsonl(prov_path)}
        self.video_keys = [k for k, ft in self.info["features"].items() if ft["dtype"] == "video"]
        self.chunks_size = int(self.info["chunks_size"])
        self.readme = (root / "README.md").read_text() if (root / "README.md").exists() else ""

    def data_path(self, ep: int) -> Path:
        return self.root / self.info["data_path"].format(episode_chunk=ep // self.chunks_size, episode_index=ep)

    def video_path(self, ep: int, key: str) -> Path:
        return self.root / self.info["video_path"].format(
            episode_chunk=ep // self.chunks_size, video_key=key, episode_index=ep
        )

    def out_path(self, out_dir: Path, info: dict, ep: int, key: str | None = None) -> Path:
        if key is None:
            return out_dir / info["data_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep)
        return out_dir / info["video_path"].format(episode_chunk=ep // info["chunks_size"], video_key=key, episode_index=ep)


def tags_of(ep: int, src: Source) -> tuple[list[str], list[str]]:
    """Tags of one episode; episodes.jsonl and source_provenance.jsonl are unioned."""
    tags: list[str] = []
    labels: list[str] = []
    for row in (src.episodes[ep], src.provenance.get(ep, {})):
        for t in row.get("episode_tags") or []:
            if t not in tags:
                tags.append(t)
        for t in row.get("episode_tag_labels") or []:
            if t not in labels:
                labels.append(t)
    return tags, labels


def session_of(ep: int, src: Source) -> tuple[str, str]:
    """(group key, display name) of the recording session an episode belongs to."""
    prov = src.provenance.get(ep, {})
    key = prov.get("upload_batch_id")
    name = None
    curated = prov.get("curated_path")
    if curated:
        m = re.search(r"/(biyi_\d{4}(?:_\d+)?)/", str(curated))
        if m:
            name = m.group(1)
    if key is None:
        key = name or "all"
    return str(key), name or str(key)[:8]


# --------------------------------------------------------------------------------------
# split
# --------------------------------------------------------------------------------------
def plan_split(src: Source, args) -> dict:
    if args.task_index is not None:
        task_index = args.task_index
        if task_index not in src.task_to_index.values():
            sys.exit(f"task_index {task_index} not in {sorted(src.task_to_index.values())}")
        task = next(t for t, i in src.task_to_index.items() if i == task_index)
    else:
        task = args.task
        if task not in src.task_to_index:
            sys.exit(f"task {task!r} not found; available: {sorted(src.task_to_index)}")
        task_index = src.task_to_index[task]
    task_eps = sorted(
        ep for ep, row in src.episodes.items()
        if task_index in {src.task_to_index.get(t) for t in row.get("tasks", [])}
    )
    if not task_eps:
        sys.exit(f"no episodes for task {task!r}")
    missing_meta = [ep for ep in task_eps if ep not in src.stats]
    if missing_meta:
        sys.exit(f"episodes without entries in episodes_stats.jsonl: {missing_meta[:10]}")

    excluded: OrderedDict[int, str] = OrderedDict()
    for ep in args.exclude_episodes:
        if ep in task_eps:
            excluded[ep] = "--exclude-episodes"
    for ep in task_eps:
        if ep not in excluded and src.episodes[ep]["length"] < args.min_frames:
            excluded[ep] = f"--min-frames (length {src.episodes[ep]['length']})"
    kept = [ep for ep in task_eps if ep not in excluded]
    if not kept:
        sys.exit("no episodes left after exclusion")

    clean = [ep for ep in kept if not tags_of(ep, src)[0]]
    if len(clean) <= args.val_size:
        print(f"warning: only {len(clean)} clean episodes available for val (--val-size {args.val_size})")
        val = list(clean)
    else:
        stride = len(clean) / args.val_size
        val = [clean[int(k * stride)] for k in range(args.val_size)]
    val_set = set(val)
    train = [ep for ep in kept if ep not in val_set]
    if not train:
        sys.exit("train split is empty")

    missing = [
        str(p)
        for ep in kept
        for p in (src.data_path(ep), *(src.video_path(ep, k) for k in src.video_keys))
        if not p.is_file()
    ]
    if missing:
        sys.exit(f"{len(missing)} data/video files missing, e.g. {missing[:5]}")
    return {"task": task, "task_index": task_index, "task_episodes": task_eps, "excluded": excluded, "train": train, "val": val}


def order_round_robin(eps: list[int], src: Source) -> list[int]:
    """Alternate between recording sessions so consecutive val episodes come from different ones."""
    groups: OrderedDict[str, list[int]] = OrderedDict()
    for ep in sorted(eps):
        groups.setdefault(session_of(ep, src)[0], []).append(ep)
    ordered: list[int] = []
    while any(groups.values()):
        for group in groups.values():
            if group:
                ordered.append(group.pop(0))
    return ordered


# --------------------------------------------------------------------------------------
# subset rebuild
# --------------------------------------------------------------------------------------
def _const_stats(n: int, v: int) -> dict:
    return {"count": [n], "mean": [float(v)], "std": [0.0], "min": [int(v)], "max": [int(v)]}


def _range_stats(n: int, start: int) -> dict:
    vals = np.arange(start, start + n, dtype=np.float64)
    return {
        "count": [n],
        "mean": [float(vals.mean())],
        "std": [float(vals.std())],
        "min": [int(start)],
        "max": [int(start + n - 1)],
    }


def rewrite_parquet(src_path: Path, dst_path: Path, *, src_ep: int, src_task: int, new_ep: int, gstart: int, length: int) -> None:
    table = pq.read_table(src_path)
    n = table.num_rows
    if n != length:
        sys.exit(f"{src_path}: {n} rows but episodes.jsonl says length {length}")
    for name, expected in (("episode_index", src_ep), ("task_index", src_task)):
        if not (table.column(name).to_numpy() == expected).all():
            sys.exit(f"{src_path}: column {name} is not uniformly {expected}")
    if not (table.column("frame_index").to_numpy() == np.arange(n)).all():
        sys.exit(f"{src_path}: frame_index is not 0..{n - 1}")
    values = {
        "episode_index": np.full(n, new_ep, dtype=np.int64),
        "task_index": np.zeros(n, dtype=np.int64),
        "index": np.arange(gstart, gstart + n, dtype=np.int64),
    }
    for name, arr in values.items():
        i = table.schema.get_field_index(name)
        if i < 0:
            sys.exit(f"{src_path}: missing column {name}")
        table = table.set_column(i, table.schema.field(name), pa.array(arr, type=table.schema.field(name).type))
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata(None), dst_path)


def place_file(src_path: Path, dst_path: Path, mode: str) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.is_symlink() or dst_path.exists():
        dst_path.unlink()
    if mode == "symlink":
        os.symlink(os.path.relpath(src_path, dst_path.parent), dst_path)
    else:
        shutil.copy2(src_path, dst_path)


def prepare_output_dir(out_dir: Path, overwrite: bool) -> None:
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        sys.exit(f"{out_dir} is not empty; pass --overwrite to rebuild it")
    out_dir.mkdir(parents=True, exist_ok=True)
    for entry in SUBSET_ENTRIES:
        p = out_dir / entry
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        elif p.is_symlink() or p.exists():
            p.unlink()


def build_rows(eps: list[int], src: Source) -> list[dict]:
    """Per-episode description of an output subset, in its episode order."""
    return [
        {
            "index": new_ep,
            "source_episode_index": ep,
            "length": int(src.episodes[ep]["length"]),
            "tags": tags_of(ep, src)[0],
            "session": session_of(ep, src)[1],
            "session_key": session_of(ep, src)[0],
        }
        for new_ep, ep in enumerate(eps)
    ]


def build_subset(out_dir: Path, name: str, ordered: list[int], src: Source, plan: dict, args) -> list[dict]:
    prepare_output_dir(out_dir, args.overwrite)
    n = len(ordered)
    rows = build_rows(ordered, src)
    lengths = [row["length"] for row in rows]
    gstarts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int) if n else np.zeros(0, dtype=int)
    info = deepcopy(src.info)
    info.update(
        total_episodes=n,
        total_frames=int(sum(lengths)),
        total_videos=n * len(src.video_keys),
        total_tasks=1,
        total_chunks=max(1, math.ceil(n / src.chunks_size)),
        splits={"train": f"0:{n}"},
    )

    for new_ep, src_ep in enumerate(ordered):
        length = lengths[new_ep]
        rewrite_parquet(
            src.data_path(src_ep), src.out_path(out_dir, info, new_ep),
            src_ep=src_ep, src_task=plan["task_index"], new_ep=new_ep, gstart=int(gstarts[new_ep]), length=length,
        )
        for key in src.video_keys:
            place_file(src.video_path(src_ep, key), src.out_path(out_dir, info, new_ep, key), args.link_mode)

    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "info.json").write_text(json.dumps(info, indent=4) + "\n")
    write_jsonl(meta_dir / "tasks.jsonl", [{"task": plan["task"], "task_index": 0}])
    ep_rows, stat_rows = [], []
    for row in rows:
        new_ep, src_ep, length = row["index"], row["source_episode_index"], row["length"]
        ep = {"episode_index": new_ep, "length": length, "tasks": [plan["task"]]}
        for field in ("episode_tags", "episode_tag_labels"):
            if field in src.episodes[src_ep]:
                ep[field] = deepcopy(src.episodes[src_ep][field])
        ep_rows.append(ep)
        stats = deepcopy(src.stats[src_ep])
        stats["episode_index"] = _const_stats(length, new_ep)
        stats["task_index"] = _const_stats(length, 0)
        stats["index"] = _range_stats(length, int(gstarts[new_ep]))
        stat_rows.append({"episode_index": new_ep, "stats": stats})
    write_jsonl(meta_dir / "episodes.jsonl", ep_rows)
    write_jsonl(meta_dir / "episodes_stats.jsonl", stat_rows)
    if src.provenance:
        prov_rows = []
        for row in rows:
            src_ep, new_ep = row["source_episode_index"], row["index"]
            if src_ep in src.provenance:
                prov = deepcopy(src.provenance[src_ep])
                prov["source_lerobot_episode_index"] = src_ep
                prov["lerobot_episode_index"] = new_ep
                prov_rows.append(prov)
        write_jsonl(meta_dir / "source_provenance.jsonl", prov_rows)
    readme = src.readme or f"---\ntags:\n- lerobot\nfps: {info['fps']}\n---\n"
    readme += (
        f"\n## Subset `{name}`\n\n"
        f"Built by scripts/make_665_split.py from `{src.root}` for task {plan['task']!r}.\n"
        f"{n} episodes, {sum(lengths)} frames; source episode indices are listed in `split_manifest.json`.\n"
    )
    (out_dir / "README.md").write_text(readme)
    (out_dir / "split_manifest.json").write_text(json.dumps({"subset": name, "task": plan["task"], "episodes": rows}, indent=1) + "\n")
    return rows


# --------------------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------------------
def verify_structure(out_dir: Path, rows: list[dict], src: Source, link_mode: str) -> None:
    info = json.loads((out_dir / "meta/info.json").read_text())
    for row in rows:
        new_ep, src_ep, length = row["index"], row["source_episode_index"], row["length"]
        parquet = src.out_path(out_dir, info, new_ep)
        table = pq.read_table(parquet)
        if table.num_rows != length:
            sys.exit(f"{parquet}: {table.num_rows} rows, expected {length}")
        cols = {name: table.column(name).to_numpy() for name in REWRITTEN_COLUMNS + ("frame_index",)}
        gstart = int(cols["index"][0])
        if not (cols["episode_index"] == new_ep).all() or not (cols["task_index"] == 0).all():
            sys.exit(f"{parquet}: episode_index/task_index not rewritten")
        if not (cols["index"] == np.arange(gstart, gstart + length)).all() or not (cols["frame_index"] == np.arange(length)).all():
            sys.exit(f"{parquet}: index/frame_index not contiguous")
        source = pq.read_table(src.data_path(src_ep))
        for col in ("observation.state", "action", "timestamp"):
            if not table.column(col).equals(source.column(col)):
                sys.exit(f"{parquet}: column {col} differs from {src.data_path(src_ep)}")
        for key in src.video_keys:
            video = src.out_path(out_dir, info, new_ep, key)
            origin = src.video_path(src_ep, key)
            if not video.is_file() or video.stat().st_size == 0:
                sys.exit(f"{video}: missing or empty")
            same = video.samefile(origin) if link_mode == "symlink" else filecmp.cmp(video, origin, shallow=False)
            if not same:
                sys.exit(f"{video}: does not match {origin}")
    if len(rows) != info["total_episodes"]:
        sys.exit(f"{out_dir}: info.json total_episodes does not match content")


def verify_with_loader(out_dir: Path, rows: list[dict], src: Source, task: str) -> None:
    """Read the subset through the repo's own v2.1 metadata and dataset reader (no video decode),
    comparing boundary windows with the rows of the source parquet they were built from."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    for p in (str(ROOT / "src"), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from g05.data.lerobot.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from g05.data.lerobot.datasets.utils import get_episode_data_index

    spec = importlib.util.spec_from_file_location("validate_665_data", ROOT / "scripts/validate_665_data.py")
    validate_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validate_mod)

    repo_id = f"local/{out_dir.name}"
    meta = LeRobotDatasetMetadata(repo_id=repo_id, root=out_dir)
    lengths = [row["length"] for row in rows]
    n = len(rows)
    if meta.total_episodes != n or meta.total_frames != sum(lengths) or meta.total_tasks != 1:
        sys.exit(f"{out_dir}: loader totals {meta.total_episodes}/{meta.total_frames}/{meta.total_tasks}")
    if meta.tasks != {0: task} or sorted(meta.episodes) != list(range(n)) or sorted(meta.episodes_stats) != list(range(n)):
        sys.exit(f"{out_dir}: loader tasks/episodes/episodes_stats inconsistent")
    idx = get_episode_data_index(meta.episodes, list(range(n)))
    if idx["to"].tolist() != np.cumsum(lengths).tolist():
        sys.exit(f"{out_dir}: episode_data_index does not match episode lengths")
    for ep in range(n):
        if not (out_dir / meta.get_data_file_path(ep)).is_file():
            sys.exit(f"{out_dir / meta.get_data_file_path(ep)}: missing")
        for key in meta.video_keys:
            if not (out_dir / meta.get_video_file_path(ep, key)).is_file():
                sys.exit(f"{out_dir / meta.get_video_file_path(ep, key)}: missing")

    fps = meta.fps
    ds = LeRobotDataset(
        repo_id=repo_id, root=out_dir, episodes=list(range(n)), download_videos=False, load_images=False,
        delta_timestamps={
            "action": [k / fps for k in range(ACTION_HORIZON)],
            "observation.state": [-k / fps for k in reversed(range(OBS_HISTORY))],
        },
        tolerance_s=0.4 / fps,
    )
    if len(ds.hf_dataset) != sum(lengths):
        sys.exit(f"{out_dir}: reader sees {len(ds.hf_dataset)} frames, expected {sum(lengths)}")
    # first frame, a middle frame and the last frame of every episode exercise both padded boundaries
    probes = sorted({0, sum(lengths) - 1, sum(lengths) // 2} | {int(i) for i in idx["from"]} | {int(i) - 1 for i in idx["to"]})
    for i in probes:
        item = ds[i]
        ep = int(item["episode_index"].item())
        row = rows[ep]
        local = i - int(idx["from"][ep])
        length = row["length"]
        state, action = item["observation.state"], item["action"]
        if state.shape != (OBS_HISTORY, 17) or action.shape != (ACTION_HORIZON, 17) or item["task"] != task:
            sys.exit(f"{out_dir}: sample {i}: shape/task mismatch {tuple(state.shape)} {tuple(action.shape)} {item['task']!r}")
        if int(item["task_index"].item()) != 0 or int(item["frame_index"].item()) != local or int(item["index"].item()) != i:
            sys.exit(f"{out_dir}: sample {i}: task_index/frame_index/index mismatch")
        # windows reach beyond the episode at both ends; those entries are clamped to the boundary frame
        action_pad = item["action_is_pad"].numpy()
        state_pad = item["observation.state_is_pad"].numpy()
        if not np.array_equal(action_pad, np.arange(ACTION_HORIZON) >= length - local):
            sys.exit(f"{out_dir}: sample {i}: action_is_pad mask inconsistent")
        if not np.array_equal(state_pad, (local - np.arange(OBS_HISTORY - 1, -1, -1)) < 0):
            sys.exit(f"{out_dir}: sample {i}: observation.state_is_pad mask inconsistent")
        source = pq.read_table(src.data_path(row["source_episode_index"]))
        src_state = np.asarray(source.column("observation.state").to_pylist(), dtype=np.float32)
        src_action = np.asarray(source.column("action").to_pylist(), dtype=np.float32)
        want_state = src_state[[max(0, local - (OBS_HISTORY - 1 - k)) for k in range(OBS_HISTORY)]]
        want_action = src_action[[min(length - 1, local + k) for k in range(ACTION_HORIZON)]]
        if not np.array_equal(state.numpy(), want_state) or not np.array_equal(action.numpy(), want_action):
            sys.exit(f"{out_dir}: sample {i} (source ep {row['source_episode_index']} frame {local}) differs from source rows")
    validate_mod.validate(out_dir)
    print(f"  {out_dir.name}: LeRobotDatasetMetadata OK; LeRobotDataset(load_images=False) OK on {len(probes)} boundary probes; validate_665_data OK")


# --------------------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------------------
def print_report(plan: dict, src: Source, args) -> None:
    def describe(eps: list[int]) -> str:
        L = [int(src.episodes[e]["length"]) for e in eps]
        return f"n={len(L):3d} frames={sum(L):6d} len mean={np.mean(L) if L else 0:6.1f} p95={np.percentile(L, 95) if L else 0:5.0f}"

    print(f"\ntask {plan['task']!r} (task_index {plan['task_index']}): {len(plan['task_episodes'])} episodes in source")
    for ep, why in plan["excluded"].items():
        tags = tags_of(ep, src)[1] or tags_of(ep, src)[0] or ["clean"]
        print(f"excluded: {ep} ({why}; length {src.episodes[ep]['length']}, tags {tags})")
    for name in ("train", "val"):
        tagged = [e for e in plan[name] if tags_of(e, src)[0]]
        print(f"{name:5s}: {describe(plan[name])}  tagged={len(tagged)}")
    train_frames = sum(int(src.episodes[e]["length"]) for e in plan["train"])
    print(f"steps/epoch at batch {args.batch_size} per GPU x {args.gpus}: {train_frames // (args.batch_size * args.gpus)}")

    print("\nsession            kept  clean  tagged   val  train   len(clean)")
    by_session: OrderedDict[str, dict] = OrderedDict()
    for ep in plan["train"] + plan["val"]:
        key, disp = session_of(ep, src)
        s = by_session.setdefault(key, {"name": disp, "kept": 0, "clean": 0, "tagged": 0, "val": 0, "train": 0, "clean_len": []})
        s["kept"] += 1
        s["val"] += ep in plan["val"]
        s["train"] += ep in plan["train"]
        if tags_of(ep, src)[0]:
            s["tagged"] += 1
        else:
            s["clean"] += 1
            s["clean_len"].append(int(src.episodes[ep]["length"]))
    for s in by_session.values():
        print(f"{s['name']:18s} {s['kept']:4d} {s['clean']:6d} {s['tagged']:6d} {s['val']:5d} {s['train']:6d}   {np.mean(s['clean_len']) if s['clean_len'] else 0:8.1f}")
    shortest = sorted(plan["train"] + plan["val"], key=lambda e: src.episodes[e]["length"])[:5]
    print("shortest kept episodes: " + ", ".join(f"{e}={src.episodes[e]['length']}" for e in shortest))
    val_tags = Counter(t for e in plan["val"] for t in tags_of(e, src)[0])
    if val_tags:
        sys.exit(f"val contains tagged episodes: {dict(val_tags)}")


# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="full LeRobot v2.1 root (meta/, data/, videos/)")
    parser.add_argument("--output-root", required=True, help="creates <output-root>/<train-name> and <output-root>/<val-name>")
    parser.add_argument("--task", default=DEFAULT_TASK, help=f"task instruction to keep (default: {DEFAULT_TASK!r})")
    parser.add_argument("--task-index", type=int, default=None, help="select by task_index instead of --task")
    parser.add_argument("--exclude-episodes", default="", help="comma-separated source episode indices to drop, e.g. 659")
    parser.add_argument("--min-frames", type=int, default=0, help="drop episodes shorter than this (0 = keep all)")
    parser.add_argument("--val-size", type=int, default=100, help="number of clean episodes in val")
    parser.add_argument("--val-order", choices=("session", "index"), default="session",
                        help="episode order inside the val dir; 'session' alternates sessions because the in-training "
                             "evaluator walks val sequentially, 16 consecutive frames per eval")
    parser.add_argument("--link-mode", choices=("symlink", "copy"), default="symlink")
    parser.add_argument("--train-name", default="train")
    parser.add_argument("--val-name", default="val")
    parser.add_argument("--overwrite", action="store_true", help="rebuild existing output subset dirs")
    parser.add_argument("--dry-run", action="store_true", help="compute and report the split, write only the manifest")
    parser.add_argument("--skip-loader-check", action="store_true", help="skip the g05 reader check (structural checks still run)")
    parser.add_argument("--batch-size", type=int, default=16, help="per-GPU batch, only for the steps/epoch printout")
    parser.add_argument("--gpus", type=int, default=1, help="GPU count, only for the steps/epoch printout")
    args = parser.parse_args()
    args.exclude_episodes = [int(x) for x in str(args.exclude_episodes).split(",") if x.strip()]
    if args.val_size < 1:
        sys.exit("--val-size must be >= 1")

    src = Source(Path(args.dataset).resolve())
    plan = plan_split(src, args)
    print_report(plan, src, args)

    subsets = {"train": list(plan["train"]), "val": order_round_robin(plan["val"], src) if args.val_order == "session" else list(plan["val"])}
    out_root = Path(args.output_root).resolve()
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_dataset": str(src.root),
        "source_total_episodes": src.info["total_episodes"],
        "source_total_frames": src.info["total_frames"],
        "task": plan["task"],
        "source_task_index": plan["task_index"],
        "rule": {
            "val": "clean episodes (empty episode_tags) sampled evenly over kept episodes in source order",
            "train": "all remaining kept episodes, tagged included",
            "val_order": args.val_order,
            "link_mode": args.link_mode,
        },
        "args": vars(args),
        "excluded": {str(ep): why for ep, why in plan["excluded"].items()},
    }
    for name, eps in subsets.items():
        manifest[name] = {"dir": str(out_root / getattr(args, f"{name}_name")), "episodes": build_rows(eps, src)}
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(f"\nwrote {manifest_path}")
    if args.dry_run:
        print("dry run: no parquet, video or subset meta files were written")
        return

    for name, eps in subsets.items():
        out_dir = out_root / getattr(args, f"{name}_name")
        rows = build_subset(out_dir, name, eps, src, plan, args)
        verify_structure(out_dir, rows, src, args.link_mode)
        print(f"  {out_dir.name}: {len(rows)} episodes, structural checks OK")
    if not args.skip_loader_check:
        for name in subsets:
            out_dir = out_root / getattr(args, f"{name}_name")
            verify_with_loader(out_dir, build_rows(subsets[name], src), src, plan["task"])
    print("\ndone. Set G05_DATASET_DIR and G05_VAL_DATASET_DIR to the two subset dirs; leave G05_VAL_PROPORTION unset.")


if __name__ == "__main__":
    main()
