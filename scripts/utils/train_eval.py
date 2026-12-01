"""Periodic in-training evaluation, extracted from scripts/finetune.py.

Owns the eval dataloader iteration state and the rollout → metric-reduce →
snapshot pipeline, so the training loop only calls ``evaluator.evaluate(...)``.
"""

import logging
import math
import time

import torch.distributed as dist
from tqdm import tqdm

from utils.eval_snapshot import save_eval_snapshot
from utils.metric import (
    reduce_payload,
    reduce_per_emb_metrics,
    rollout_and_calculate_metrics,
)
from utils.rm665_diagnostics import codec_reconstruction_metrics, degree_log_metrics

logger = logging.getLogger(__name__)


class FullValAccumulator:
    """Sums over one full validation pass, mergeable across batches and DDP ranks.

    Per-embodiment entries are the raw sum/count dicts of ``_compute_per_emb_raw``
    (added, so the final means are exact over every valid element). Scalar metrics are
    per-batch means kept as ``[sum(value * batch_size), batch_size]``; negative values are
    the ``-1`` "unavailable" sentinel of ``rollout_and_calculate_metrics`` and are skipped.
    """

    def __init__(self):
        self.per_emb = {}
        self.scalars = {}
        self.frames = 0
        self.batches = 0

    def add(self, metrics, per_emb_raw, batch_size):
        for emb, entry in (per_emb_raw or {}).items():
            acc = self.per_emb.setdefault(emb, {})
            for k, v in entry.items():
                acc[k] = acc.get(k, 0.0) + float(v)
        for k, v in (metrics or {}).items():
            v = float(v)
            if not math.isfinite(v) or v < 0:
                continue
            acc = self.scalars.setdefault(k, [0.0, 0.0])
            acc[0] += v * batch_size
            acc[1] += batch_size
        self.frames += int(batch_size)
        self.batches += 1

    def payload(self):
        return {"per_emb": self.per_emb, "scalars": self.scalars, "frames": self.frames, "batches": self.batches}

    @classmethod
    def merge(cls, payloads):
        """Combine the rank payloads into one accumulator."""
        merged = cls()
        for p in payloads:
            merged.frames += int(p.get("frames", 0))
            merged.batches += int(p.get("batches", 0))
            for emb, entry in p.get("per_emb", {}).items():
                acc = merged.per_emb.setdefault(emb, {})
                for k, v in entry.items():
                    acc[k] = acc.get(k, 0.0) + float(v)
            for k, (s, w) in p.get("scalars", {}).items():
                acc = merged.scalars.setdefault(k, [0.0, 0.0])
                acc[0] += float(s)
                acc[1] += float(w)
        return merged

    def metrics(self):
        """Metrics in the same key layout as the single-batch eval (before degree renaming)."""
        out = {}
        for emb, m in self.per_emb.items():
            prefix = f"per_emb/{emb}"
            fm_valid = m.get("fm_valid_count", 0)
            if fm_valid > 0:
                out[f"{prefix}/eval/fm_action_l1"] = m["fm_l1_sum"] / fm_valid
                out[f"{prefix}/eval/fm_action_acc"] = m["fm_acc_correct"] / fm_valid
            ar_valid = m.get("ar_valid_count", 0)
            if ar_valid > 0:
                out[f"{prefix}/eval/ar_action_l1"] = m["ar_l1_sum"] / ar_valid
            out[f"{prefix}/eval/sample_count"] = int(m["sample_count"])
        for k, (s, w) in self.scalars.items():
            if w > 0:
                out[f"eval/action/{k}"] = s / w
        # Exact overall L1 from the same sums; the scalar path is only batch-weighted.
        for label, sum_key, count_key in (
            ("fm", "fm_l1_sum", "fm_valid_count"),
            ("ar", "ar_l1_sum", "ar_valid_count"),
        ):
            total = sum(m.get(sum_key, 0.0) for m in self.per_emb.values())
            count = sum(m.get(count_key, 0.0) for m in self.per_emb.values())
            if count > 0:
                out[f"eval/action/rollout/{label}_action_l1"] = total / count
        return out


class PeriodicEvaluator:
    """Runs one eval batch periodically during training and returns log metrics."""

    def __init__(self, eval_dataloader, eval_sampler, eval_processor, parts_meta, output_dir):
        self.eval_dataloader = eval_dataloader
        self.eval_sampler = eval_sampler
        self.eval_processor = eval_processor
        self.parts_meta = parts_meta
        self.output_dir = output_dir
        self._iter = iter(eval_dataloader)
        self.full_dataloader = None

    def set_full_dataloader(self, dataloader):
        """Dataloader used by evaluate_full (may cover a frame-strided subset of the val set)."""
        self.full_dataloader = dataloader

    def _next_batch(self):
        try:
            return next(self._iter)
        except StopIteration:
            self.eval_sampler.set_epoch(self.eval_sampler.epoch + 1)
            self._iter = iter(self.eval_dataloader)
            return next(self._iter)

    def evaluate(self, model, accelerator, step: int, eval_batch=None) -> dict:
        """Run rollout metrics on one eval batch (or a provided batch, e.g. overfit mode).

        Returns a flat dict ready to merge into the tracker ``log_dict``:
        ``eval/action/*`` for aggregate metrics, ``per_emb/*`` for per-embodiment ones,
        plus the eval wall time under ``_eval_time_sec`` (not logged by tracker prefix).
        """
        start_time = time.time()
        if eval_batch is None:
            eval_batch = self._next_batch()

        rollout_metrics, per_emb_raw, eval_preds = rollout_and_calculate_metrics(
            eval_batch,
            model,
            accelerator,
            processor=self.eval_processor,
            return_per_emb_raw=True,
            return_preds=True,
            parts_meta=self.parts_meta,
        )
        if dist.is_initialized():
            # All ranks must participate in the collective op unconditionally,
            # even when this rank's dict is empty, otherwise other ranks hang.
            rollout_metrics = reduce_payload(
                {
                    k: (v.item() if hasattr(v, "item") else float(v))
                    for k, v in rollout_metrics.items()
                }
            )
            per_emb_metrics = reduce_per_emb_metrics(per_emb_raw or {})
            rollout_metrics.update(per_emb_metrics)
        elif per_emb_raw:
            per_emb_metrics = reduce_per_emb_metrics(per_emb_raw)
            rollout_metrics.update(per_emb_metrics)

        log_dict = {}
        for k, v in rollout_metrics.items():
            if k.startswith("per_emb/"):
                log_dict[k] = v  # per_emb/ already includes the eval/ sub-prefix.
            else:
                log_dict[f"eval/action/{k}"] = v

        # Tracker-only units: keep model inputs, losses and saved predictions unchanged.
        log_dict = degree_log_metrics(log_dict, self.eval_processor)
        log_dict.update(codec_reconstruction_metrics(eval_batch, model, self.eval_processor))

        try:
            save_eval_snapshot(
                eval_batch,
                eval_preds,
                self.output_dir,
                step,
                parts_meta=self.parts_meta,
            )
        except Exception as e:
            logger.warning(
                f"save_eval_snapshot failed at step {step}, skipping: {e}",
                exc_info=True,
            )

        eval_time = time.time() - start_time
        logger.info(f"Evaluation took {eval_time:.2f} seconds")
        log_dict["_eval_time_sec"] = eval_time
        return log_dict

    def evaluate_full(self, model, accelerator, step: int, codec_batches: int = 1, snapshot_samples: int = 4) -> dict:
        """One pass over every batch of ``full_dataloader`` on all ranks; sample-weighted metrics.

        Must be called by every rank (one ``all_gather_object`` at the end). Keys mirror
        ``evaluate`` under ``eval_full/action/`` and ``per_emb_full/`` so the single-batch
        curve stays readable next to them. The model is put in eval mode for the pass
        (training-time memory-frame drop and dropout must not add noise to the metric).
        """
        if self.full_dataloader is None:
            raise RuntimeError("evaluate_full needs set_full_dataloader() first")
        start_time = time.time()
        was_training = model.training
        model.eval()
        acc = FullValAccumulator()
        codec_log = {}
        try:
            progress = tqdm(
                self.full_dataloader,
                desc=f"full val step {step}",
                leave=False,
                disable=not accelerator.is_main_process,
            )
            for batch_idx, batch in enumerate(progress):
                batch_size = int(batch["action"].shape[0])
                first = batch_idx == 0
                if first:
                    metrics, per_emb_raw, eval_preds = rollout_and_calculate_metrics(
                        batch, model, accelerator,
                        processor=self.eval_processor,
                        return_per_emb_raw=True,
                        return_preds=True,
                        parts_meta=self.parts_meta,
                    )
                else:
                    metrics, per_emb_raw = rollout_and_calculate_metrics(
                        batch, model, accelerator,
                        processor=self.eval_processor,
                        return_per_emb_raw=True,
                        parts_meta=self.parts_meta,
                    )
                acc.add(metrics, per_emb_raw, batch_size)
                # codec metrics do their own all_reduce, so every rank runs the same few batches
                if batch_idx < codec_batches:
                    codec_log.update(codec_reconstruction_metrics(batch, model, self.eval_processor))
                if first:
                    save_eval_snapshot(
                        batch, eval_preds, self.output_dir, step,
                        parts_meta=self.parts_meta, max_samples=snapshot_samples,
                    )
        finally:
            model.train(was_training)

        payloads = [acc.payload()]
        if dist.is_initialized():
            payloads = [None] * dist.get_world_size()
            dist.all_gather_object(payloads, acc.payload())
        merged = FullValAccumulator.merge(payloads)
        log_dict = degree_log_metrics(merged.metrics(), self.eval_processor)
        log_dict = {
            (f"eval_full/action/{k[len('eval/action/'):]}" if k.startswith("eval/action/")
             else f"per_emb_full/{k[len('per_emb/'):]}" if k.startswith("per_emb/")
             else k): v
            for k, v in log_dict.items()
        }
        for k, v in codec_log.items():
            log_dict[f"eval_full/{k[len('eval/'):]}" if k.startswith("eval/") else f"eval_full/{k}"] = v
        elapsed = time.time() - start_time
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        log_dict["eval_full/meta/num_samples"] = int(merged.frames)
        log_dict["eval_full/meta/num_batches"] = int(merged.batches)
        log_dict["eval_full/meta/time_sec"] = elapsed
        log_dict["eval_full/meta/time_per_batch_sec"] = elapsed / max(1, merged.batches // max(1, world_size))
        logger.info(
            f"Full validation at step {step}: {merged.frames} samples in {elapsed / 60:.1f} min "
            f"({log_dict['eval_full/meta/time_per_batch_sec']:.2f} s/batch)"
        )
        return log_dict
