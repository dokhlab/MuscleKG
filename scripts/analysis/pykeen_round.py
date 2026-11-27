#!/usr/bin/env python3
import argparse
import gc
import hashlib
import json
import logging
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

_here = Path(__file__).resolve()
sys.path.insert(0, str(next(p for p in _here.parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import pykeen
from neo4j import GraphDatabase
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory
from pykeen.models import RotatE, TransE, ComplEx, DistMult

from pykeen_compare import configure_plot_style, load_results_batch, REALISTIC_METRIC_KEYS
from musclekg.colors import SERIES   # shared palette (musclekg/colors.py)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

SEED = 9
TARGET_TOTAL_DEFAULT = 1_500_000
CONFIDENCE_THRESHOLD_DEFAULT = 0.70
OUT_DIR_DEFAULT = paths.OUT_PYKEEN / "pykeen_round"

# Settings shared by every setup (anything a setup overrides is listed in its own entry below).
# `loss` is a setup-level field: RotatE and TransE use NSSALoss (self-adversarial negative sampling, margin 9.0,
# PyKEEN's default); training them with BCE instead collapses their MRR.
DEFAULTS = dict(lr=5e-4, embed=256, batch_size=1024, epochs=100, loss="BCEWithLogitsLoss",
                negative_sampler="basic", eval_batch=256, slice_size=256)

# key -> run folder <tag>_<key>. alpha = how the triple budget is split across relation types; negs = negative
# samples per positive. `note` records the choice (from the hyperparameter search in pykeen_musclekg.ipynb).
SETUP_SPECS = {
    "RotatE": dict(
        model=RotatE, alpha=1.0, negs=128, loss="NSSALoss", model_kwargs={"embedding_dim": 256},
        note="proportional sampling, 128 negatives, self-adversarial loss"),
    "TransE": dict(
        model=TransE, alpha=1.0, negs=128, loss="NSSALoss", model_kwargs={"embedding_dim": 256},
        note="proportional sampling, 128 negatives, self-adversarial loss"),
    "ComplEx_sqrt": dict(
        model=ComplEx, alpha=0.5, negs=64, model_kwargs={"embedding_dim": 256},
        note="square-root sampling (more triples for small relation types), 64 negatives"),
    "ComplEx": dict(
        model=ComplEx, alpha=1.0, negs=64, model_kwargs={"embedding_dim": 256},
        note="proportional sampling, 64 negatives"),
    "ComplEx_neg128": dict(
        model=ComplEx, alpha=1.0, negs=128, model_kwargs={"embedding_dim": 256},
        note="proportional sampling, 128 negatives"),
    "DistMult": dict(
        model=DistMult, alpha=1.0, negs=64,
        model_kwargs={"embedding_dim": 256, "relation_initializer": "xavier_uniform_", "regularizer": None},
        note="proportional sampling, 64 negatives, no regularizer, xavier relation init"),
}


# ═══════════════════════════════════════════════════════════════════════════════════════════════
# Progress dashboard — two in-place terminal lines per model (epochs, batches of the current epoch).
# Same patch-tqdm-inside-pykeen mechanism as the notebook, but drawn with ANSI cursor moves to a
# real terminal instead of an IPython display_id (the notebook's approach needs a live kernel this
# script doesn't have). Falls back to one plain log line per update when stdout isn't a terminal
# (e.g. output redirected to a file), so it never spams control codes into a log.
# ═══════════════════════════════════════════════════════════════════════════════════════════════

def _bar(n, total, width=28):
    frac = 0.0 if not total else max(0.0, min(1.0, n / total))
    k = int(round(frac * width))
    return "#" * k + "-" * (width - k) + f" {frac * 100:5.1f}%"


def _hms(sec):
    sec = int(sec)
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def _is_tty():
    try:
        return sys.stdout.isatty()
    except Exception:
        return False


_CURRENT = [None]   # the active _Dash, or None outside train_and_evaluate()


class _Dash:

    def __init__(self, label, epochs):
        self.label, self.epochs = label, epochs
        self.epoch = self.batch = 0
        self.batches = None
        self.postfix = ""
        self.t0 = self._last = time.time()
        self.finished = False
        self.stats = {"epoch": 0, "batch": 0, "other": 0}
        self._lines_printed = 0
        self.draw(force=True)

    def text(self):
        b = self.batches
        return (f"{self.label}   [{_hms(time.time() - self.t0)} elapsed]\n"
                f"  epochs   {_bar(self.epoch, self.epochs)}  {self.epoch}/{self.epochs}{self.postfix}\n"
                f"  batches  {_bar(self.batch, b)}  {self.batch}/{b if b else '?'}")

    def draw(self, force=False):
        now = time.time()
        if not force and now - self._last < 0.25:
            return
        self._last = now
        lines = self.text().split("\n")
        if _is_tty():
            if self._lines_printed:
                sys.stdout.write(f"\x1b[{self._lines_printed}F")
            for line in lines:
                sys.stdout.write("\x1b[2K" + line + "\n")
            sys.stdout.flush()
            self._lines_printed = len(lines)
        elif force:
            logger.info(" | ".join(l.strip() for l in lines))

    def begin_epoch(self, done_so_far):
        self.epoch_target = done_so_far
        self.batch = 0
        self.draw(force=True)

    def end_epoch(self, done):
        self.epoch = min(done, self.epochs)
        self.draw(force=True)

    def tick(self, n=1):
        self.batch += n
        if self.batches:
            self.batch = min(self.batch, self.batches)
        self.draw()

    def finish(self):
        if self.finished:
            return
        self.finished = True
        self.draw(force=True)
        logger.info("Training finished; evaluating on the test split (no progress bar)...")


class _EpochBar:

    def __init__(self, dash, iterable, total, initial):
        self.dash, self.iterable, self.initial = dash, iterable, initial
        dash.epochs = int(total) if total else dash.epochs
        dash.epoch = int(initial or 0)
        dash.stats["epoch"] += 1

    def __iter__(self):
        try:
            for i, x in enumerate(self.iterable):
                self.dash.begin_epoch(self.initial + i)
                yield x
                self.dash.end_epoch(self.initial + i + 1)
        finally:
            self.dash.finish()

    def set_postfix(self, ordered_dict=None, refresh=True, **kwargs):
        items = dict(ordered_dict or {}, **kwargs)
        self.dash.postfix = "   " + " ".join(f"{k}={v}" for k, v in items.items()) if items else ""

    def set_postfix_str(self, s="", refresh=True):
        self.dash.postfix = f"   {s}" if s else ""

    def close(self):
        self.dash.finish()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __len__(self):
        return self.dash.epochs

    def __getattr__(self, name):            # update, refresh, set_description, ... : nothing to do
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


class _BatchBar:

    def __init__(self, dash, iterable, total):
        self.dash, self.iterable, self.manual = dash, iterable, False
        try:
            total = total or len(iterable)
        except TypeError:
            pass
        dash.batches = int(total) if total else dash.batches
        dash.batch = 0
        dash.stats["batch"] += 1

    def __iter__(self):
        for x in self.iterable:
            yield x
            if not self.manual:
                self.dash.tick()

    def update(self, n=1):
        self.manual = True
        self.dash.tick(1)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __len__(self):
        return self.dash.batches or 0

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


class _NullBar:

    def __init__(self, iterable):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable if self.iterable is not None else ())

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


class _ProgressFactory:

    def __init__(self, std, is_range):
        self._std, self._is_range = std, is_range

    def __call__(self, *args, **kw):
        dash = _CURRENT[0]
        if dash is None:
            return self._std(*args, **kw)
        if self._is_range:
            iterable, args = range(*args), ()
        else:
            iterable = args[0] if args else kw.get("iterable")
        desc = str(kw.get("desc") or "").lower()
        if "epoch" in desc:
            return _EpochBar(dash, iterable, kw.get("total"), kw.get("initial") or 0)
        if "batch" in desc:
            return _BatchBar(dash, iterable, kw.get("total"))
        dash.stats["other"] += 1
        return _NullBar(iterable)

    def __getattr__(self, name):             # tqdm.write, tqdm.pandas, ...
        return getattr(self._std, name)


def install_progress_patch():
    patched = set()
    for modname, mod in list(sys.modules.items()):
        if mod is None or not (modname == "pykeen" or modname.startswith("pykeen.")):
            continue
        for attr, is_range in (("tqdm", False), ("trange", True)):
            obj = getattr(mod, "__dict__", {}).get(attr)
            if obj is None or isinstance(obj, _ProgressFactory):
                continue
            if str(getattr(obj, "__module__", "")).startswith("tqdm"):
                mod.__dict__[attr] = _ProgressFactory(obj, is_range)
                patched.add(modname)
    return sorted(patched)


def start_progress(label, epochs, style):
    if style != "text":
        return None
    install_progress_patch()
    dash = _Dash(label, epochs)
    _CURRENT[0] = dash
    return dash


def close_bars():
    dash, _CURRENT[0] = _CURRENT[0], None
    if dash is not None:
        dash.finish()


def describe_regularizers(model):
    found = set()
    for name, module in model.named_modules():
        reg = getattr(module, "regularizer", None)
        if reg is not None:
            found.add(f"{name or '<model>'}.regularizer = {type(reg).__name__}")
    return sorted(found)


# ═══════════════════════════════════════════════════════════════════════════════════════════════
# PykeenRound — triple sampling, training, and the loss / MRR / Hits@k comparison for one tagged round.
# ═══════════════════════════════════════════════════════════════════════════════════════════════

class PykeenRound:
    def __init__(self, uri, username, password, tag, out_dir,
                 target_total=TARGET_TOTAL_DEFAULT, confidence_threshold=CONFIDENCE_THRESHOLD_DEFAULT,
                 seed=SEED, progress_style="text", setup_keys=None, refresh_triples=False, sampling="storage",
                 sample_seed=None):
        self.uri, self.username, self.password = uri, username, password
        self.tag = tag
        self.out_dir = Path(out_dir)
        self.target_total = target_total
        self.confidence_threshold = confidence_threshold
        self.seed = seed
        self.progress_style = progress_style
        self.triples_cache_dir = self.out_dir / "_triples_cache"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.triples_cache_dir.mkdir(parents=True, exist_ok=True)

        keys = setup_keys if setup_keys else list(SETUP_SPECS)
        self.setups = {key: {**DEFAULTS, **SETUP_SPECS[key], "run_name": f"{tag}_{key}"} for key in keys}
        self.results = {}    # setup key -> compact summary dict
        self.errors = {}     # setup key -> error text
        self._triples = {}   # alpha -> DataFrame, in-memory cache for this process
        # --refresh-triples forces exactly one re-fetch per alpha (not per setup): every setup
        # sharing an alpha would otherwise trigger a redundant Neo4j re-fetch.
        self.refresh_triples = refresh_triples
        self.sampling = sampling          # "storage" (published) | "random"
        self.sample_seed = sample_seed    # random sampling only: None = assertion_id order; k = md5(assertion_id, k) order
        self.samples = {}                 # alpha -> size / entities / SHA-256 of the sample, for the manifest
        self._refreshed_alphas = set()

    # ── Data helpers ──────────────────────────────────────────────────────────────────────────

    def edge_counts(self):
        with GraphDatabase.driver(self.uri, auth=(self.username, self.password)) as driver:
            records, _, _ = driver.execute_query("MATCH ()-[r]->() RETURN type(r) AS rel, count(r) AS n")
        return {r["rel"]: r["n"] for r in records}

    @staticmethod
    def allocate_stratified(counts, target_total, alpha=0.5):
        allocation, remaining, budget = {}, set(counts), target_total
        for _ in range(20):
            active = {r: counts[r] for r in remaining}
            if not active or budget <= 0:
                break
            weights = {r: counts[r] ** alpha for r in active}
            total_w = sum(weights.values())
            proposed = {r: int((weights[r] / total_w) * budget) for r in active}
            newly_capped = {r: counts[r] for r, p in proposed.items() if p >= counts[r]}
            if not newly_capped:
                allocation.update(proposed)
                break
            for r, alloc in newly_capped.items():
                allocation[r] = alloc
                remaining.discard(r)
            budget -= sum(newly_capped.values())
        if remaining and budget > 0:
            active = {r: counts[r] for r in remaining}
            weights = {r: counts[r] ** alpha for r in active}
            total_w = sum(weights.values())
            for r in active:
                allocation[r] = min(counts[r], int((weights[r] / total_w) * budget))
        return allocation

    @property
    def sample_label(self):
        return self.sampling if self.sample_seed is None else f"{self.sampling}{self.sample_seed}"

    def _order_clause(self):
        if self.sampling != "random":
            return ""
        if self.sample_seed is None:
            return "ORDER BY r.assertion_id\n"
        return "ORDER BY apoc.util.md5([r.assertion_id, $sample_seed])\n"

    def fetch_triples_stratified(self, alpha):
        count_query = """
        MATCH ()-[r]->()
        WHERE r.confidence_mean >= $threshold
          AND startNode(r).name IS NOT NULL
          AND endNode(r).name IS NOT NULL
          AND NOT type(r) IN ['PREDICTED_LINK', 'NOVEL_HYPOTHESIS']
        RETURN type(r) AS rel, count(r) AS n
        ORDER BY n DESC
        """
        triple_query = """
        MATCH (h)-[r]->(t)
        WHERE type(r) = $rel
          AND r.confidence_mean >= $threshold
          AND h.name IS NOT NULL
          AND t.name IS NOT NULL
        RETURN h.name AS head, type(r) AS relation, t.name AS tail, r.confidence_mean AS confidence
        """ + self._order_clause() + "LIMIT $limit"
        driver = GraphDatabase.driver(self.uri, auth=(self.username, self.password))
        try:
            driver.verify_connectivity()
            with driver.session() as session:
                counts = {rec["rel"]: rec["n"] for rec in session.run(count_query, threshold=self.confidence_threshold)}
                logger.info(f"alpha={alpha:g}: {len(counts)} relation types above confidence {self.confidence_threshold}")
                allocation = self.allocate_stratified(counts, self.target_total, alpha=alpha)
                total_alloc = sum(allocation.values())
                logger.info(f"  allocated {total_alloc:,} / {self.target_total:,} triples "
                            f"({'on target' if total_alloc >= self.target_total * 0.99 else 'small relations exhausted'})")
                records = []
                for rel, limit in allocation.items():
                    for rec in session.run(triple_query, rel=rel, threshold=self.confidence_threshold, limit=limit,
                                           sample_seed=str(self.sample_seed)):
                        records.append({"head": rec["head"], "relation": rec["relation"],
                                        "tail": rec["tail"], "confidence": rec["confidence"]})
        finally:
            driver.close()
        df = pd.DataFrame(records)
        logger.info(f"  {len(df):,} triples across {df['relation'].nunique()} relation types")
        return df

    def get_triples(self, alpha, refresh=None):
        key = float(alpha)
        if refresh is None:
            refresh = self.refresh_triples and key not in self._refreshed_alphas
        if key in self._triples and not refresh:
            return self._triples[key]
        cache = self.triples_cache_dir / f"{self.tag}_{self.sample_label}_triples_alpha{alpha:g}".replace(".", "p")
        cache = cache.with_name(cache.name + ".csv.gz")
        if cache.exists() and not refresh:
            df = pd.read_csv(cache, keep_default_na=False, na_values=[], dtype={"head": str, "relation": str, "tail": str})
            logger.info(f"alpha={alpha:g}: loaded {len(df):,} cached triples from {cache.name}")
        else:
            df = self.fetch_triples_stratified(alpha)
            df.to_csv(cache, index=False)
            self._refreshed_alphas.add(key)
            logger.info(f"  cached -> {cache.name}")
        self._triples[key] = df
        ents = pd.concat([df["head"], df["tail"]])
        self.samples[f"alpha={alpha:g}"] = {
            "triples": int(len(df)), "entities": int(ents.nunique()), "relations": int(df["relation"].nunique()),
            # SHA-256 of the sorted "head<TAB>relation<TAB>tail" lines: the same on any machine / library version
            "sha256": hashlib.sha256("\n".join(sorted(df["head"] + "\t" + df["relation"] + "\t" + df["tail"])).encode("utf-8")).hexdigest()}
        return df

    # ── Training ──────────────────────────────────────────────────────────────────────────────

    def train_and_evaluate(self, model_cls, run_name, df_triples, *, lr, embed, negs, batch_size, epochs,
                            model_kwargs=None, loss="BCEWithLogitsLoss",
                            negative_sampler="basic", negative_sampler_kwargs=None,
                            eval_batch=256, slice_size=256, resume=False, save_triples=True):
        t0 = time.time()
        run_dir = self.out_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving to {run_dir}")

        checkpoint_path = run_dir / f"{run_name}.pt"
        if checkpoint_path.exists() and not resume:
            logger.info(f"Removing stale checkpoint {checkpoint_path.name} to force a fresh run")
            checkpoint_path.unlink()

        cols = ["head", "relation", "tail"]
        tf = TriplesFactory.from_labeled_triples(triples=df_triples[cols].astype(str).values,
                                                  create_inverse_triples=True)
        training, testing, validation = tf.split(ratios=[0.8, 0.1, 0.1], random_state=self.seed)

        dash = start_progress(run_name, epochs, self.progress_style)
        try:
            results = pipeline(
                training=training, testing=testing, validation=validation,
                model=model_cls,
                model_kwargs=model_kwargs if model_kwargs is not None else dict(embedding_dim=embed),
                optimizer="Adam", optimizer_kwargs=dict(lr=lr),
                loss=loss,
                regularizer=None, regularizer_kwargs=None,
                negative_sampler=negative_sampler,
                negative_sampler_kwargs=(negative_sampler_kwargs if negative_sampler_kwargs is not None
                                          else dict(num_negs_per_pos=negs)),
                training_kwargs=dict(num_epochs=epochs, batch_size=batch_size,
                                      checkpoint_name=f"{run_name}.pt", checkpoint_directory=str(run_dir)),
                evaluator_kwargs=dict(batch_size=eval_batch, slice_size=slice_size),
                stopper="early",
                stopper_kwargs=dict(frequency=5, patience=3, relative_delta=0.0001,
                                     metric="inverse_harmonic_mean_rank"),
                random_seed=self.seed, device="cuda", use_tqdm=True,
            )
        finally:
            close_bars()
        if dash is not None and not (dash.stats["epoch"] or dash.stats["batch"]):
            logger.warning("PyKEEN's progress bars were not intercepted, so none were drawn "
                            f"(patched modules: {install_progress_patch()}); pass --progress-style pykeen for PyKEEN's own bars")
        results.save_to_directory(str(run_dir))

        logger.info("Embedding scale check:")
        for key, tensor in results.model.state_dict().items():
            if key.endswith("_embeddings.weight"):
                t = tensor.detach().float()
                logger.info(f"  {key}: shape={tuple(t.shape)} norm={t.norm().item():.4g} mean|abs|={t.abs().mean().item():.4g}")
        regularizers = describe_regularizers(results.model)
        logger.info(f"Regularizers attached to model: {regularizers if regularizers else 'none'}")

        tf_path = run_dir / "triples_factory"
        training.to_path_binary(tf_path)
        torch.save(results.model.state_dict(), run_dir / "model_state.pt")
        if save_triples:
            df_triples.to_csv(run_dir / "triples_with_confidence.csv", index=False)
        logger.info(f"Saved -> {tf_path}/, model_state.pt" + (", triples_with_confidence.csv" if save_triples else ""))

        metrics = results.metric_results.to_df()
        realistic = metrics[(metrics["Side"] == "both") & (metrics["Rank_type"] == "realistic")]

        def mv(name):
            return float(realistic.loc[realistic["Metric"] == name, "Value"].iloc[0])

        table = pd.DataFrame({
            "Metric": ["MRR", "Hits@1", "Hits@3", "Hits@5", "Hits@10"],
            "Value": [mv("inverse_harmonic_mean_rank"), mv("hits_at_1"), mv("hits_at_3"),
                      mv("hits_at_5"), mv("hits_at_10")],
        })
        losses = [float(v) for v in results.losses]
        return {"run": run_name, "table": table, "losses": losses, "epochs_trained": len(losses),
                "wall_seconds": round(time.time() - t0, 1), "n_triples": int(len(df_triples)),
                "n_entities": int(tf.num_entities), "n_relations": int(tf.num_relations),
                "regularizers": regularizers}

    def _summary_from_disk(self, run_name):
        data = json.loads((self.out_dir / run_name / "results.json").read_text(encoding="utf-8"))
        r = data["metrics"]["both"]["realistic"]
        table = pd.DataFrame({"Metric": ["MRR", "Hits@1", "Hits@3", "Hits@5", "Hits@10"],
                               "Value": [r["inverse_harmonic_mean_rank"], r["hits_at_1"], r["hits_at_3"],
                                         r["hits_at_5"], r["hits_at_10"]]})
        losses = data.get("losses", [])
        return {"run": run_name, "table": table, "losses": losses, "epochs_trained": len(losses), "from_disk": True}

    def write_manifest(self):
        runs = {}
        for key, s in self.setups.items():
            summary = self.results.get(key)
            status = "failed" if key in self.errors else ("done" if summary else "pending")
            runs[key] = {"run_name": s["run_name"], "model": s["model"].__name__, "alpha": s["alpha"],
                         "lr": s["lr"], "embed": s["embed"], "negs": s["negs"], "batch_size": s["batch_size"],
                         "epochs": s["epochs"], "model_kwargs": s["model_kwargs"], "loss": s["loss"],
                         "status": status, "error": self.errors.get(key)}
            if summary:
                runs[key].update(mrr=float(summary["table"].set_index("Metric").loc["MRR", "Value"]),
                                 epochs_trained=summary.get("epochs_trained"),
                                 wall_seconds=summary.get("wall_seconds"), n_triples=summary.get("n_triples"),
                                 n_entities=summary.get("n_entities"), n_relations=summary.get("n_relations"),
                                 regularizers=summary.get("regularizers"))
        try:                                    # `pykeen.__version__` does not exist in recent PyKEEN releases
            from pykeen.version import get_version
            pykeen_version = get_version()
        except Exception:
            pykeen_version = getattr(pykeen, "__version__", "unknown")
        manifest = {
            "tag": self.tag, "updated": datetime.now().isoformat(timespec="seconds"),
            "neo4j_uri": self.uri, "sampling": self.sampling, "sample_seed": self.sample_seed, "samples": self.samples,
            "seed": self.seed, "target_total": self.target_total,
            "confidence_threshold": self.confidence_threshold,
            "pykeen": pykeen_version, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "runs": runs,
        }
        (self.out_dir / f"{self.tag}_run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    def run_data_checks(self):
        alphas = sorted({s["alpha"] for s in self.setups.values()})
        edge_counts = self.edge_counts()
        preview = pd.DataFrame({f"alpha={a:g}": self.allocate_stratified(edge_counts, self.target_total, a)
                                 for a in alphas}).fillna(0).astype(int)
        preview.insert(0, "edges_in_graph", pd.Series(edge_counts))
        logger.info("Allocation preview (largest 15 relation types):\n" +
                    preview.sort_values("edges_in_graph", ascending=False).head(15).to_string())
        for a in alphas:
            df = self.get_triples(a)
            logger.info(f"alpha={a:g}: {len(df):,} triples | {df['relation'].nunique()} relations | "
                        f"{pd.concat([df['head'], df['tail']]).nunique():,} entities")

    def run_setup(self, key, *, redo=False, resume=True):
        spec = self.setups[key]
        run_name = spec["run_name"]
        run_dir = self.out_dir / run_name
        done = (run_dir / "results.json").exists()

        if done and not redo:
            logger.info(f"{run_name}: results.json already present, loading metrics from disk (--redo to retrain)")
            summary = self._summary_from_disk(run_name)
        else:
            if done and redo:
                archive = self.out_dir / f"{run_name}_prev_{datetime.now():%Y%m%d_%H%M%S}"
                run_dir.rename(archive)
                logger.info(f"Previous run moved to {archive.name}")
            logger.info("=" * 70)
            logger.info(f"[{self.tag}] {run_name}  ({spec['model'].__name__}, alpha={spec['alpha']:g}, negs={spec['negs']}, "
                        f"loss={spec['loss']}, lr={spec['lr']:g}, embed={spec['embed']}, batch={spec['batch_size']}, "
                        f"epochs<={spec['epochs']})")
            logger.info("=" * 70)
            try:
                summary = self.train_and_evaluate(
                    spec["model"], run_name, self.get_triples(spec["alpha"]),
                    lr=spec["lr"], embed=spec["embed"], negs=spec["negs"], batch_size=spec["batch_size"],
                    epochs=spec["epochs"], model_kwargs=spec["model_kwargs"], loss=spec["loss"],
                    negative_sampler=spec["negative_sampler"], eval_batch=spec["eval_batch"],
                    slice_size=spec["slice_size"], resume=(resume and not redo))
                self.errors.pop(key, None)
            except Exception as e:
                self.errors[key] = repr(e)
                logger.error(f"FAILED: {run_name}: {e!r}")
                traceback.print_exc()
                if "out of memory" in str(e).lower():
                    logger.error("hint: free GPU memory (stop other processes, check `nvidia-smi`) "
                                 "or lower eval_batch/slice_size in DEFAULTS.")
                summary = None
            finally:
                close_bars()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if summary is not None:
            self.results[key] = summary
            logger.info("\n" + summary["table"].to_string(index=False))
        self.write_manifest()
        return summary

    # ── Comparison ────────────────────────────────────────────────────────────────────────────

    def compare(self, save_plot=True):
        done = {k: s for k, s in self.setups.items() if (self.out_dir / s["run_name"] / "results.json").exists()}
        pending = [k for k in self.setups if k not in done]
        if pending:
            logger.warning(f"Not finished yet: {', '.join(pending)}")
        if not done:
            logger.warning("No finished runs to compare.")
            return None
        results = load_results_batch(self.out_dir, [s["run_name"] for s in done.values()])
        table = comparison_table(results, {s["run_name"]: (k, s["model"].__name__, s["loss"]) for k, s in done.items()})
        table.to_csv(self.out_dir / f"{self.tag}_comparison.csv", index=False)
        logger.info(f"Saved {self.tag}_comparison.csv\n" + table.round(4).to_string(index=False))
        if save_plot:
            plot_comparison(table, results, self.out_dir / f"{self.tag}_comparison")
        return table


def comparison_table(results, labels):
    rows = []
    for run, d in results.items():
        if d is None:
            continue
        setup, model, loss_fn = labels[run]
        losses = d.get("losses") or []
        realistic = d["metrics"]["both"]["realistic"]
        rows.append({"setup": setup, "model": model, "loss_function": loss_fn, "epochs_trained": len(losses),
                     "final_loss": losses[-1] if losses else None, "best_loss": min(losses) if losses else None,
                     **{label: realistic[key] for label, key in REALISTIC_METRIC_KEYS.items()}, "run": run})
    return pd.DataFrame(rows).sort_values("MRR", ascending=False).reset_index(drop=True)


def plot_comparison(table, results, base: Path):
    loss_fns = list(dict.fromkeys(table["loss_function"]))
    colors = {s: SERIES[i % len(SERIES)] for i, s in enumerate(table["setup"])}   # same color per setup in every panel
    fig, axes = plt.subplots(1, len(loss_fns) + 1, figsize=(6 * (len(loss_fns) + 1), 4.6), layout="constrained",
                             gridspec_kw={"width_ratios": [1] * len(loss_fns) + [1.6]})
    for ax, fn in zip(axes, loss_fns):
        for _, r in table[table["loss_function"] == fn].iterrows():
            losses = (results.get(r["run"]) or {}).get("losses") or []
            ax.plot(range(1, len(losses) + 1), losses, color=colors[r["setup"]], lw=1.6, label=r["setup"])
        ax.set_title(f"Training loss ({fn})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    ax = axes[-1]
    metrics = ["MRR", "Hits@1", "Hits@3", "Hits@10"]
    x, w = np.arange(len(table)), 0.8 / len(metrics)
    for i, m in enumerate(metrics):
        ax.bar(x + (i - (len(metrics) - 1) / 2) * w, table[m], w, label=m, color=SERIES[i],
               edgecolor="black", lw=0.2)
    for xi, v in zip(x, table["MRR"]):
        ax.text(xi - 1.5 * w, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(table["setup"], rotation=20, ha="right")
    ax.set_ylabel("Score (realistic rank, both sides)")
    ax.set_title("Link prediction")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=len(metrics), loc="upper right")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(base.with_suffix(f".{ext}"), bbox_inches="tight", **({"dpi": 300} if ext == "png" else {}))
    plt.close(fig)
    logger.info(f"Saved {base.name}.{{pdf,svg,png}}")


def check_cuda():
    if not torch.cuda.is_available():
        logger.error("CUDA is not available. This script trains with device='cuda' and does not run on CPU; "
                      "check `nvidia-smi` and that the musclekg-addition conda environment is active.")
        sys.exit(1)
    x = torch.randn((3, 3), device="cuda")
    x = x @ x
    torch.cuda.synchronize()
    logger.info(f"CUDA OK | torch {torch.__version__} | GPU: {torch.cuda.get_device_name(0)}")
    gc.collect()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    logger.info(f"GPU memory free: {free / 1e9:.2f} GB / total: {total / 1e9:.2f} GB")


def main():
    parser = argparse.ArgumentParser(description="Train and compare PyKEEN knowledge graph embedding models.")
    parser.add_argument("--uri", default=os.environ.get("NEO4J_URI", "bolt://localhost:7690"))
    parser.add_argument("--username", default=os.environ.get("NEO4J_USER", "neo4j"))
    parser.add_argument("--password", default=os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026"))
    parser.add_argument("--tag", default="pykeen", help="prefix of every run folder and output file (default pykeen)")
    parser.add_argument("--setups", nargs="*", choices=list(SETUP_SPECS), default=None,
                        help="which setups to train / compare (default: all six)")
    parser.add_argument("--list-setups", action="store_true", help="print the setups and exit (no GPU or Neo4j needed)")
    parser.add_argument("--compare-only", action="store_true", help="no training: rebuild the comparison from finished runs")
    parser.add_argument("--redo", action="store_true", help="retrain from scratch even if results.json exists")
    parser.add_argument("--no-resume", action="store_true", help="do not resume from a PyKEEN checkpoint")
    parser.add_argument("--refresh-triples", action="store_true", help="ignore the triples cache; re-sample from Neo4j")
    parser.add_argument("--target-total", type=int, default=TARGET_TOTAL_DEFAULT,
                        help=f"triple budget (default {TARGET_TOTAL_DEFAULT:,})")
    parser.add_argument("--confidence-threshold", type=float, default=CONFIDENCE_THRESHOLD_DEFAULT)
    parser.add_argument("--sample-seed", type=int, default=None,
                        help="with --sampling random: draw the random sample for this seed (md5(assertion_id, seed) order)")
    parser.add_argument("--sampling", choices=["storage", "random"], default="storage",
                        help="within a relation type, take the first edges in Neo4j storage order (default; the published "
                             "setup) or in assertion_id (hash) order, a uniformly random sample")
    parser.add_argument("--progress-style", choices=["text", "pykeen", "none"], default="text",
                        help="'text': in-place terminal dashboard; 'pykeen': PyKEEN's own tqdm bars; 'none': silent")
    parser.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT), help="default output/pykeen/pykeen_round/")
    parser.add_argument("--skip-data-checks", action="store_true", help="skip the allocation preview / triple pre-fetch")
    parser.add_argument("--skip-plot", action="store_true", help="comparison table only, no figure")
    args = parser.parse_args()

    if args.list_setups:
        preview = pd.DataFrame([
            {"setup": k, "model": s["model"].__name__, "alpha": s["alpha"], "negs": s["negs"],
             "loss": s.get("loss", DEFAULTS["loss"]), "model_kwargs": s["model_kwargs"], "note": s["note"]}
            for k, s in SETUP_SPECS.items()])
        print(preview.set_index("setup").to_string())
        print(f"\nshared: {DEFAULTS}")
        return

    configure_plot_style()
    trainer = PykeenRound(
        uri=args.uri, username=args.username, password=args.password, tag=args.tag, out_dir=args.out_dir,
        target_total=args.target_total, confidence_threshold=args.confidence_threshold,
        progress_style=args.progress_style, setup_keys=args.setups, refresh_triples=args.refresh_triples,
        sampling=args.sampling, sample_seed=args.sample_seed)
    logger.info(f"Output: {trainer.out_dir} | setups: {', '.join(trainer.setups)}")

    if not args.compare_only:
        check_cuda()
        # Quiet PyKEEN's INFO-level chatter ("Creating inverse triples.", checkpoint messages, ...)
        logging.getLogger("pykeen").setLevel(logging.WARNING)
        import warnings
        warnings.filterwarnings("ignore", module=r"pykeen(\..*)?")
        if not args.skip_data_checks:
            trainer.run_data_checks()
        for key in trainer.setups:
            trainer.run_setup(key, redo=args.redo, resume=not args.no_resume)

    trainer.compare(save_plot=not args.skip_plot)
    written = sorted(trainer.out_dir.glob(f"{trainer.tag}_*"))
    logger.info(f"Files in {trainer.out_dir} for tag '{trainer.tag}' ({len(written)}):")
    for p in written:
        logger.info(("  [dir] " if p.is_dir() else "        ") + p.name)


if __name__ == "__main__":
    main()
