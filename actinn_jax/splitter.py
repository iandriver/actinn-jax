"""Optional second step: make a broad reference's calls finer, never different.

A broad reference has no name for many tissue-specific types, so a kidney cell stops at
"Renal epithelial cell - Loop of Henle" where its authors would name the segment. A
splitter is a small network trained on one tissue's own cell-type names. It looks only at
calls it has been cleared to split, and only offers types *below* that call in the Cell
Ontology, so it cannot move a cell to another branch.

    model = aj.bundled_reference("panhuman_distill_v1")
    adata = aj.annotate(adata, model, split="kidney")
    adata.obs[["celltype", "celltype_split"]]      # the first call, and the finer one

Off unless asked for. A wrong split turns a vague but true call into a precise false one,
so the reference's own call always stays in ``celltype``.
"""
import json
import os

import numpy as np
import pandas as pd

from .hierarchy import HierarchicalReferenceModel


class Splitter:
    """A tissue network plus the table of calls it may split.

    Parameters
    ----------
    model : HierarchicalReferenceModel
        The network over the tissue's cell types.
    splits : dict
        ``{call_cl: [candidate, ...]}``. ``call_cl`` is the Cell Ontology id of a call that
        may be split. Each candidate is ``{"name", "cl", "depth", "members"}``:
        ``members`` are the network's classes at or below the candidate, and ``depth`` is
        its number of ancestors in the ontology. Storing them means annotation does not
        need the ontology file.
    threshold : float
        Probability a candidate must reach, summed over ``members``.
    """

    def __init__(self, model, splits, threshold=0.5, info=None):
        known = set(model.classes)
        for cl, candidates in splits.items():
            for c in candidates:
                missing = set(c["members"]) - known
                if missing or not c["members"]:
                    raise ValueError(
                        f"splitter table for {cl}: '{c['name']}' lists classes the network "
                        f"does not have: {sorted(missing) or 'none given'}")
        self.model = model
        self.splits = {k: list(v) for k, v in splits.items()}
        self.threshold = float(threshold)
        self.info = dict(info) if info else {}

    def _class_proba(self, adata, use_raw, chunk_size):
        """Probability of every network class, ``(n_cells, n_classes)``."""
        m = self.model
        genes = m._resolve_gene_ids(adata, use_raw)
        kw = dict(use_raw=use_raw, chunk_size=chunk_size, gene_names=genes, _skip_match=True)
        coarse = m.coarse.predict_proba(adata, **kw)
        column = {c: i for i, c in enumerate(m.classes)}
        out = np.zeros((adata.n_obs, len(m.classes)), dtype=np.float32)
        for j, group in enumerate(m.coarse.classes):
            fine = m.fine[str(group)]
            if isinstance(fine, str):
                out[:, column[fine]] = coarse[:, j]
            else:
                cols = [column[str(c)] for c in fine.classes]
                out[:, cols] = fine.predict_proba(adata, **kw) * coarse[:, [j]]
        return out

    def split_frame(self, adata, calls, class_to_cl, use_raw="auto", chunk_size=50000):
        """Split ``calls`` where the network is sure enough.

        ``calls`` holds one label per cell and ``class_to_cl`` maps those labels to Cell
        Ontology ids. Returns a DataFrame with ``split`` (the finer label, or the original
        call where nothing was split) and ``split_probability`` (NaN where nothing was).
        """
        calls = np.asarray(calls).astype(object)
        out = calls.copy()
        prob = np.full(len(calls), np.nan, dtype=np.float32)
        cls = np.array([class_to_cl.get(c, "") for c in calls], dtype=object)
        rows = np.flatnonzero(np.isin(cls, list(self.splits)))
        if len(rows):
            proba = self._class_proba(adata[rows], use_raw, chunk_size)
            column = {c: i for i, c in enumerate(self.model.classes)}
            for cl in np.unique(cls[rows].astype(str)):
                here = cls[rows] == cl
                candidates = self.splits[cl]
                score = np.stack([proba[here][:, [column[c] for c in cand["members"]]].sum(1)
                                  for cand in candidates], axis=1)
                depth = np.array([cand["depth"] for cand in candidates], dtype=float)
                # Deepest candidate that is likely enough; the more likely one on a tie.
                rank = np.where(score >= self.threshold, depth + score, -1.0)
                best = rank.argmax(1)
                sure = rank.max(1) >= 0
                idx = rows[here][sure]
                out[idx] = np.array([c["name"] for c in candidates], dtype=object)[best[sure]]
                prob[idx] = score[np.flatnonzero(sure), best[sure]]
        return pd.DataFrame({"split": out, "split_probability": prob},
                            index=list(adata.obs_names))

    def save(self, path):
        self.model.save(path)
        with open(os.path.join(path, "splitter.json"), "w") as fh:
            json.dump({"threshold": self.threshold, "splits": self.splits,
                       "info": self.info}, fh, indent=1)
        return path

    @classmethod
    def load(cls, path):
        with open(os.path.join(path, "splitter.json")) as fh:
            d = json.load(fh)
        return cls(HierarchicalReferenceModel.load(path), d["splits"],
                   threshold=d["threshold"], info=d.get("info"))


def _splitters_dir():
    return os.path.join(os.path.dirname(__file__), "splitters")


def list_splitters():
    """Names of the splitters shipped with the package."""
    root = _splitters_dir()
    if not os.path.isdir(root):
        return []
    return sorted(n for n in os.listdir(root)
                  if os.path.exists(os.path.join(root, n, "splitter.json")))


def load_splitter(name):
    """Load a shipped splitter by name (``"kidney"``), or one saved in a directory."""
    if name in list_splitters():
        return Splitter.load(os.path.join(_splitters_dir(), name))
    if os.path.exists(os.path.join(str(name), "splitter.json")):
        return Splitter.load(str(name))
    raise ValueError(f"No splitter named '{name}'. Available: "
                     f"{', '.join(list_splitters()) or 'none'}")
