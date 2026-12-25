"""Fast, sparse-aware ACTINN reference mapping for single-cell data.

Two usage patterns are supported:

* **One-off run** -- :func:`celltype_predict_actinn` trains on a reference and
  predicts a query in a single call (drop-in for the original API, plus it writes
  the same ``.txt`` outputs).
* **Cached reference** -- :func:`train_reference` trains once and returns a
  :class:`ReferenceModel` you can ``.save()`` / ``.load()`` and reuse to
  :func:`predict` many query datasets without retraining.

Preprocessing never densifies the full matrix: gene-name matching and intersection
happen on the sparse matrix, and only the (much smaller) shared-gene submatrix is
materialised as dense for normalization.
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from anndata import AnnData

import actinn_jax.actinn_utils as au

sc.settings.verbosity = 0

MIN_SHARED_GENES = 500


# --------------------------------------------------------------------------- #
# Sparse-aware preprocessing helpers
# --------------------------------------------------------------------------- #
def _as_csr(X):
    """Return ``X`` as a float32 scipy CSR matrix without a dense round-trip."""
    if sp.issparse(X):
        return X.tocsr().astype(np.float32, copy=False)
    return sp.csr_matrix(np.asarray(X, dtype=np.float32))


def _looks_like_counts(X, max_cells=200, max_values=100000):
    """True when a sample of ``X`` is all non-negative integers.

    Sampled rather than scanned: a few hundred cells settle the question, and the
    caller may be backed by disk. Anything that cannot be sampled (an unusual array
    type, a read error) returns True, because this only drives a warning and a false
    alarm is worse than a missed one.
    """
    try:
        n = X.shape[0]
        if n == 0:
            return True
        rows = X[:min(n, max_cells)]
        vals = rows.data if sp.issparse(rows) else np.asarray(rows).ravel()
        if vals.size == 0:                      # all-zero sample says nothing
            return True
        vals = np.asarray(vals[:max_values])
        if np.any(vals < 0):                    # log1p of CP10k never goes negative,
            return False                        # but z-scored data does
        return bool(np.all(vals == np.rint(vals)))
    except Exception:
        return True


def _warn_if_not_counts(X, slot):
    """Warn when the matrix ACTINN is about to normalize is already normalized.

    ACTINN normalizes internally (CP10k + log2), so handing it values that scanpy has
    already normalized normalizes twice. That does not error and does not produce
    obvious nonsense -- it produces confident labels that quietly differ. On pbmc3k,
    running ``sc.pp.normalize_total`` + ``sc.pp.log1p`` first changes the call for 7.6%
    of cells, concentrated in real distinctions (naive vs memory CD4 T, CD14 vs
    CD14/CD16 monocyte). The gene-identifier mismatch already warns; this is the same
    class of silent input error and warns for the same reason.
    """
    if not _looks_like_counts(X):
        warnings.warn(
            f"actinn-jax: {slot} does not look like raw counts (it holds non-integer "
            "values). ACTINN applies its own CP10k+log2 normalization, so "
            "already-normalized input is normalized twice and the labels will shift "
            "without erroring. Pass raw counts, keep them in adata.raw, or use "
            "adata.layers['counts'] -- e.g. adata.X = adata.layers['counts'].",
            UserWarning,
            stacklevel=3,
        )


def _resolve_matrix(adata, use_raw):
    """Select the count matrix + gene names, preferring raw counts when present.

    ACTINN expects raw counts. CELLxGENE-style objects keep log-normalized values
    in ``.X`` and the raw integer counts in ``.raw``. ``use_raw='auto'`` (default)
    uses ``adata.raw`` when available, otherwise ``adata.X``.
    """
    if use_raw == "auto":
        use_raw = adata.raw is not None
    if use_raw:
        if adata.raw is None:
            raise ValueError("use_raw=True but adata.raw is None.")
        _warn_if_not_counts(adata.raw.X, "adata.raw.X")
        return adata.raw.X, pd.Index(adata.raw.var_names)
    _warn_if_not_counts(adata.X, "adata.X")
    return adata.X, pd.Index(adata.var_names)


def _extract(adata, label_name=None, use_raw="auto", gene_names=None):
    """Pull counts + de-duplicated upper-cased gene names (and labels) from AnnData.

    Gene names are upper-cased and de-duplicated (first occurrence kept) using
    vectorized pandas ops -- no Python loops. ``gene_names`` optionally overrides
    the gene identifiers (e.g. an Ensembl-ID column chosen to match a reference);
    it must align with the matrix's gene axis. Returns ``(csr, gene_index, labels)``.
    """
    X, genes = _resolve_matrix(adata, use_raw)
    if gene_names is not None:
        genes = pd.Index(gene_names)
    genes = genes.astype(str).str.upper()
    keep = ~genes.duplicated(keep="first")
    X = _as_csr(X)[:, np.asarray(keep)]
    genes = genes[keep]
    labels = None if label_name is None else np.asarray(adata.obs[label_name].values)
    return X, genes, labels


# Common ``.var`` columns that hold an alternative gene identifier (Ensembl IDs or
# symbols). Tried, in order, when the query's var_names don't match the reference.
_GENE_ID_COLUMNS = (
    "ensembl_id", "ensembl", "ensemblid", "gene_ids", "gene_id", "geneid",
    "feature_id", "feature_name", "gene_name", "gene_symbol", "symbol",
    "gene", "genes", "features",
)


def _var_frame(adata, use_raw):
    """Return the ``.var`` DataFrame matching the matrix ``_resolve_matrix`` uses."""
    if use_raw == "auto":
        use_raw = adata.raw is not None
    return adata.raw.var if use_raw else adata.var


def _candidate_gene_ids(adata, use_raw):
    """Yield ``(name, pd.Index)`` gene-identifier candidates: the current var_names
    first, then any plausible ``.var`` column (case-insensitive name match)."""
    var = _var_frame(adata, use_raw)
    yield "var_names", pd.Index(var.index)
    seen, lower = set(), {c.lower(): c for c in var.columns}
    for key in _GENE_ID_COLUMNS:
        col = lower.get(key)
        if col is not None and col not in seen:
            seen.add(col)
            yield col, pd.Index(var[col].astype(str).values)


def _select_gene_ids(adata, ref_genes, use_raw):
    """Pick the gene identifier that best matches ``ref_genes``, but only switch
    away from var_names when var_names is inadequate and a column clears the floor.

    Returns ``(column_name, pd.Index)`` to override with, or ``(None, None)`` when
    the existing var_names should be used as-is (already adequate, or nothing
    better available). This is the default gene-matching pass for prediction.
    """
    ref = set(str(g).upper() for g in ref_genes)
    floor = min(MIN_SHARED_GENES, max(1, len(ref) // 2))
    overlap = lambda idx: int(idx.astype(str).str.upper().isin(ref).sum())

    cands = list(_candidate_gene_ids(adata, use_raw))
    cur_ov = overlap(cands[0][1])                     # var_names is always first
    if cur_ov >= floor:
        return None, None                             # already fine -- don't touch
    best = max(cands[1:], key=lambda c: overlap(c[1]), default=None)
    if best is not None:
        best_ov = overlap(best[1])
        if best_ov > cur_ov and best_ov >= floor:
            return best[0], best[1]
    return None, None


def _normalize(X):
    """CP10k + ``log2(x + 1)`` on a sparse matrix, returning a sparse CSR.

    The transform is sparsity-preserving (``log2(0 + 1) = 0``), so the full dense
    matrix is never materialised -- only the selected-gene submatrix is densified
    downstream. This is what keeps training/prediction memory bounded on atlases.
    """
    X = X.tocsr()
    lib = np.asarray(X.sum(axis=1)).ravel()
    inv = np.zeros_like(lib, dtype=np.float32)
    nz = lib > 0
    inv[nz] = 1e4 / lib[nz]
    Xn = (sp.diags(inv) @ X).tocsr()
    Xn.data = np.log2(Xn.data + 1.0, dtype=np.float32)
    return Xn


def _gene_filter(Xn):
    """Boolean mask of genes kept by ACTINN's expr- and CV-percentile filters.

    Computed from sparse per-column statistics (mean, E[x^2]) so the dense matrix
    is never built; result is identical to the original dense computation: genes
    are kept when both summed expression and CV fall within the 1st-99th percentile
    range across all supplied cells.
    """
    n = Xn.shape[0]
    mean = np.asarray(Xn.mean(axis=0)).ravel()
    sq = np.asarray(Xn.multiply(Xn).mean(axis=0)).ravel()
    std = np.sqrt(np.maximum(sq - mean ** 2, 0.0))
    expr = mean * n
    keep = (expr >= np.percentile(expr, 1)) & (expr <= np.percentile(expr, 99))

    cv = np.divide(std, mean, out=np.zeros_like(std), where=mean > 0)
    cvk = cv[keep]
    cv_keep = (cvk >= np.percentile(cvk, 1)) & (cvk <= np.percentile(cvk, 99))

    mask = np.zeros(Xn.shape[1], dtype=bool)
    mask[np.where(keep)[0][cv_keep]] = True
    return mask


def _project(X, gene_index, target_genes):
    """Sparse ``(n_cells, len(target_genes))`` with columns aligned to ``target_genes``.

    Genes present in ``gene_index`` are copied; genes missing from the query stay
    zero. Stays sparse (a scatter matmul places present columns into their target
    slots), so projecting a query onto a reference's gene set never densifies the
    full gene space. ``gene_index`` must be unique (it is, after de-duplication).
    """
    pos = gene_index.get_indexer(pd.Index(target_genes))
    present = np.where(pos >= 0)[0]
    if len(present) == 0:
        return sp.csr_matrix((X.shape[0], len(target_genes)), dtype=np.float32)
    sub = X[:, pos[present]]
    scatter = sp.csr_matrix(
        (np.ones(len(present), dtype=np.float32),
         (np.arange(len(present)), present)),
        shape=(len(present), len(target_genes)),
    )
    return (sub @ scatter).tocsr()


def _encode_labels(labels):
    """Return ``(int_labels, classes)`` with deterministic, sorted class order."""
    classes, inverse = np.unique(labels, return_inverse=True)
    return inverse, [str(c) for c in classes]


# --------------------------------------------------------------------------- #
# Cached reference model
# --------------------------------------------------------------------------- #
class ReferenceModel:
    """A trained ACTINN model plus everything needed to map a new query.

    Attributes
    ----------
    params : dict of numpy arrays
        Trained network weights / biases.
    norm_genes : list of str
        Gene set over which library-size normalization is computed.
    select_idx : numpy array
        Positions (within ``norm_genes``) of the genes fed to the network.
    classes : list of str
        Cell-type names, indexed by the network's output units.
    extra_params : list of dict
        Weights of further networks trained from other seeds (``n_models > 1``).
        Probabilities are averaged over ``params`` and these.
    """

    def __init__(self, params, norm_genes, select_idx, classes, mu=None, sd=None,
                 extra_params=()):
        self.params = params
        self.extra_params = list(extra_params)
        self.norm_genes = list(norm_genes)
        self.select_idx = np.asarray(select_idx)
        self.classes = list(classes)
        # Optional per-gene standardization (frozen reference mean/std over the
        # selected genes). Applied identically to every query -- a cheap
        # domain-alignment into the reference's feature space.
        self.mu = None if mu is None else np.asarray(mu, dtype=np.float32)
        self.sd = None if sd is None else np.asarray(sd, dtype=np.float32)

    @property
    def n_models(self):
        """Number of networks whose probabilities are averaged."""
        return 1 + len(self.extra_params)

    def _features_block(self, X, genes):
        """Project + normalize a sparse count block onto the reference gene space.

        Projection and normalization stay sparse; only the selected-gene columns
        are densified for the network, keeping per-chunk memory small. If the model
        was trained with ``standardize=True``, the frozen reference mean/std are
        applied to the densified block.
        """
        Xn = _normalize(_project(X, genes, self.norm_genes))
        feats = Xn[:, self.select_idx].toarray()
        if self.mu is not None:
            feats = (feats - self.mu) / self.sd
        return feats

    def _check_gene_overlap(self, genes):
        """Guard against silent degeneracy from a gene-identifier mismatch.

        If the query shares almost no genes with the reference (e.g. the query
        uses symbols while the reference uses Ensembl IDs), every cell projects
        to a near-zero vector and the model emits one constant label. Raise a
        clear, actionable error in that case; warn on merely low overlap.
        """
        ref = pd.Index([str(g).upper() for g in self.norm_genes])
        shared = int(ref.isin(genes).sum())
        # Absolute floor for large references, but never require more than half
        # of a small reference's genes (some references are intentionally small).
        floor = min(MIN_SHARED_GENES, max(1, len(ref) // 2))
        if shared < floor:
            ex_ref = ", ".join(map(str, self.norm_genes[:3]))
            ex_qry = ", ".join(map(str, list(genes[:3])))
            raise ValueError(
                f"Query shares only {shared} of the reference's {len(ref)} genes "
                f"({shared} < {floor}) -- too few to annotate. This is "
                "almost always a gene-identifier mismatch: the reference is keyed "
                f"by e.g. [{ex_ref}] but the query var_names look like [{ex_qry}]. "
                "Set adata.var_names to the matching identifier (e.g. "
                "`adata.var_names = adata.var['Ensembl_id']`) before annotating."
            )
        if shared < 0.25 * len(ref):
            warnings.warn(
                f"Query shares only {shared}/{len(ref)} reference genes "
                f"({100 * shared / len(ref):.0f}%); predictions may be unreliable. "
                "Check that query and reference use the same gene identifiers.",
                stacklevel=3,
            )

    def _match_gene_ids(self, adata, use_raw):
        """Default gene-matching pass: if the query's var_names don't match the
        reference (e.g. symbols vs Ensembl IDs), transparently fall back to the
        best-matching ``.var`` column. Returns the ``gene_names`` override for
        ``_extract`` (or ``None`` to keep var_names)."""
        col, idx = _select_gene_ids(adata, self.norm_genes, use_raw)
        if col is not None:
            warnings.warn(
                f"actinn-jax: query var_names matched few reference genes; using "
                f"adata.var['{col}'] instead (better overlap with the reference).",
                stacklevel=3,
            )
        return idx

    def predict_proba(self, adata, use_raw="auto", chunk_size=50000,
                      gene_names=None, _skip_match=False):
        """Softmax probabilities ``(n_cells, n_types)``, computed in cell chunks.

        Chunking bounds peak memory so atlas-scale queries (hundreds of thousands
        of cells) never materialise as one giant dense matrix. Gene identifiers are
        matched to the reference automatically (var_names, else a ``.var`` column);
        callers that already resolved the identifier pass ``gene_names`` and
        ``_skip_match=True`` to avoid re-resolving (and re-warning) per sub-model.
        """
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if gene_names is None and not _skip_match:
            gene_names = self._match_gene_ids(adata, use_raw)
        X, genes, _ = _extract(adata, use_raw=use_raw, gene_names=gene_names)
        self._check_gene_overlap(genes)
        n = X.shape[0]
        out = np.empty((n, len(self.classes)), dtype=np.float32)
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            feats = self._features_block(X[start:stop], genes)
            proba = au.predict_proba(self.params, feats)
            if self.extra_params:
                proba = np.mean(
                    [proba] + [au.predict_proba(p, feats) for p in self.extra_params],
                    axis=0)
            out[start:stop] = proba
        return out

    def predict_frame(self, adata, use_raw="auto", chunk_size=50000):
        """Return a tidy DataFrame of predicted label + probability, indexed by cell."""
        proba = self.predict_proba(adata, use_raw=use_raw, chunk_size=chunk_size)
        idx = np.argmax(proba, axis=1)
        frame = pd.DataFrame(
            {
                "celltype": [self.classes[i] for i in idx],
                "celltype_probability": proba[np.arange(len(idx)), idx],
            },
            index=list(adata.obs_names),
        )
        return frame, proba

    # -- persistence -------------------------------------------------------- #
    @staticmethod
    def _paths(path):
        prefix = path[:-4] if path.endswith((".npz", ".json")) else path
        return prefix + ".npz", prefix + ".json"

    def save(self, path):
        """Save weights to ``{path}.npz`` and metadata to ``{path}.json``."""
        npz_path, json_path = self._paths(path)
        os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
        extra = {}
        if self.mu is not None:
            extra["scale_mu"] = self.mu
            extra["scale_sd"] = self.sd
        # Prefixed so that a release without averaging, which reads only the W* and b*
        # arrays, still loads the file and predicts with the first network alone.
        for i, params in enumerate(self.extra_params, start=2):
            extra.update({f"m{i}_{k}": v for k, v in params.items()})
        np.savez(npz_path, **self.params, select_idx=self.select_idx, **extra)
        with open(json_path, "w") as fh:
            json.dump({"norm_genes": self.norm_genes, "classes": self.classes}, fh)
        return npz_path, json_path

    @classmethod
    def load(cls, path):
        """Load a model previously written by :meth:`save`.

        Backward-compatible: models saved before standardization existed have no
        ``scale_mu``/``scale_sd`` arrays and load with standardization disabled, and
        models saved before averaging existed load as a single network.
        """
        npz_path, json_path = cls._paths(path)
        data = np.load(npz_path)
        params = {k: data[k] for k in data.files if k.startswith(("W", "b"))}
        extra_params = []
        while f"m{len(extra_params) + 2}_W1" in data.files:
            prefix = f"m{len(extra_params) + 2}_"
            extra_params.append({k[len(prefix):]: data[k] for k in data.files
                                 if k.startswith(prefix)})
        mu = data["scale_mu"] if "scale_mu" in data.files else None
        sd = data["scale_sd"] if "scale_sd" in data.files else None
        with open(json_path) as fh:
            meta = json.load(fh)
        return cls(params, meta["norm_genes"], data["select_idx"], meta["classes"],
                   mu=mu, sd=sd, extra_params=extra_params)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def _load_adata(data):
    return sc.read_h5ad(data) if isinstance(data, str) else data


def _subsample_indices(labels, max_per_label, seed=0):
    """Balanced per-label subsampling: at most ``max_per_label`` cells per class."""
    rng = np.random.default_rng(seed)
    keep = []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        if len(idx) > max_per_label:
            idx = rng.choice(idx, max_per_label, replace=False)
        keep.append(idx)
    return np.sort(np.concatenate(keep))


def train_reference(
    train_data,
    train_label_name="celltype",
    learning_rate=au.DEFAULT_LEARNING_RATE,
    num_epochs="auto",
    batch_size="auto",
    use_raw="auto",
    max_cells_per_label=None,
    seed=au.DEFAULT_SEED,
    print_cost=True,
    standardize=False,
    n_models=1,
):
    """Train an ACTINN model on a labeled reference and return a ReferenceModel.

    Parameters
    ----------
    train_data : str or AnnData
        Path to an ``.h5ad`` file (or an AnnData) with raw counts (in ``.raw`` or
        ``.X``) and cell-type labels in ``obs[train_label_name]``.
    use_raw : {'auto', True, False}
        Use ``adata.raw`` counts when available (default 'auto').
    max_cells_per_label : int, optional
        Balance and cap training set to this many cells per class. Strongly
        recommended for large atlases -- bounds memory and speeds up training.
    batch_size : int or 'auto', default 'auto'
        Minibatch size; ``'auto'`` scales it with the reference size (see
        :func:`actinn_utils.auto_batch_size`). Atlas-scale references get a
        proportionally bigger batch, which is substantially faster and marginally
        more accurate; references under ~2k cells get a smaller one, so each epoch
        is more than a handful of updates.
    num_epochs : int or 'auto', default 'auto'
        Passes over the reference; ``'auto'`` scales the count with the reference
        size (see :func:`actinn_utils.auto_num_epochs`). A few-hundred-cell
        reference needs several hundred epochs to train at all -- at the inherited
        fixed 50 it lands near chance, silently. References of 5000 cells and up
        get ``actinn_utils.DEFAULT_NUM_EPOCHS`` (50), unchanged.
    standardize : bool, default False
        Z-score each selected gene using the reference's frozen mean/std and apply
        the same transform to every query -- a cheap domain-alignment into the
        reference feature space. Across the Open Problems label_projection datasets
        it lifts mean accuracy +0.3 pt and macro-F1 +1.1 pt (biggest gains on the
        batch-shifted / hardest datasets). Opt-in rather than default because it
        shifts the softmax probability calibration, which the two-stage refine /
        abstain thresholds (see ``hierarchy``) are tuned against; enable it for a
        one-stage accuracy win, or re-tune those thresholds before combining.
    n_models : int, default 1
        Number of networks to train, on the same cells and genes, from seeds ``seed``,
        ``seed + 1``, ... Their probabilities are averaged at prediction. One network's
        calls depend partly on its random start, and averaging cancels much of that.
        Training time and file size grow in proportion; prediction slows less, because
        normalization is done once. Averaged probabilities are lower on cells the
        networks disagree about, so re-tune any ``min_prob`` cutoff chosen for a single
        network.
    """
    if n_models < 1:
        raise ValueError(f"n_models must be at least 1, got {n_models}.")
    adata = _load_adata(train_data)
    X, genes, labels = _extract(adata, train_label_name, use_raw=use_raw)

    if max_cells_per_label is not None:
        sel = _subsample_indices(labels, max_cells_per_label, seed)
        X, labels = X[sel], labels[sel]

    # Normalize + gene-filter on the sparse matrix; densify only the selected
    # genes for the network, so memory scales with (cells x selected genes) rather
    # than (cells x all genes).
    Xn = _normalize(X)
    mask = _gene_filter(Xn)
    if mask.sum() < MIN_SHARED_GENES:
        raise ValueError(
            "Not enough informative genes after filtering "
            f"({int(mask.sum())} < {MIN_SHARED_GENES})."
        )

    select_idx = np.where(mask)[0]
    int_labels, classes = _encode_labels(labels)
    Y = au.one_hot(int_labels, len(classes))

    Xsel = Xn[:, select_idx].tocsr()

    # Frozen reference mean/std over the selected genes, computed from sparse column
    # statistics (never densifies the full matrix). Passed to au.train, which applies
    # them per minibatch, and stored on the model so the query is aligned identically.
    mu = sd = None
    if standardize:
        n = Xsel.shape[0]
        col_mean = np.asarray(Xsel.mean(axis=0)).ravel()
        col_sq = np.asarray(Xsel.multiply(Xsel).mean(axis=0)).ravel()
        mu = col_mean.astype(np.float32)
        sd = np.sqrt(np.maximum(col_sq - col_mean ** 2, 0.0)).astype(np.float32)
        sd[sd == 0.0] = 1.0

    print("Cell types in training set:", {c: i for i, c in enumerate(classes)})
    print("# Training cells:", len(labels))
    # Pass the sparse selected-gene matrix; au.train densifies per minibatch so
    # peak memory stays at (batch_size x genes), not (cells x genes).
    trained = [
        au.train(
            Xsel, Y,
            scale=(mu, sd) if standardize else None,
            starting_learning_rate=learning_rate,
            num_epochs=num_epochs,
            batch_size=batch_size,
            print_cost=print_cost,
            seed=seed + i,
        )
        for i in range(n_models)
    ]
    return ReferenceModel(trained[0], list(genes), select_idx, classes, mu=mu, sd=sd,
                          extra_params=trained[1:])


def predict(
    adata,
    reference_model,
    output_label_name="celltype",
    outpath=None,
    output_h5ad=False,
    use_raw="auto",
    chunk_size=50000,
):
    """Annotate ``adata`` using a trained :class:`ReferenceModel` (no retraining).

    Adds ``output_label_name`` and ``output_label_name + '_probability'`` to
    ``adata.obs`` (index-aligned), and optionally writes outputs to ``outpath``.
    Prediction runs in cell chunks of ``chunk_size`` to bound memory.
    """
    frame, proba = reference_model.predict_frame(
        adata, use_raw=use_raw, chunk_size=chunk_size
    )
    adata.obs[output_label_name] = frame.loc[adata.obs.index, "celltype"]
    adata.obs[output_label_name + "_probability"] = frame.loc[
        adata.obs.index, "celltype_probability"
    ]

    if outpath is not None:
        prob_df = pd.DataFrame(
            proba.T, index=reference_model.classes, columns=list(adata.obs_names)
        )
        prob_df.to_csv(
            os.path.join(outpath, "predicted_probabilities.txt"), sep="\t"
        )
        frame[["celltype"]].rename(columns={"celltype": output_label_name}).to_csv(
            os.path.join(outpath, output_label_name + "_predicted_label.txt"),
            sep="\t",
            index=False,
        )
        if output_h5ad:
            adata.write_h5ad(os.path.join(outpath, "predicted_label.h5ad"))
    return adata, reference_model


def celltype_predict_actinn(
    adata: AnnData,
    train_data_path: str,
    outpath: str,
    train_label_name: str = "celltype",
    output_label_name: str = "celltype",
    output_h5ad: bool = False,
    use_raw="auto",
):
    """One-off train-and-predict, mirroring the original public API.

    Genes are filtered jointly on the combined reference + query matrix (as in the
    original implementation) for maximum fidelity, then the model trains on the
    reference and predicts the query. Writes ``..._predicted_probabilities.txt``
    and ``..._predicted_label.txt`` to ``outpath``.

    Returns ``(adata, parameters)``.
    """
    Xq, genes_q, _ = _extract(adata, use_raw=use_raw)
    train_adata = _load_adata(train_data_path)
    Xr, genes_r, labels = _extract(train_adata, train_label_name, use_raw=use_raw)

    # Shared genes, intersected while still sparse.
    common = genes_r.intersection(genes_q)
    common = pd.Index(sorted(common))
    if len(common) < MIN_SHARED_GENES:
        raise ValueError(
            "Not enough shared genes: verify that gene names are the same format "
            f"({len(common)} < {MIN_SHARED_GENES})."
        )
    ref = _project(Xr, genes_r, common)
    qry = _project(Xq, genes_q, common)

    # Joint normalization + gene filtering across reference and query, kept sparse;
    # only the selected-gene submatrices are densified for the network.
    n_ref = ref.shape[0]
    combined = _normalize(sp.vstack([ref, qry]).tocsr())
    mask = _gene_filter(combined)
    combined = combined[:, mask]
    ref = combined[:n_ref].tocsr()           # sparse; au.train densifies per batch
    qry = combined[n_ref:].toarray()

    # Standardize genes on the reference (frozen) and align the query the same way.
    rmean = np.asarray(ref.mean(axis=0)).ravel()
    rsq = np.asarray(ref.multiply(ref).mean(axis=0)).ravel()
    mu = rmean.astype(np.float32)
    sd = np.sqrt(np.maximum(rsq - rmean ** 2, 0.0)).astype(np.float32)
    sd[sd == 0.0] = 1.0
    qry = (qry - mu) / sd

    int_labels, classes = _encode_labels(labels)
    Y = au.one_hot(int_labels, len(classes))
    print("Cell types in training set:", {c: i for i, c in enumerate(classes)})
    print("# Training cells:", len(labels))
    params = au.train(ref, Y, num_epochs="auto", scale=(mu, sd))

    proba = au.predict_proba(params, qry)
    idx = np.argmax(proba, axis=1)
    barcodes = list(adata.obs_names)

    train_save_name = os.path.basename(train_data_path).split(".h5ad")[0] \
        if isinstance(train_data_path, str) else "reference"
    prob_df = pd.DataFrame(proba.T, index=classes, columns=barcodes)
    prob_df.to_csv(
        os.path.join(outpath, train_save_name + "_predicted_probabilities.txt"),
        sep="\t",
    )

    pred = pd.DataFrame(
        {
            output_label_name: [classes[i] for i in idx],
            output_label_name + "_probability": proba[np.arange(len(idx)), idx],
        },
        index=barcodes,
    )
    pred[[output_label_name]].to_csv(
        os.path.join(outpath, output_label_name + "_predicted_label.txt"),
        sep="\t",
        index=False,
    )
    adata.obs[output_label_name] = pred.loc[adata.obs.index, output_label_name]
    adata.obs[output_label_name + "_probability"] = pred.loc[
        adata.obs.index, output_label_name + "_probability"
    ]
    if output_h5ad:
        adata.write_h5ad(os.path.join(outpath, "predicted_label.h5ad"))

    return adata, params
