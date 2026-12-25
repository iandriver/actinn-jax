"""Tests for the optional tissue splitter."""

import warnings

import pytest

import actinn_jax as aj
from conftest import make_adata

# type_0 and type_1 are finer forms of "parent"; type_2 and type_3 are unrelated.
CL = {"parent": "CL:P", "type_2": "CL:2", "type_3": "CL:3"}


def _build(adata, key):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*gradient steps.*")
        return aj.build_hierarchical_reference(
            adata, key, hierarchy={t: "all" for t in adata.obs[key].unique()},
            num_epochs=50, batch_size=128, print_cost=False)


def _candidate(name, depth=2, members=None):
    return {"name": name, "cl": name, "depth": depth, "members": members or [name]}


@pytest.fixture(scope="module")
def models():
    ref = make_adata(n_types=4, seed=1)
    ref.obs["broad"] = ref.obs["celltype"].replace({"type_0": "parent", "type_1": "parent"})
    broad = _build(ref, "broad")
    broad.class_to_cl = dict(CL)
    return broad, _build(ref, "celltype")


def _splitter(models, **kw):
    return aj.Splitter(models[1], {"CL:P": [_candidate("type_0"), _candidate("type_1")]}, **kw)


def test_off_by_default(models):
    out = aj.annotate(make_adata(n_types=4, seed=2), models[0], output_label_name="pred")
    assert not [c for c in out.obs if "split" in c]


def test_split_refines_only_cleared_calls_and_keeps_the_first_call(models):
    plain = aj.annotate(make_adata(n_types=4, seed=2), models[0], output_label_name="pred")
    out = aj.annotate(make_adata(n_types=4, seed=2), models[0], output_label_name="pred",
                      split=_splitter(models))
    assert (out.obs["pred"] == plain.obs["pred"]).all()
    parent = (out.obs["pred"] == "parent").to_numpy()
    assert parent.any() and (~parent).any()
    truth = out.obs["celltype"].to_numpy()
    assert (out.obs["pred_split"].to_numpy()[parent] == truth[parent]).mean() > 0.9
    assert (out.obs["pred_split"][~parent] == out.obs["pred"][~parent]).all()
    assert out.obs["pred_split_probability"][~parent].isna().all()


def test_unsure_cells_keep_the_first_call(models):
    out = aj.annotate(make_adata(n_types=4, seed=2), models[0], output_label_name="pred",
                      split=_splitter(models, threshold=1.01))
    assert (out.obs["pred_split"] == out.obs["pred"]).all()
    assert out.obs["pred_split_probability"].isna().all()


def test_unknown_cells_are_not_split(models):
    out = aj.annotate(make_adata(n_types=4, seed=2), models[0], output_label_name="pred",
                      split=_splitter(models), min_prob=1.01)
    assert (out.obs["pred_split"] == "unknown").all()


def test_deepest_sure_candidate_wins(models):
    both = _candidate("either", depth=1, members=["type_0", "type_1"])
    s = aj.Splitter(models[1], {"CL:P": [both, _candidate("type_0")]})
    out = aj.annotate(make_adata(n_types=4, seed=2), models[0], output_label_name="pred", split=s)
    parent = out.obs["pred"] == "parent"
    got = out.obs[parent].groupby("celltype", observed=True)["pred_split"].agg(
        lambda x: x.value_counts().index[0])
    assert got["type_0"] == "type_0" and got["type_1"] == "either"


def test_works_through_a_refined_reference(models):
    q = make_adata(n_types=4, seed=2)
    refined = aj.refine_to_query(models[0], q)
    out = aj.annotate(q, refined, output_label_name="pred", split=_splitter(models))
    assert (out.obs["pred_split"] == "type_0").any()


def test_save_load_roundtrip(models, tmp_path):
    q = make_adata(n_types=4, seed=2)
    s = _splitter(models, info={"name": "toy"})
    path = s.save(str(tmp_path / "toy"))
    a = aj.annotate(q.copy(), models[0], split=s, output_label_name="pred")
    b = aj.annotate(q.copy(), models[0], split=path, output_label_name="pred")
    assert (a.obs["pred_split"] == b.obs["pred_split"]).all()
    assert aj.load_splitter(path).info == {"name": "toy"}


def test_clear_errors(models):
    q = make_adata(n_types=4, seed=2)
    with pytest.raises(ValueError, match="No splitter named 'elbow'.*kidney"):
        aj.annotate(q, models[0], split="elbow")
    with pytest.raises(ValueError, match="Cell Ontology ids"):
        aj.annotate(q, models[1], split=_splitter(models))
    with pytest.raises(ValueError, match="does not have"):
        aj.Splitter(models[1], {"CL:P": [_candidate("nope")]})
    assert "pred" not in q.obs and "celltype_split" not in q.obs


def test_shipped_kidney_splitter_matches_the_default_reference():
    assert "kidney" in aj.list_splitters()
    s = aj.load_splitter("kidney")
    ref = aj.bundled_reference("panhuman_distill_v1")
    assert set(s.splits) <= set(ref.class_to_cl.values())
    # It is an add-on: it must never be offered, or picked by default, as a reference.
    assert "kidney" not in {r["name"] for r in aj.list_references()}


def test_cli_writes_split_columns(tmp_path):
    import pandas as pd
    from actinn_jax.cli import main

    ref = aj.bundled_reference("panhuman_distill_v1")
    genes = [str(g) for g in ref.coarse.norm_genes][:4000]
    q = make_adata(n_per_type=5, n_genes=len(genes), n_types=2, seed=3)
    q.var_names = genes
    q.write_h5ad(tmp_path / "q.h5ad")
    out = tmp_path / "a.csv"
    args = ["annotate", str(tmp_path / "q.h5ad"), "-r", "panhuman_distill_v1", "-o", str(out)]
    main(args)
    assert "celltype_split" not in pd.read_csv(out)
    main(args + ["--split", "kidney"])
    assert {"celltype", "celltype_split", "celltype_split_probability"} <= set(pd.read_csv(out))
