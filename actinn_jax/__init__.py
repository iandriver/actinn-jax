# -*- coding: utf-8 -*-

__author__ = 'Ian Driver'
__email__ = 'driver.ian@gmail.com'
__version__ = '0.3.2'


from . import actinn_utils
from . import actinn_predict
from . import hierarchy
from .actinn_predict import (
    ReferenceModel,
    train_reference,
    predict,
    celltype_predict_actinn,
)
from .hierarchy import (
    HierarchicalReferenceModel,
    discover_hierarchy,
    build_hierarchical_reference,
    annotate,
    bundled_reference,
    list_references,
    default_reference_for,
    infer_organism,
    RefinedReference,
    detect_present_classes,
    refine_to_query,
    refine_to_tissue,
)
from .splitter import Splitter, list_splitters, load_splitter
from .novelty import detect_novel_celltypes

__all__ = [
    "actinn_utils",
    "actinn_predict",
    "hierarchy",
    "ReferenceModel",
    "train_reference",
    "predict",
    "celltype_predict_actinn",
    # two-stage workflow
    "HierarchicalReferenceModel",
    "discover_hierarchy",
    "build_hierarchical_reference",
    "annotate",
    "bundled_reference",
    "list_references",
    "default_reference_for",
    "infer_organism",
    # query-adaptive refinement
    "RefinedReference",
    "detect_present_classes",
    "refine_to_query",
    "refine_to_tissue",
    # optional finer calls for one tissue
    "Splitter",
    "list_splitters",
    "load_splitter",
    # novel cell-type discovery
    "detect_novel_celltypes",
]
