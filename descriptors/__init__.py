"""Descriptor calculation and generated descriptor utilities."""

from .compute import auto_rdkit_descriptor_names, compute_descriptors
from .generate import GeneratedDescriptorSpec, evaluate_generated_descriptor

__all__ = [
    "GeneratedDescriptorSpec",
    "auto_rdkit_descriptor_names",
    "compute_descriptors",
    "evaluate_generated_descriptor",
]

