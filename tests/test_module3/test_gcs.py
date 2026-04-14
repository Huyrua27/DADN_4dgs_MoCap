"""Tests for Geometric Confidence Score."""
import pytest
import torch


def test_gcs_range():
    """GCS scores must be in [0, 1]."""
    pytest.skip("TODO: implement after GeometricConfidenceScore.compute is done")


def test_gcs_filter():
    """Filter should remove low-score Gaussians."""
    pytest.skip("TODO")
