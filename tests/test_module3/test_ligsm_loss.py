"""Tests for LiGSM joint loss."""
import pytest
import torch


def test_ligsm_loss_shapes():
    """Smoke test: loss forward pass produces scalar."""
    pytest.skip("TODO: implement after LiGSMLoss.forward is done")


def test_depth_loss_masked():
    """Depth loss should only use valid LiDAR pixels."""
    pytest.skip("TODO")
