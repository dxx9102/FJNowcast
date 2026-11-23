"""Shared deterministic CPU test setup."""

import random

import torch


def pytest_configure() -> None:
    random.seed(2026)
    torch.manual_seed(2026)
    torch.set_num_threads(1)
