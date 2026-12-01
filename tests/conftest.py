"""Shared test setup: dlomix needs its backend before pcs_transformer is imported."""

import os

os.environ.setdefault("DLOMIX_BACKEND", "pytorch")
