# SPDX-License-Identifier: Apache-2.0
"""Shared names for the docs review provenance tests."""

from __future__ import annotations

from scripts.docs_review.provenance import LabelSource

PERSON = LabelSource(
    source_type="independent_human_adjudication",
    adjudication_status="final",
    decided_by="annotator-a",
)
