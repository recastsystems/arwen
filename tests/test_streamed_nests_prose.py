"""What the streaming-x-nesting seam actually does, pinned to the capability.

``moving_domains_in_host_memory`` ignores nesting: it only brings the store of
a domain that moves into host memory where the file asked for one on the card.
Several comment blocks
went on asserting a load-time refusal of ``[tiles] mode = 'on'`` over a
domain tree, and one of them named a second refusal -- an edge with BOTH
ends streamed in ``NestCoupler.force`` -- that no code has ever made.

These tests are written in the house style of the other source-pinning
gates: assert the presence of the SEAM, not merely the absence of a string,
so deleting the capability cannot make them pass.
"""

from __future__ import annotations

import inspect

import pytest

from gpuwm.core import model as model_mod
from gpuwm.core import streaming
from gpuwm.core.nest import NestCoupler


def test_the_dispatch_does_not_claim_a_both_ends_streamed_refusal():
    """The claim goes, and the capability it misdescribed is pinned here.

    ``gpuwm/core/model.py``'s feedback dispatch used to end its note with
    "(cross-scheme edges off a streamed parent in ``_coupled_parent_field``,
    an edge with BOTH ends streamed in ``force``)".  The second half was
    never true and the first half is now a capability, so both halves are
    gone.  The two ``NestWindowSource`` constructions below are what makes
    the second half false: ``force`` builds one over the PARENT's state and
    one over the CHILD's, in the same branch, which is an edge with both
    ends streamed running rather than being refused.
    """
    dispatch = inspect.getsource(model_mod)
    assert "BOTH ends streamed in" not in dispatch, (
        "the feedback dispatch still advertises a refusal of an edge with "
        "both ends streamed; NestCoupler.force implements that edge")

    # Since ca9a31110f both sources are built read-only (FORCE reads a split
    # grid's windows in one batch), so the constructor may carry keywords.
    import re

    force = inspect.getsource(NestCoupler.force)
    assert re.search(r"NestWindowSource\(parent\.state\s*[,)]", force), (
        "force no longer windows the PARENT through NestWindowSource; the "
        "both-ends-streamed capability this test pins is gone")
    assert re.search(r"NestWindowSource\(node\.state\s*[,)]", force), (
        "force no longer windows the CHILD through NestWindowSource; the "
        "both-ends-streamed capability this test pins is gone")


def test_the_coupler_no_longer_refuses_a_cross_scheme_edge_off_a_store():
    """The other half of the retired parenthetical, pinned the same way."""
    coupled = inspect.getsource(NestCoupler._coupled_parent_field)
    assert "unimplemented" not in coupled
    assert "_sync_in(" in coupled, (
        "the cross-scheme arm no longer pulls through the store seam; a "
        "streamed parent would map its attach-time air into the edge")


def test_a_streamed_tree_with_no_relocation_is_admitted():
    """The behavioural control, GREEN before and after the prose fix.

    The comments this change corrects claim ``mode = 'on'`` over a tree is
    refused at load.  Build exactly that tree -- two domains, one tree-wide
    ``[tiles] mode = 'on'``, no ``[relocation]`` -- and the seam every front
    door calls admits it.  Without this the prose correction could be waved
    through on a route that really does refuse.
    """
    from test_streaming import _build, _raw_nested_experiment

    raw = _raw_nested_experiment()
    raw["tiles"] = {"mode": "on"}
    exp = _build(raw)

    assert [dc.grid_id for dc in exp.domains] == [1, 2]
    assert exp.tiles.mode == "on"
    assert streaming.moving_domains_in_host_memory(exp, source="test") is exp


def test_only_a_moving_domain_has_its_device_store_brought_into_host_memory():
    """A move holds the old and the new domain at once: both on the card would cost it twice."""
    from test_streaming import _build, _raw_nested_experiment

    raw = _raw_nested_experiment()
    raw["tiles"] = {"mode": "on", "store": "device"}
    assert all(domain.tiles is None for domain in _build(raw).domains)
    raw["relocation"] = {
        "enabled": True, "grid_id": 2,
        "move": [{"at_seconds": 120.0, "di_parent_cells": 1,
                  "dj_parent_cells": 0}]}
    exp = _build(raw)
    assert [streaming.options_for_domain(domain, exp.tiles).store for domain in exp.domains] == ["device", "host"]
