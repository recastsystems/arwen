"""The look of a run's maps: the ordinary one, or another one chosen by name.

``--look next`` on ``gpuwm render``, ``go``, ``run`` and ``downscale`` draws
every map in that look; ``--look next:2m_temperature,sbcape`` only the maps
named, the others as always.  Without the word nothing changes.  The renderer
reads ``RUSTWX_STYLE`` and ``RUSTWX_LOOK_ONLY`` (rw-wrfbatch ``atlas.rs``), so
the choice reaches every worker it starts.
"""

from __future__ import annotations

import os

#: The renderer's switch, and the products it is limited to.
LOOK_ENV = "RUSTWX_STYLE"
ONLY_ENV = "RUSTWX_LOOK_ONLY"

#: The looks the renderer knows (rustwx-atlas ``manner.rs``, ``NAMES``).
LOOKS = ("next", "atlas", "relief", "radar-screen", "tv", "phone", "cells")
#: The word for the maps as they always were.
ORDINARY = "ordinary"

HELP = ("the look of every map: next (lit ground, plain titles, local time, US "
        "units), atlas, relief, radar-screen, tv, phone or cells; "
        "NAME:PRODUCT,PRODUCT draws only those products in it.  Without it, or "
        "with 'ordinary', the maps look as always")


def look(text: str) -> tuple[str, tuple[str, ...]]:
    """``NAME[:PRODUCT,...]`` as the name and the products."""

    name, _, rest = text.partition(":")
    name = name.strip().lower()
    if name not in (ORDINARY, *LOOKS):
        raise ValueError(f"there is no look {name!r}: give {', '.join(LOOKS)} or {ORDINARY}")
    # A stored variable is `var:NAME` on the command line and `var_NAME` in a file's name.
    only = tuple(p.strip().replace("var:", "var_") for p in rest.split(",") if p.strip())
    if ":" in text and not only:
        raise ValueError(f"{text!r} names no product behind the colon")
    return name, only


def _argument(text: str) -> str:
    import argparse

    try:
        look(text)
    except ValueError as problem:
        raise argparse.ArgumentTypeError(str(problem)) from None
    return text


def add_argument(parser) -> None:
    """``--look`` on a door that draws maps."""

    parser.add_argument("--look", type=_argument, default=None,
                        metavar="NAME[:PRODUCT,...]", help=HELP)


def install(args) -> None:
    """A door's ``--look`` into this process's environment, for every map it draws."""

    text = getattr(args, "look", None)
    if not text:
        return
    name, only = look(text)
    if name == ORDINARY:
        os.environ.pop(LOOK_ENV, None)
        os.environ.pop(ONLY_ENV, None)
        return
    os.environ[LOOK_ENV] = name
    os.environ[ONLY_ENV] = ",".join(only)


def active_term() -> str | None:
    """The ``--look`` value this process's renders are told, or None."""

    name = os.environ.get(LOOK_ENV, "").strip().lower()
    if name not in LOOKS:
        return None
    only = os.environ.get(ONLY_ENV, "").strip()
    return f"{name}:{only}" if only else name


def units_notice() -> str | None:
    """What ``--units metric`` does beside a look, or None.

    The looks are drawn in US units only (degrees C aloft).  Breakage it
    prevents: ``--look next --units metric`` drew the 2 m temperature in
    degrees F and said nothing.
    """

    from gpuwm import map_units

    term = active_term()
    if term is None or map_units.active_term() != "metric":
        return None
    name, only = look(term)
    rest = ("the other maps are metric" if only
            else "leave --look away for metric maps")
    return (f"the {name} look has US units only (F, inches, feet, mph; C aloft), "
            f"so --units metric does not change it; {rest}")


def renderer_notice(renderer) -> str | None:
    """A note where ``renderer`` was built before the looks, or None.

    It does not know ``RUSTWX_STYLE``.  Breakage it prevents: ``--look next``
    with the renderer of an earlier gpuwm-native drew every map ordinary and
    said nothing.  Ordinary maps need no newer renderer, so none is refused.
    """

    if active_term() is None or renderer is None:
        return None
    from pathlib import Path

    from gpuwm.rustwx import renderer_remedy

    try:
        if ONLY_ENV.encode("ascii") in Path(renderer).read_bytes():
            return None
    except OSError:
        return None                            # said by the render that cannot start it
    return f"this map renderer is older than --look, so every map is drawn as always; {renderer_remedy()}"


def unused_notice(written) -> str | None:
    """A note naming each product behind the colon that no picture was drawn of.

    ``written`` are the pictures' paths, as in
    :func:`gpuwm.colour_scales.unused_notice`.  Breakage it prevents:
    ``--look next:sbcap`` left every map ordinary and said nothing.
    """

    from pathlib import Path

    from gpuwm.render_layout import ordinary_product

    term = active_term()
    if term is None:
        return None
    pictures = [Path(path) for path in written]
    # The flat layout has the name inside the file's name, between its other
    # words; `sbcap` is not found in `sbcape` in either.
    def drawn(name: str) -> bool:
        return any(name in map(ordinary_product, path.parts) or f"_{name}_" in f"_{path.stem}_"
                   for path in pictures)

    unused = [name for name in look(term)[1] if not drawn(name)]
    if not unused:
        return None
    return ("--look names " + ", ".join(repr(name) for name in unused)
            + ", which this render drew no picture of (a product name is a "
            "folder name under the domain, e.g. 2m_temperature)")
