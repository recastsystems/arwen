"""``--tiles`` and ``--tiles-vram-gib``: one meaning at every command that takes them.

``--tiles-vram-gib GIB`` is the most card memory the tiles may use.  It becomes
``[tiles] vram_budget_bytes``, beside whatever the table already says, and it
stands alone: where nothing has named a mode it means ``mode = "on"``.

THE BREAKAGE THIS PREVENTS: each command wrote its own ``[tiles]`` table, so
the limit existed on ``gpuwm run`` for WRF inputs and nowhere else, and there it
was refused unless ``--tiles`` was typed beside it.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import NamedTuple

FLAG = "--tiles-vram-gib"

#: One help text, so that no two commands describe the option differently.
HELP = ("the most card memory the tiles may use, in GiB, with the programs and the driver's "
        "own share inside it ([tiles] vram_budget_bytes). Given without --tiles it also "
        "turns tiles on. Default: the memory the card has free")


def add_argument(parser, *, prefix: str = "") -> None:
    """``--tiles-vram-gib`` on one command's parser."""
    from gpuwm.cli_numbers import positive_float

    parser.add_argument(FLAG, type=positive_float, default=None, metavar="GIB",
                        help=prefix + HELP)


def budget_bytes(vram_gib) -> int | None:
    """``[tiles] vram_budget_bytes`` of a limit in GiB."""
    if vram_gib is None:
        return None
    value = 0.0 if isinstance(vram_gib, (bool, str)) else float(vram_gib)
    if not math.isfinite(value) or int(value * 2**30) <= 0:
        raise ValueError(f"{FLAG} must be a positive number of GiB, got {vram_gib!r}")
    return int(value * 2**30)


def effective_mode(mode, vram_gib):
    """The mode the two options ask for where no table names one: a limit alone means ``on``."""
    if budget_bytes(vram_gib) is None:
        return mode
    if mode == "off":
        raise ValueError(f"{FLAG} limits the card memory of tiles, and --tiles off runs without "
                         "them; give one of the two")
    return "on" if mode is None else mode


def words(mode, vram_gib) -> str:
    """The two options as typed, for a message or a command line."""
    return " ".join(arguments(mode, vram_gib))


def arguments(mode, vram_gib) -> list[str]:
    """The two options for another process of this program."""
    return ([] if mode is None else ["--tiles", str(mode)]) + (
        [] if vram_gib is None else [FLAG, f"{float(vram_gib):.12g}"])


def stated_table(table, mode=None, vram_gib=None, *, domain_tables: bool = False) -> dict:
    """A raw ``[tiles]`` table with the two options applied; the rest of it stays.

    ``table`` is the file's own (None: it has none) or a bare mode.
    ``domain_tables``: a domain carries an enabled table of its own, which the
    limit then bounds without turning tiles on for the others.
    """
    from gpuwm.core.streaming import table_mode

    table = {"mode": table} if isinstance(table, str) else dict(table or {})
    effective_mode(mode, vram_gib)
    if mode is not None:
        table["mode"] = mode
    elif vram_gib is not None and table_mode(table) == "off" and not domain_tables:
        table["mode"] = "on"
    if vram_gib is not None:
        table["vram_budget_bytes"] = budget_bytes(vram_gib)
    return table


#: How ``--tiles`` of a prepared run is shown in ``--help``: its bundle binds the configuration, so the option may carry the table.
TABLE_METAVAR = "off|auto|on|JSON"


def table_text(text: str) -> dict:
    """The ``[tiles]`` table that ``--tiles`` of a prepared run says: a mode alone, or the table as a JSON object.

    THE BREAKAGE THIS PREVENTS: the refusal of a domain that does not fit names
    ``--tiles auto``, and ``gpuwm sim --tiles auto`` stopped with "Expecting value:
    line 1 column 1 (char 0)".
    """
    if text.strip() in ("off", "auto", "on"):
        return {"mode": text.strip()}
    takes = "--tiles takes off, auto, on or the [tiles] table as a JSON object, such as '{\"mode\": \"auto\"}'"
    try:
        table = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{takes}; got {text!r}") from error
    if not isinstance(table, dict):
        raise ValueError(f"{takes}; --tiles must be a JSON object, got {type(table).__name__}")
    return table


def table_argument(text: str) -> str:
    """The type of that option: the text as typed, refused by the parser where it says no table."""
    try:
        table_text(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return text


def asked_table(text, vram_gib, own=None, *, domain_tables: bool = False) -> dict | None:
    """The table the two options of a prepared run ask for; ``None`` where neither was given.

    A limit alone stands in the configuration's ``own`` table, as at every other command.
    """
    if text is not None:
        table = table_text(text)
        return table if vram_gib is None else stated_table(table, table.get("mode"), vram_gib)
    return None if vram_gib is None else stated_table(own, None, vram_gib, domain_tables=domain_tables)


def domains_have_tables(rows) -> bool:
    """Whether a raw ``[[domain]]`` row carries an enabled ``tiles`` table."""
    from gpuwm.core.streaming import table_mode

    return any(isinstance(row, dict) and isinstance(row.get("tiles"), dict)
               and table_mode(row["tiles"]) != "off" for row in rows or ())


class TilesUse(NamedTuple):
    """The memory a run in tiles was planned at: what its start line says and what its pool may not take."""

    card_bytes: int
    system_bytes: int
    limit_bytes: int | None = None
    #: What of ``card_bytes`` the memory pool never holds: the driver's context, the kernels' own stack where the
    #: plan prices it, and the residual allowance.  0 where the plan is a measured fit, which does not divide them.
    outside_pool_bytes: int = 0
    cards: int = 1
    #: What of ``system_bytes`` its files are written from while the forecast goes on, taken only while that much is
    #: free, and whether checkpoints are among them.
    file_copy_bytes: int = 0
    checkpoints: bool = False

    @classmethod
    def of(cls, cfg, options, decision, *, machine=None, estimate=None, source=None):
        """One domain's, from the price its tiles were admitted on; ``None`` where it does not run in tiles."""
        if decision is None or not decision.stream or decision.road != "tiles":
            return None
        from gpuwm.core.streaming import lone_tiles_price

        price = lone_tiles_price(cfg, options, decision, machine=machine, resident_estimate=estimate, source=source)
        terms = dict(price.terms)
        # The plan's own figures and no other estimate: a pool held tighter than the plan could not hold its tiles.
        # A main domain's price names what stands beside the pool row by row (root_tile_price.card_terms).
        outside = (int(terms.get("outside_pool_bytes") or 0)
                   if not {"fixed/unmodelled_bytes", "fixed/kernel_code_bytes"} & set(terms) else
                   sum(int(terms.get("fixed/" + name) or 0) for name in
                       ("cuda_context_bytes", "local_memory_bytes", "unmodelled_bytes", "kernel_code_bytes",
                        "cumulus_heap_bytes", "cumulus_stack_bytes")))
        # A store on the card is in the card's price; the computer then holds the boundary times alone.
        system = price.boundary_table_bytes if decision.store == "device" else price.expected_host_bytes
        copies = 0 if decision.store == "device" else price.file_copy_bytes
        host = (getattr(decision, "detail", None) or {}).get("cards_host")
        if host:
            # The shared ring was priced in worker order, with the live
            # boundary series and only the file copies there is room for.
            copies = host["file_copy_bytes"]
            system = host["total_host_bytes"] + copies
        return cls(price.peak_vram_bytes, int(system), options.vram_budget_bytes, outside,
                   max(1, len(decision.cards)), copies, price.checkpoint_copy_bytes > 0)

    @classmethod
    def of_tree(cls, options, tree):
        """A whole nested run's; ``None`` where its walk priced nothing."""
        if tree is None or not tree.priced:
            return None
        return cls(tree.process_overhead_bytes + tree.vram_spent_bytes + tree.radiation_transient_bytes,
                   tree.host_spent_bytes, None if options is None else options.vram_budget_bytes)

    def words(self) -> str:
        """``, with up to 9.40 GiB of card memory (limit 10.00 GiB) and 8.18 GiB of system memory``."""
        gib = 2**30
        limit = "" if self.limit_bytes is None else f" (limit {self.limit_bytes / gib:.2f} GiB)"
        each = " on each card" if self.cards > 1 else ""
        return (f", with up to {self.card_bytes / gib:.2f} GiB of card memory{each}{limit} and "
                f"{self.system_bytes / gib:.2f} GiB of system memory" + (
                    "" if not self.file_copy_bytes else
                    f" ({self.file_copy_bytes / gib:.2f} GiB of it to write history files"
                    f"{' and checkpoints' if self.checkpoints else ''}, only if it is free)"))
