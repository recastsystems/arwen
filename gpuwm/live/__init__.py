"""The engine running live inside another program: a game, a simulator, a tool that wants weather now.

    from gpuwm.live import Session, World, Weather
    with Session(World(heights, 100.0), Weather("supercell")) as s:
        s.wait("running")
        s.move_to(1200.0, -300.0)
        frame = s.frame(wait_s=10)
        rain = frame.value("rain", "inner")

docs/public/LIVE.md is the guide.  :mod:`gpuwm.live.parts` holds the pieces for a program that builds its own model.
Importing this package loads neither the engine nor the card.
"""
from gpuwm.live.frames import Frame, Frames
from gpuwm.live.presets import Preset, pick_preset, presets
from gpuwm.live.session import Session, carry_on
from gpuwm.live.world import Column, Weather, World, flat, hills, kinds

__all__ = ["Column", "Frame", "Frames", "Preset", "Session", "Weather", "World", "carry_on", "flat", "hills", "kinds",
           "pick_preset", "presets"]
