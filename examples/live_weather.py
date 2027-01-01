"""Live weather around a player who walks through a mountain valley: all a program needs, without the engine's inside.

    python examples/live_weather.py [supercell | winter_snow | fair | ...]
"""
import sys
import time

import numpy as np

from gpuwm.live import Frames, Session, Weather, World


def my_ground(east0_m, north0_m, nx, ny, spacing_m):
    """The game's own ground, asked for a rectangle at a time: cell centres, row 0 in the south."""
    x, y = np.meshgrid(east0_m + np.arange(nx) * spacing_m, north0_m + np.arange(ny) * spacing_m)
    ridge = 1400.0 * np.exp(-(((np.abs(y) - 14000.0) / 6000.0) ** 2)) * (1.0 + 0.3 * np.sin(x / 9000.0))
    heights = 150.0 + ridge
    lake = (np.hypot(x - 8000.0, y) < 3000.0)
    return dict(heights=np.where(lake, 0.0, heights), land=np.where(lake, 0, np.where(heights > 900.0, 3, 1)))


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "summer_storms"
    session = Session(World(source=my_ground, latitude=46.0), Weather(kind, when="2026-07-01T12:00Z"),
                      rate=24.0, card_share=0.6, frames=Frames(every_s=1.0, volume=("cloud", "precip")),
                      on_state=lambda state, detail: print(state, detail),
                      on_event=lambda event: print("event:", event))
    with session:
        session.wait("running", timeout=1800)                 # the first start compiles the model for this card
        print(session.why)
        began, seen = time.monotonic(), 0
        while time.monotonic() - began < 60.0:
            east = 5.0 * (time.monotonic() - began)
            session.move_to(east, 0.0)
            frame = session.frame(newer_than=seen, wait_s=10.0)
            if frame is None:
                break
            seen, here = frame.seq, frame.grids["inner"]
            i, j = (round((p - c) / here["d_m"]) for p, c in ((east, here["east0_m"]), (0.0, here["north0_m"])))
            at = lambda name: frame.value(name)[j, i]
            print(f"{frame.head['utc'][11:16]} UTC  {at('t2'):5.1f} degC  wind {at('u10'):5.1f} {at('v10'):5.1f} m/s  "
                  f"rain {at('rain'):5.1f} mm/h  clouds overhead {100 * at('cloud_low'):3.0f} %  "
                  f"sky {frame.raw('cloud', 'inner3').shape} bytes  {session.clock['rate_now']:.0f} x real time")
            if seen == 20:
                session.trigger(east - 15000.0, 0.0, strength_k=3.0)       # a storm, please
    if session.state == "failed":
        print(session.error)


if __name__ == "__main__":
    main()
