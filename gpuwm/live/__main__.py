"""``python -m gpuwm.live``: the engine's end of the live link, a recording, or a few minutes of weather to look at."""
from __future__ import annotations

import argparse
import sys
import time

from gpuwm.live import Frames, Session, Weather, flat, hills, kinds, presets


def _numbers(session, frame) -> str:
    c, line = session.clock, ""
    if frame is not None:
        most = lambda name: float(frame.value(name, "outer").max())
        line = (f"  {float(frame.value('t2').mean()):5.1f} degC  rain up to {most('rain'):5.1f} mm/h  echo {most('dbz_max'):3.0f} dBZ"
                f"  gusts {most('gust'):4.1f} m/s")
    return f"{c['utc'][:16]}  {c['rate_now']:6.1f} x real time  {c['step_ms']:5.1f} ms a step  {c['memory_mib']} MiB{line}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m gpuwm.live", description="Live weather for games and other programs.")
    p.add_argument("--link", metavar="HOST:PORT", help="connect to a game's bridge there and do what it says")
    p.add_argument("--record", metavar="FILE.wlk", help="write what the link would carry to a file")
    p.add_argument("--prepare", metavar="PRESET", help="compile the kernels of a preset (or auto) now, so that the first start is quick")
    p.add_argument("--save-dir", metavar="DIR", help="where saves go and come from")
    p.add_argument("--world", choices=("hills", "flat"), default="hills")
    p.add_argument("--weather", choices=kinds(), default="summer_storms")
    p.add_argument("--when", default="2026-07-01T12:00Z", help="UTC, sets the sun")
    p.add_argument("--preset", default="auto", help="auto or " + ", ".join(presets()))
    p.add_argument("--rate", type=float, default=24.0, help="times real time")
    p.add_argument("--card-share", type=float, default=0.6, help="how much of the card's time the model may take")
    p.add_argument("--memory-mib", type=float)
    p.add_argument("--seconds", type=float, default=120.0, help="how long, in seconds of the wall clock")
    p.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    p.add_argument("--volumes", default="cloud,precip,dbz,w")
    p.add_argument("--walk", type=float, default=0.0, metavar="M_PER_S", help="the player walks east this fast (with --record)")
    a = p.parse_args(argv)
    frames = dict(every_s=a.every, volume=[v for v in a.volumes.split(",") if v])
    if a.link:
        from gpuwm.live.link import serve
        return serve(a.link, save_dir=a.save_dir)
    if a.record:
        from gpuwm.live.link import record
        start = dict(world=dict(kind=a.world, latitude=45.0, longitude=0.0), weather=dict(kind=a.weather, when=a.when),
                     preset=a.preset, rate=a.rate, card_share=a.card_share, memory_mib=a.memory_mib, frames=frames)
        return record(a.record, start, a.seconds, save_dir=a.save_dir, player=(lambda t: (a.walk * t, 0.0)) if a.walk else None)
    session = Session(hills() if a.world == "hills" else flat(), Weather(a.weather, when=a.when), preset=a.prepare or a.preset,
                      rate=1000.0 if a.prepare else a.rate, card_share=1.0 if a.prepare else a.card_share,
                      memory_mib=a.memory_mib, frames=Frames(**frames), save_dir=a.save_dir,
                      on_state=lambda state, detail: print(state, detail, flush=True),
                      on_event=lambda event: print("event", event, flush=True))
    began = time.monotonic()
    with session:
        session.wait("running", 1800.0)
        print(session.why)
        if a.prepare:
            session.frame(wait_s=60.0)
            print(f"ready in {time.monotonic() - began:.0f} s")
            return 0
        began = time.monotonic()
        while time.monotonic() - began < a.seconds and session.state != "failed":
            time.sleep(min(5.0, a.seconds))
            print(_numbers(session, session.frame()), flush=True)
    if session.state == "failed":
        print(session.error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
