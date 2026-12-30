"""CAM radiation's local frame per depth and stream pair, as the loader compiles it.

``CAM_FRAME_READINGS[(CAM_LEVELS, CAM_LONGWAVE_MODE, CAM_SHORTWAVE_MODE)]`` is
the widest per-thread local frame over every kernel of the image
``gpuwm/core/cam3_launch.py`` compiles for that depth and pair (a mode is 1
on, 2 off: ``(1, 1)`` both streams, ``(1, 2)`` longwave only, ``(2, 1)``
shortwave only), taken over both numerics modes and three compile platforms:
sm_120 at NVRTC 13.4.92 and 12.9.86, sm_89 at NVRTC 13.4.92.  Read
2026-11-29 on test host B from the cubin NVRTC emits for each target through
the production recipe (``kernels.load_module_int_defines``: the CAM_LEVELS,
CAM_LONGWAVE_MODE and CAM_SHORTWAVE_MODE defines and the unit's own options;
EIATTR_FRAME_SIZE in .nv.info, no device launch).  Strict numerics compiles
about twice the fast frame (14,096 B fast against 27,472 B strict at 49
levels, both streams, sm_120 / 13.4.92); this table keeps the wider, which is
the strict one at every depth and pair.

``CAM_FAST_FRAME_READINGS`` is the widest fast frame alone, read 2026-12-30 the
same way at every depth and pair of the table, sm_120 and sm_89 each at NVRTC
13.4.92 and 12.9.86.  A process compiles one mode (gpuwm.numerics) and its
card reserves that mode's frame for every resident thread: at 49 levels with
both streams a fast forecast on an RTX 5080 (129,024 threads) was charged
3,341 MiB for a reserve of 1,681 MiB at most.  A pair absent here is priced at
``cam3_memory.local_frame_bound`` (42,168 B at 49 levels), which is what
every CAM run was priced at before these readings.
"""

_DEPTHS = (30, 32, 34, 35, 39, 40, 44, 45, 49, 50, 54, 55, 59, 60, 64, 65, 70, 74, 79, 80, 90, 100)
_PAIR_11 = (18656, 19632, 20720, 20768, 22880, 23888, 26032, 26016, 28176, 29232, 31344, 31360, 33824,
            34832, 36944, 36928, 40416, 42544, 43392, 45744, 52320, 57936)
_PAIR_12 = (15504, 16496, 17488, 18112, 20112, 20464, 22416, 22816, 24768, 25392, 27568, 28064, 31088,
            32304, 33952, 34000, 37088, 37232, 39856, 40192, 46992, 52288)
_PAIR_21 = (16272, 17264, 18256, 18432, 20368, 21280, 23296, 23296, 25280, 26256, 28224, 28256, 31456,
            32304, 34112, 34432, 37200, 38736, 40208, 41760, 48048, 53264)

#: The same in fast numerics: the widest of sm_120 and sm_89 at both compilers.
_FAST_11 = (9968, 10528, 11056, 10928, 12032, 12736, 13840, 13616, 14688, 15520, 16656, 16608, 17808, 18304, 19440,
            19392, 21376, 22528, 22592, 24224, 27824, 30368)
_FAST_12 = (1936, 2000, 2032, 2032, 2144, 2192, 2288, 2272, 2368, 2384, 2480, 2496, 2592, 2720, 2800, 2752, 2864,
            3248, 3376, 3472, 3744, 4032)
_FAST_21 = (8816, 9360, 9856, 9728, 10816, 11440, 12480, 12304, 13360, 14096, 15184, 14960, 16640, 17136, 18224,
            18272, 20048, 20816, 20960, 21936, 25952, 28416)

CAM_FRAME_READINGS: dict[tuple[int, int, int], int] = {
    (nz, *pair): frame
    for pair, frames in (((1, 1), _PAIR_11), ((1, 2), _PAIR_12), ((2, 1), _PAIR_21))
    for nz, frame in zip(_DEPTHS, frames, strict=True)}

CAM_FAST_FRAME_READINGS: dict[tuple[int, int, int], int] = {
    (nz, *pair): frame
    for pair, frames in (((1, 1), _FAST_11), ((1, 2), _FAST_12), ((2, 1), _FAST_21))
    for nz, frame in zip(_DEPTHS, frames, strict=True)}
