# SPDX-License-Identifier: Apache-2.0
"""``gpuwm nests``: many fine nests from one parent run at the same time, one per card.

``gpuwm downscale`` makes ONE nest from a parent run's saved files. A day with
eight tornadic storms asks for eight, and a machine with eight cards can run
them side by side instead of one after another. This package is only the
planning and the running of those calls; the forecast of each nest is an
ordinary ``gpuwm downscale``, typed out in ``nests.json``, and its files are
those of the same call made by hand.

* :mod:`gpuwm.nests.storms`: which storms, from the fields the parent wrote;
* :mod:`gpuwm.nests.request`: the list of nests (from storms, points or a
  file) as ``gpuwm downscale`` calls;
* :mod:`gpuwm.nests.schedule`: who runs next and on which card. No card is
  touched there, so all of it is tested without one;
* :mod:`gpuwm.nests.machine`: cards, processor halves and free memory;
* :mod:`gpuwm.nests.run`: the processes, their logs, stops and carry-on;
* :mod:`gpuwm.nests.status`: one status file and its table;
* :mod:`gpuwm.nests.cli`: ``gpuwm nests run | status | stop``.
"""
