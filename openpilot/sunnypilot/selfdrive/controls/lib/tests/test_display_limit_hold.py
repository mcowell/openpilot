"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.sunnypilot.selfdrive.controls.lib.display_limit_hold import DisplayLimitHold

L50 = 50 / 3.6


def run(h, t0, t1, valid, limit=L50, school=False, v=10.):
  """update at 10 Hz from t0 to t1, returns the last output"""
  out, t = None, t0
  while t < t1 - 1e-9:
    out = h.update(t, valid, limit, school, v)
    t = round(t + 0.1, 2)
  return out


class TestDisplayLimitHold:
  def test_passes_a_valid_limit_through(self):
    h = DisplayLimitHold()
    assert run(h, 0., 1., True) == (L50, False)
    assert run(h, 1., 2., True, 60 / 3.6, True) == (60 / 3.6, True)

  def test_holds_through_a_short_dropout(self):
    h = DisplayLimitHold()
    run(h, 0., 1., True)
    assert run(h, 1., 15., False, 0.) == (L50, False)  # 14 s, 140 m: a map name dropout
    assert run(h, 15., 16., True) == (L50, False)

  def test_school_plate_is_not_held(self):
    h = DisplayLimitHold()
    run(h, 0., 1., True, school=True)
    assert run(h, 1., 2., False, 0.) == (L50, False)

  def test_clears_after_hold_time(self):
    h = DisplayLimitHold()
    run(h, 0., 1., True)
    assert run(h, 1., 30., False, 0., v=2.)[0] == L50
    assert run(h, 30., 32., False, 0., v=2.) == (0., False)

  def test_clears_after_hold_distance(self):
    h = DisplayLimitHold()
    run(h, 0., 1., True)
    assert run(h, 1., 15., False, 0., v=20.)[0] == L50  # 280 m
    assert run(h, 15., 17., False, 0., v=20.) == (0., False)

  def test_nothing_to_hold(self):
    assert DisplayLimitHold().update(0., False, 0., False, 10.) == (0., False)
