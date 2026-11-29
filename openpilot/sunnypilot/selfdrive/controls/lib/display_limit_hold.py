"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Speed limit for car displays (e.g. the VW cluster traffic sign) with a short hold: when the resolved limit drops out
(downtown the map often loses the road name for 5-15 s), the car keeps showing the last limit for up to hold_time or
hold_distance, so the sign and its work zone plate don't blink off. The onroad UI shows the last limit greyed out
instead; a car display can't show a stale limit as such, so it isn't held longer. The school zone flag isn't held: a
school limit comes from the camera, which doesn't drop out with the map, and when the camera clears it (a turn onto
another road) the school plate must go at once.
"""
from dataclasses import dataclass


@dataclass
class DisplayLimitHold:
  hold_time: float = 30.  # s
  hold_distance: float = 300.  # m

  def __post_init__(self):
    self.limit = 0.  # m/s, 0 = none
    self.school_zone = False
    self._lost_t: float | None = None
    self._lost_dist = 0.
    self._last_t: float | None = None

  def update(self, t: float, valid: bool, limit: float, school_zone: bool, v_ego: float) -> tuple[float, bool]:
    """(limit, school_zone) to show; limit 0 when there's none"""
    dt = 0. if self._last_t is None else max(0., t - self._last_t)
    self._last_t = t
    if valid and limit > 0.:
      self.limit, self.school_zone, self._lost_t, self._lost_dist = limit, school_zone, None, 0.
    elif self.limit > 0.:
      self.school_zone = False
      if self._lost_t is None:
        self._lost_t, self._lost_dist = t, 0.
      self._lost_dist += max(0., v_ego) * dt
      if t - self._lost_t > self.hold_time or self._lost_dist > self.hold_distance:
        self.limit, self.school_zone, self._lost_t = 0., False, None
    return self.limit, self.school_zone
