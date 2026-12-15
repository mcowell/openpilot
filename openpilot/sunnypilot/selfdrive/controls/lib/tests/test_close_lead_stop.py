"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.test.longitudinal_maneuvers.maneuver import Maneuver
from openpilot.sunnypilot.selfdrive.controls.lib.close_lead_stop import close_lead_stop

CRAWL = 0.35  # m/s, the 1.2-1.5 km/h creep seen before the driver braked


def test_crawling_up_to_stopped_lead_stops():
  assert close_lead_stop(False, CRAWL, True, 4.0, 0.1, -0.15)


def test_not_while_still_far():
  assert not close_lead_stop(False, CRAWL, True, 7.0, 0.1, -0.15)


def test_not_above_crawl_speed():
  assert not close_lead_stop(False, 1.5, True, 4.0, 0.1, -0.5)


def test_not_when_lead_moving():
  assert not close_lead_stop(False, CRAWL, True, 4.0, 1.2, -0.15)


def test_not_when_planner_accelerates():
  assert not close_lead_stop(False, CRAWL, True, 4.0, 0.1, 0.2)


def test_not_without_lead():
  assert not close_lead_stop(False, CRAWL, False, 0.0, 0.0, -0.15)
  assert not close_lead_stop(True, 0.0, False, 0.0, 0.0, -0.15)


def test_holds_while_stopped_behind_lead():
  # stopped: speed 0, planner's request may be about 0; stays a stop while the lead stays put
  assert close_lead_stop(True, 0.0, True, 4.0, 0.0, 0.0)
  assert close_lead_stop(True, 0.0, True, 6.0, 0.3, 0.3)  # inside the hysteresis band


def test_lets_go_when_lead_moves_off():
  assert not close_lead_stop(True, 0.0, True, 7.0, 0.5, 0.3)
  assert not close_lead_stop(True, 0.0, True, 5.0, 1.5, 0.5)


class EngagedManeuver(Maneuver):
  def _make_messages(self, i):
    sm = super()._make_messages(i)
    sm['selfdriveState'].enabled = True  # close lead stop only works while engaged
    return sm


class TestPullAwayAfterStop(OpenpilotTestCase):
  def test_follows_lead_that_drives_off(self):
    # the planner's stop request is held by StopHold; it has to be released again, with and without close lead stop
    for enabled in (False, True):
      with self.subTest(close_lead_stop=enabled):
        Params().put_bool("CloseLeadStop", enabled, block=True)
        man = EngagedManeuver('', duration=50., initial_speed=10., lead_relevancy=True, initial_distance_lead=50.,
                              speed_lead_values=[0., 0., 10.], breakpoints=[0., 25., 35.])
        valid, out = man.evaluate()
        assert valid
        t, v_ego = out[:, 0], out[:, 3]
        assert v_ego[(t > 20.) & (t < 25.)].max() < 0.1
        assert v_ego[-1] > 8.
