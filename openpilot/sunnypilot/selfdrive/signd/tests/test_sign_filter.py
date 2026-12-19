"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math

from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.selfdrive.signd.sign_filter import Detection, FilterParams, SignFilter

DT = 0.2


def approaching(value, n, start_t=0., confidence=0.9, start_size=0.02, growth=1.15, school=0.):
  """n detections of one sign growing in the frame, as when driving towards it"""
  out = []
  size = start_size
  for i in range(n):
    out.append((start_t + i * DT, [Detection(value, confidence, (0.7, 0.4, size, size * 1.2), school)]))
    size *= growth
  return out


def run(f, seq, v_ego=25., yaw_rate=0., road=''):
  state = None
  for t, dets in seq:
    state = f.update(t, dets, v_ego, yaw_rate, road)
  return state


def drive(f, seconds, start_t, v_ego=30., yaw_rate=0., road=''):
  """No signs in view for this long at 20 Hz; returns the time at the end"""
  t = start_t
  for _ in range(round(seconds * 20)):
    t += 0.05
    f.update(t, [], v_ego, yaw_rate, road)
  return t


class TestSignFilter(OpenpilotTestCase):
  def test_accepts_after_min_hits(self):
    f = SignFilter()
    n = f.params.min_hits
    seq = approaching(80, n)
    assert run(f, seq[:n - 1]).speed_limit == 0
    assert run(f, seq[n - 1:]).speed_limit == 80

  def test_low_confidence_ignored(self):
    f = SignFilter()
    assert run(f, approaching(80, 10, confidence=0.3)).speed_limit == 0

  def test_single_misread_does_not_win(self):
    f = SignFilter()
    seq = approaching(60, 5)
    seq[2] = (seq[2][0], [Detection(80, 0.9, seq[2][1][0].box)])
    assert run(f, seq).speed_limit == 60

  def test_hits_must_be_within_window(self):
    f = SignFilter(FilterParams(window=1.0))
    seq = [(i * 1.1, dets) for i, (_, dets) in enumerate(approaching(50, 3))]  # hits 1.1 s apart, never 2 within 1 s
    assert run(f, seq).speed_limit == 0

  def test_receding_sign_rejected(self):
    f = SignFilter()
    assert run(f, approaching(100, 5, start_size=0.1, growth=0.8)).speed_limit == 0

  def test_sign_leaving_over_the_top_accepted(self):
    # Southwood Dr, 2026-11-07: read twice as it left the top of the frame. Cut off by the edge, its box got shorter
    # (area shrank) while it kept getting wider: still being approached
    f = SignFilter()
    seq = [(0., [Detection(40, 0.75, (0.652, 0.007, 0.041, 0.093))]), (0.15, [Detection(40, 0.74, (0.660, 0.0, 0.045, 0.080))])]
    assert run(f, seq).speed_limit == 40

  def test_sign_leaving_over_the_top_and_shrinking_rejected(self):
    f = SignFilter()
    seq = [(0., [Detection(40, 0.9, (0.65, 0.0, 0.045, 0.08))]), (0.15, [Detection(40, 0.9, (0.66, 0.0, 0.040, 0.06))])]
    assert run(f, seq).speed_limit == 0

  def test_sign_read_while_stopped_accepted(self):
    # stopped at an intersection beside the sign: it doesn't grow, but it's the limit (a stationary licence plate looks the
    # same to the filter, so rejecting plates is the classifier's job)
    f = SignFilter()
    seq = [(i * DT, [Detection(80, 0.9, (0.75, 0.2, 0.036, 0.066))]) for i in range(3)]
    assert run(f, seq, v_ego=0.).speed_limit == 80

  def test_end_of_zone_clears_limit(self):
    f = SignFilter()
    run(f, approaching(40, 3))
    # "40 AREA ENDS" sign: the classifier reports end of zone as value 0
    state = run(f, approaching(0, 3, start_t=30.))
    assert state.speed_limit == 0

  def test_single_end_misread_keeps_limit(self):
    f = SignFilter()
    run(f, approaching(40, 3))
    assert run(f, [(30., [Detection(0, 0.9, (0.7, 0.4, 0.05, 0.06))])]).speed_limit == 40

  def test_new_sign_replaces_old(self):
    f = SignFilter()
    run(f, approaching(100, 3))
    state = run(f, approaching(70, 3, start_t=30.))
    assert state.speed_limit == 70

  def test_holds_between_signs(self):
    f = SignFilter()
    run(f, approaching(90, 3))
    state = run(f, [(1. + i * DT, []) for i in range(100)], v_ego=25.)
    assert state.speed_limit == 90

  def test_reset_after_distance(self):
    f = SignFilter(FilterParams(max_hold_distance=1000.))
    run(f, approaching(90, 3))
    state = run(f, [(1. + i, []) for i in range(60)], v_ego=25.)  # 1500 m
    assert state.speed_limit == 0

  def test_reset_after_time(self):
    f = SignFilter(FilterParams(max_hold_time=60.))
    run(f, approaching(40, 3))
    state = run(f, [(1. + i, []) for i in range(70)], v_ego=0.)
    assert state.speed_limit == 0

  def test_reset_after_turn(self):
    f = SignFilter()
    run(f, approaching(50, 3))
    yaw_rate = math.radians(90.) / 4.  # 90 deg turn over 4 s
    state = run(f, [(1. + i * DT, []) for i in range(25)], v_ego=8., yaw_rate=yaw_rate)
    assert state.speed_limit == 0

  def test_road_hold_outlasts_old_caps(self):
    # Highway 416, 2026-11-08: signs 8+ km apart, limit dropped every 5 km
    f = SignFilter()
    assert run(f, approaching(110, 3), road='Highway 416').speed_limit == 110
    t = drive(f, 500., 1., road='Highway 416')  # 15 km, over 8 minutes
    assert f.state.speed_limit == 110
    drive(f, 200., t, road='Highway 416')  # 21 km: capped
    assert f.state.speed_limit == 0

  def test_time_limit_only_without_road_name(self):
    f = SignFilter()
    run(f, approaching(60, 3), road='Merivale Road')
    drive(f, 900., 1., v_ego=0.1, road='Merivale Road')  # a long jam
    assert f.state.speed_limit == 60

  def test_road_change_clears_limit(self):
    # Robertson Road -> Baseline Road, 2026-11-08: straight on, so no turn; 80 was held for 216 s into a 70 zone
    f = SignFilter()
    run(f, approaching(80, 3), road='Robertson Road')
    t = drive(f, 15., 1., road='Robertson Road')
    assert f.state.speed_limit == 80
    t = drive(f, 2., t, road='Baseline Road')  # 60 m on it: could be map matching at an intersection
    assert f.state.speed_limit == 80
    drive(f, 2., t, road='Baseline Road')
    assert f.state.speed_limit == 0

  def test_brief_other_road_name_keeps_limit(self):
    f = SignFilter()
    run(f, approaching(60, 3), road='Old Richmond Road')
    t = drive(f, 15., 1., road='Old Richmond Road')
    t = drive(f, 2., t, road='West Hunt Club Road')
    t = drive(f, 10., t, road='Old Richmond Road')
    drive(f, 2., t, road='West Hunt Club Road')
    assert f.state.speed_limit == 60

  def test_empty_road_name_keeps_limit(self):
    f = SignFilter()
    run(f, approaching(80, 3), road='Robertson Road')
    drive(f, 60., 1., road='')
    assert f.state.speed_limit == 80

  def test_stopped_on_cross_street_name_keeps_limit(self):
    f = SignFilter()
    run(f, approaching(60, 3), road='Merivale Road')
    t = drive(f, 15., 1., road='Merivale Road')
    drive(f, 60., t, v_ego=0., road='Clyde Avenue')  # no distance on it
    assert f.state.speed_limit == 60

  def test_sign_just_before_name_change_belongs_to_new_road(self):
    f = SignFilter()
    run(f, approaching(40, 3), road='Baseline Road')
    t = drive(f, 2., 1., v_ego=10., road='Baseline Road')
    drive(f, 15., t, v_ego=10., road='Southwood Drive')
    assert f.state.speed_limit == 40

  def test_bend_on_same_road_keeps_limit(self):
    # a corner on Greenview Avenue, 2026-11-08. Road logic only: approaching()'s boxes don't place the sign where a
    # real one would stand on the bend, so the sign check is off
    f = SignFilter(FilterParams(check_at_sign=False))
    run(f, approaching(40, 3), road='Greenview Avenue')
    drive(f, 5., 1., v_ego=8., yaw_rate=math.radians(25.), road='Greenview Avenue')
    assert f.state.speed_limit == 40

  def test_turn_onto_new_road_clears_at_once(self):
    f = SignFilter()
    run(f, approaching(60, 3), road='Baseline Road')
    t = drive(f, 15., 1., road='Baseline Road')
    t = drive(f, 4., t, v_ego=6., yaw_rate=math.radians(25.), road='Baseline Road')  # 100 degrees, name not updated yet
    assert f.state.speed_limit == 60
    drive(f, 0.2, t, v_ego=6., yaw_rate=math.radians(25.), road='Southwood Drive')
    assert f.state.speed_limit == 0

  def test_no_reaccept_without_a_new_reading(self):
    # Greenbank Road -> Craig Henry Drive, 2026-11-27: stopped at the light re-reading the Greenbank 50 (map: 60). Turning
    # left, the map's limit changed to 50 and an old reading still in the window re-accepted the 50 mid-turn, restarting
    # the turn tracking: the 50 then stayed on Craig Henry. No new reading, no accept.
    f = SignFilter()
    for t in (0., 0.5, 1.0):
      f.update(t, [Detection(50, 0.9, (0.7, 0.2, 0.03, 0.04))], 0., 0., 'Greenbank Road', 60.)
    assert f.state.speed_limit == 50
    t = 1.0
    for t in (1.4, 1.8):  # two more readings while stopped, then the turn starts
      f.update(t, [Detection(50, 0.9, (0.7, 0.2, 0.03, 0.04))], 0., 0., 'Greenbank Road', 60.)
    accepted_at = t - f.state.time_since_accept
    for _ in range(40):  # 2 s of turning, the map now says 50: no reading, so no re-accept
      t += 0.05
      f.update(t, [], 4., math.radians(30.), 'Greenbank Road', 50.)
    assert t - f.state.time_since_accept == accepted_at
    for _ in range(20):  # the turn continues and the name catches up: the 50 goes
      t += 0.05
      f.update(t, [], 6., math.radians(30.), 'Craig Henry Drive', 0.)
    assert f.state.speed_limit == 0

  def test_lane_change_does_not_reset(self):
    f = SignFilter()
    run(f, approaching(110, 3))
    left = [(1. + i * DT, []) for i in range(10)]
    right = [(3. + i * DT, []) for i in range(10)]
    run(f, left, yaw_rate=math.radians(5.))
    state = run(f, right, yaw_rate=-math.radians(5.))
    assert state.speed_limit == 110


class TestSchoolZone(OpenpilotTestCase):
  def test_school_sign_sets_plate(self):
    f = SignFilter()
    state = run(f, approaching(40, 4, school=0.9))
    assert state.speed_limit == 40 and state.school_zone

  def test_plain_sign_no_plate(self):
    state = run(SignFilter(), approaching(40, 4, school=0.1))
    assert state.speed_limit == 40 and not state.school_zone

  def test_single_school_reading_not_enough(self):
    seq = approaching(40, 4, school=0.1)
    seq[1] = (seq[1][0], [Detection(40, 0.9, seq[1][1][0].box, 0.95)])
    assert not run(SignFilter(), seq).school_zone

  def test_less_confident_school_readings_count(self):
    # far first sightings: the value is read with low confidence but the pentagon is clear
    f = SignFilter()
    seq = [(t, [Detection(40, 0.4, d[0].box, 0.9)]) for t, d in approaching(40, 2)] + approaching(40, 2, start_t=0.4, school=0.1)
    state = run(f, seq)
    assert state.speed_limit == 40 and state.school_zone

  def test_plate_needs_matching_value(self):
    # school readings of another value (a different sign in view) don't put the plate on the held limit
    f = SignFilter()
    run(f, approaching(60, 4))
    t = drive(f, 2., 1.)
    state = run(f, [(t + i * DT, [Detection(40, 0.3, (0.7, 0.4, 0.02, 0.024), 0.9)]) for i in range(3)])
    assert state.speed_limit == 60 and not state.school_zone

  def test_new_limit_clears_plate(self):
    f = SignFilter()
    run(f, approaching(40, 4, school=0.9))
    t = drive(f, 5., 1., v_ego=10.)
    state = run(f, approaching(60, 4, start_t=t))
    assert state.speed_limit == 60 and not state.school_zone

  def test_same_limit_keeps_plate(self):
    # the same sign read again up close, where the pentagon has left the crop
    f = SignFilter()
    run(f, approaching(40, 4, school=0.9))
    t = drive(f, 3., 1., v_ego=10.)
    state = run(f, approaching(40, 4, start_t=t, school=0.1))
    assert state.speed_limit == 40 and state.school_zone

  def test_plate_drops_after_distance(self):
    f = SignFilter()
    run(f, approaching(40, 4, school=0.9))
    t = drive(f, 44., 1., v_ego=11.)  # 484 m
    assert f.state.school_zone
    drive(f, 2., t, v_ego=11.)  # 506 m
    assert f.state.speed_limit == 40 and not f.state.school_zone

  def test_another_school_sign_restarts_distance(self):
    f = SignFilter()
    run(f, approaching(40, 4, school=0.9))
    t = drive(f, 40., 1., v_ego=11.)
    run(f, approaching(40, 4, start_t=t, school=0.9))
    drive(f, 20., t + 1., v_ego=11.)  # 220 m past the second sign
    assert f.state.school_zone

  def test_reset_clears_plate(self):
    f = SignFilter()
    run(f, approaching(40, 4, school=0.9), road='Greenbank Road')
    t = drive(f, 10., 1., road='Greenbank Road')  # past the grace distance, so the next name is a new road
    drive(f, 10., t, road='Baseline Road')
    assert f.state.speed_limit == 0 and not f.state.school_zone


class TestPlausibility(OpenpilotTestCase):
  def test_metric_rejects_values_not_multiple_of_ten(self):
    f = SignFilter()
    assert run(f, approaching(15, 4)).speed_limit == 0
    assert run(f, approaching(45, 4, start_t=10.)).speed_limit == 0
    assert run(f, approaching(40, 3, start_t=20.)).speed_limit == 40

  def test_mph_allows_fives(self):
    f = SignFilter(is_metric=False)
    assert run(f, approaching(35, 3)).speed_limit == 35

  def test_road_number_marker_rejected(self):
    f = SignFilter(is_metric=False)
    assert run(f, approaching(15, 4), road='County Road 15').speed_limit == 0
    assert run(f, approaching(25, 3, start_t=10.), road='County Road 15').speed_limit == 25

  def test_road_number_not_substring(self):
    f = SignFilter()
    assert run(f, approaching(40, 3), road='Highway 416').speed_limit == 40

  def test_end_of_zone_always_plausible(self):
    f = SignFilter()
    run(f, approaching(40, 3), road='County Road 0')
    assert run(f, approaching(0, 3, start_t=30.), road='County Road 0').speed_limit == 0

  def test_map_disagreement_needs_more_reads(self):
    f = SignFilter(FilterParams(min_hits_map_disagree=3))
    seq = approaching(40, 2)
    state = None
    for t, dets in seq:
      state = f.update(t, dets, 25., 0., 'Baseline Road', map_limit=60.)
    assert state.speed_limit == 0
    t, dets = approaching(40, 3)[2]
    assert f.update(t, dets, 25., 0., 'Baseline Road', map_limit=60.).speed_limit == 40

  def test_map_agreement_keeps_min_hits(self):
    f = SignFilter(FilterParams(min_hits_map_disagree=3))
    state = None
    for t, dets in approaching(60, 2):
      state = f.update(t, dets, 25., 0., 'Baseline Road', map_limit=60.)
    assert state.speed_limit == 60


class TestOffRoadAndMapAgree(OpenpilotTestCase):
  def test_turn_into_parking_lot_clears_limit(self):
    f = SignFilter()
    run(f, approaching(60, 3), road='Greenbank Road')
    t = drive(f, 5., 1., v_ego=15., road='Greenbank Road')
    # right turn into a lot: ~90 deg over 3 s, then no road name
    t = drive(f, 3., t, v_ego=5., yaw_rate=-math.radians(30), road='')
    t = drive(f, 3., t, v_ego=5., road='')
    assert f.state.speed_limit == 0

  def test_name_dropout_without_turn_keeps_limit(self):
    f = SignFilter()
    run(f, approaching(60, 3), road='Greenbank Road')
    t = drive(f, 10., 1., v_ego=15., road='')
    drive(f, 2., t, v_ego=15., road='Greenbank Road')
    assert f.state.speed_limit == 60

  def test_short_dropout_while_turning_keeps_limit(self):
    f = SignFilter(FilterParams(check_at_sign=False))  # road logic only (see test_bend_on_same_road_keeps_limit)
    run(f, approaching(60, 3), road='Greenbank Road')
    t = drive(f, 1., 1., v_ego=5., yaw_rate=-math.radians(45), road='')  # 5 m without a name
    t = drive(f, 1., t, v_ego=5., yaw_rate=-math.radians(45), road='Greenbank Road')
    assert f.state.speed_limit == 60

  def test_single_read_matching_map_accepted(self):
    f = SignFilter()
    t, dets = approaching(80, 1)[0]
    assert f.update(t, dets, 20., 0., 'Woodroffe Avenue', map_limit=80.).speed_limit == 80

  def test_single_read_against_map_not_accepted(self):
    f = SignFilter()
    t, dets = approaching(40, 1)[0]
    assert f.update(t, dets, 20., 0., 'Woodroffe Avenue', map_limit=80.).speed_limit == 0

  def test_single_read_without_map_not_accepted(self):
    f = SignFilter()
    t, dets = approaching(40, 1)[0]
    assert f.update(t, dets, 20., 0., 'Southwood Drive').speed_limit == 0


def sign_at(value, fwd, left, confidence=0.9):
  """A detection of a MAXIMUM sign standing fwd m ahead and left m to the left of the camera (Detection.position()'s
  inverse)"""
  from openpilot.sunnypilot.selfdrive.signd.sign_filter import PANEL_H, PANEL_W, ROAD_FOCAL_X, ROAD_FOCAL_Y
  z = math.hypot(fwd, left)
  w, h = ROAD_FOCAL_X * PANEL_W / z, ROAD_FOCAL_Y * PANEL_H / z
  return Detection(value, confidence, (0.5 + ROAD_FOCAL_X * -left / fwd - w / 2, 0.35, w, h))


def pass_sign(f, value, start_t, left, v=15., yaw_rate=0., road='Robertson Road', start_fwd=60.):
  """Read a sign start_fwd ahead and left m to the side three times (0.5 s apart) while driving straight at v, then
  drive on for 8 s (past the sign) with yaw_rate; returns the time at the end"""
  t = start_t
  for k in range(3):
    f.update(t, [sign_at(value, start_fwd - v * 0.5 * k, left)], v, 0., road)
    for _ in range(9):
      t += 0.05
      f.update(t, [], v, 0., road)
    t += 0.05
  return drive(f, 8., t, v_ego=v, yaw_rate=yaw_rate, road=road)


class TestCheckAtSign:
  def setup_method(self):
    self.f = SignFilter()
    self.t = pass_sign(self.f, 60, 0., left=-4.)
    assert self.f.state.speed_limit == 60

  def test_position_round_trip(self):
    fwd, left = sign_at(40, 60., -13.).position()
    assert abs(fwd - 60.) < 0.01 and abs(left + 13.) < 0.01

  def test_sign_beside_the_road_is_kept(self):
    pass_sign(self.f, 40, self.t, left=-6.)
    assert self.f.state.speed_limit == 40

  def test_side_street_sign_is_undone_when_passed(self):
    t = self.t
    self.f.update(t, [sign_at(40, 60., -15.)], 15., 0., 'Robertson Road')
    self.f.update(t + 0.5, [sign_at(40, 52.5, -15.)], 15., 0., 'Robertson Road')
    assert self.f.state.speed_limit == 40  # shown at once, as before
    drive(self.f, 8., t + 0.5, v_ego=15., road='Robertson Road')
    assert self.f.state.speed_limit == 60

  def test_side_street_sign_read_many_times_is_undone(self):
    # 4 readings: accepted after 2, accepted again (same value) after 4; the check must still restore 60, not 40
    t = self.t
    for k in range(4):
      self.f.update(t + 0.25 * k, [sign_at(40, 60. - 3.75 * k, -15.)], 15., 0., 'Robertson Road')
    assert self.f.state.speed_limit == 40
    drive(self.f, 8., t + 0.75, v_ego=15., road='Robertson Road')
    assert self.f.state.speed_limit == 60

  def test_sign_turned_away_from_is_undone(self):
    # read 70 m ahead beside the road, but the car turns left (90 deg over 4 s) before reaching it
    f, t = self.f, self.t
    f.update(t, [sign_at(40, 70., -5.)], 15., 0., 'Robertson Road')
    f.update(t + 0.5, [sign_at(40, 62.5, -5.)], 15., 0., 'Robertson Road')
    assert f.state.speed_limit == 40
    drive(f, 4., t + 0.5, v_ego=15., yaw_rate=math.radians(22.5), road='Robertson Road')
    drive(f, 6., t + 4.5, v_ego=15., road='Robertson Road')
    assert f.state.speed_limit == 60

  def test_can_be_turned_off(self):
    f = SignFilter(FilterParams(check_at_sign=False))
    t = pass_sign(f, 60, 0., left=-4.)
    pass_sign(f, 40, t, left=-15.)
    assert f.state.speed_limit == 40


HWY = 'Highway 417'


def accept(f, value, start_t, map_limit, road=HWY, v_ego=30.):
  """read a sign while driving on a road with this map limit; returns the time after it"""
  t = start_t
  for t, dets in approaching(value, 3, start_t=start_t):
    f.update(t, dets, v_ego, 0., road, map_limit)
  return t


def cruise(f, metres, t, map_limit, v_ego=30., road=HWY, work_zone=False):
  """no signs in view for this many metres at 20 Hz; returns the time at the end"""
  for _ in range(round(metres / v_ego * 20)):
    t += 0.05
    f.update(t, [], v_ego, 0., road, map_limit, work_zone)
  return t


class TestLowLimitHold(OpenpilotTestCase):
  def setup_method(self):
    self.f = SignFilter(FilterParams(check_at_sign=False))

  def test_low_limit_on_fast_road_dropped_after_distance(self):
    f = self.f
    t = accept(f, 80, 0., map_limit=110.)
    t = cruise(f, 2900., t, map_limit=110.)
    assert f.state.speed_limit == 80 and not f.state.hold_released
    t = cruise(f, 200., t, map_limit=110.)
    assert f.state.speed_limit == 0 and f.state.hold_released
    cruise(f, 31. * 30., t, map_limit=110.)  # the flag is a short notice, not a state
    assert not f.state.hold_released

  def test_reading_the_limit_again_restarts_distance(self):
    f = self.f
    t = accept(f, 80, 0., map_limit=110.)
    t = cruise(f, 2000., t, map_limit=110.)
    t = accept(f, 80, t, map_limit=110.)  # work zone limits are posted again every few km
    cruise(f, 2000., t, map_limit=110.)
    assert f.state.speed_limit == 80

  def test_single_reading_restarts_distance(self):
    f = self.f
    t = accept(f, 80, 0., map_limit=110.)
    t = cruise(f, 2000., t, map_limit=110.)
    t, dets = approaching(80, 1, start_t=t + 0.05)[0]
    f.update(t, dets, 30., 0., HWY, 110.)
    assert f.state.distance_low_hold == 0.
    cruise(f, 2000., t, map_limit=110.)
    assert f.state.speed_limit == 80

  def test_road_work_signs_keep_the_limit(self):
    f = self.f
    t = accept(f, 80, 0., map_limit=110.)
    t = cruise(f, 5000., t, map_limit=110., work_zone=True)
    assert f.state.speed_limit == 80
    cruise(f, 3100., t, map_limit=110.)
    assert f.state.speed_limit == 0 and f.state.hold_released

  def test_slower_road_keeps_the_limit(self):
    f = self.f
    t = accept(f, 60, 0., map_limit=80., v_ego=20.)
    cruise(f, 5000., t, map_limit=80., v_ego=20.)
    assert f.state.speed_limit == 60

  def test_limit_near_the_map_limit_kept(self):
    f = self.f
    t = accept(f, 90, 0., map_limit=100.)
    cruise(f, 5000., t, map_limit=100.)
    assert f.state.speed_limit == 90

  def test_higher_limit_than_map_kept(self):
    f = self.f
    t = accept(f, 110, 0., map_limit=100.)
    cruise(f, 5000., t, map_limit=100.)
    assert f.state.speed_limit == 110

  def test_missing_map_limit_pauses_distance(self):
    f = self.f
    t = accept(f, 80, 0., map_limit=110.)
    t = cruise(f, 2000., t, map_limit=110.)
    t = cruise(f, 2000., t, map_limit=0.)
    assert f.state.speed_limit == 80
    cruise(f, 1100., t, map_limit=110.)
    assert f.state.speed_limit == 0

  def test_new_limit_clears_the_flag(self):
    f = self.f
    t = accept(f, 80, 0., map_limit=110.)
    t = cruise(f, 3100., t, map_limit=110.)
    assert f.state.hold_released
    accept(f, 100, t + 1., map_limit=110.)
    assert f.state.speed_limit == 100 and not f.state.hold_released

  def test_can_be_turned_off(self):
    f = SignFilter(FilterParams(check_at_sign=False, low_hold_distance=0.))
    t = accept(f, 80, 0., map_limit=110.)
    cruise(f, 5000., t, map_limit=110.)
    assert f.state.speed_limit == 80

  def test_limit_the_map_agreed_with_goes_sooner(self):
    # a 60 zone the map knows; its end sign (110) was missed, then the map's limit goes up
    f = self.f
    t = accept(f, 60, 0., map_limit=60., v_ego=20.)
    t = cruise(f, 1500., t, map_limit=60., v_ego=20.)
    t = cruise(f, 900., t, map_limit=110.)
    assert f.state.speed_limit == 60
    cruise(f, 200., t, map_limit=110.)
    assert f.state.speed_limit == 0 and f.state.hold_released

  def test_map_agreement_forgotten_with_the_limit(self):
    # a work zone 80 after a known 60 zone holds the full distance
    f = self.f
    t = accept(f, 60, 0., map_limit=60., v_ego=20.)
    t = accept(f, 80, t + 5., map_limit=110.)
    t = cruise(f, 2000., t, map_limit=110.)
    assert f.state.speed_limit == 80
    cruise(f, 1200., t, map_limit=110.)
    assert f.state.speed_limit == 0

  def test_end_sign_cut_off_while_passing(self):
    def passing(after, value=40, held=True, map_limit=40., **kw):
      f = SignFilter(FilterParams(check_at_sign=False, **kw))
      if held:
        for t, dets in approaching(40, 3, start_t=-60.):
          f.update(t, dets, 14., map_limit=map_limit, road='Southwood Drive')
        assert f.state.speed_limit == 40
      for t, dets in approaching(0, 5):
        f.update(t, dets, 14., map_limit=map_limit, road='Southwood Drive')
      assert f.state.speed_limit == 0
      for i in range(2):
        f.update(4 * DT + after + i * 0.1, [Detection(value, 0.9, (0.8, 0.1, 0.05, 0.06 + 0.01 * i))], 14.,
                 map_limit=map_limit, road='Southwood Drive')
      return f.state.speed_limit
    assert passing(0.3) == 0  # the same sign, ENDS tab out of the frame
    assert passing(0.3, held=False) == 0  # the limit that ended was never read: the map knows it
    assert passing(0.3, end_window=0.) == 40
    assert passing(5.) == 40  # another sign
    assert passing(0.3, value=50) == 50  # the next limit, posted with the end of the last

  def test_limit_far_below_the_map_ignored(self):
    def read(value, map_limit, **kw):
      f = SignFilter(FilterParams(check_at_sign=False, **kw))
      for t, dets in approaching(value, 5):
        f.update(t, dets, 25., map_limit=map_limit, road='Highway 15')
      return f.state.speed_limit
    assert read(10, 80.) == 0  # a private entrance beside the road
    assert read(10, 80., min_map_ratio=0.) == 10
    assert read(10, 0.) == 10  # no map limit to compare with
    assert read(40, 80.) == 40  # school and work zones
    assert read(20, 50.) == 20
    assert read(30, 100.) == 30  # construction
    assert read(60, 110.) == 60

  def test_mph(self):
    f = SignFilter(FilterParams(check_at_sign=False), is_metric=False)
    t = accept(f, 45, 0., map_limit=65., road='Interstate 87')
    t = cruise(f, 2900., t, map_limit=65., road='Interstate 87')
    assert f.state.speed_limit == 45
    cruise(f, 200., t, map_limit=65., road='Interstate 87')
    assert f.state.speed_limit == 0 and f.state.hold_released


def side_sign(value, t, u, size=0.06, confidence=0.9):
  """a detection whose box centre is u frame widths right of the image centre"""
  return t, [Detection(value, confidence, (0.5 + u - size / 2, 0.3, size, size * 1.2))]


class TestMotionBlur(OpenpilotTestCase):
  # a dusk 60 passed at 18 m/s: read 60 while ahead, then 80 in the last half second as it sweeps out to the side
  def setup_method(self):
    self.f = SignFilter(FilterParams(check_at_sign=False))
    for t, dets in approaching(60, 4):
      self.f.update(t, dets, 18., 0., 'Old Richmond Road')
    assert self.f.state.speed_limit == 60
    self.t = 0.8

  def feed(self, f, value, t0, u):
    for k in range(3):
      t, dets = side_sign(value, t0 + 0.2 * k, u + 0.04 * k)
      f.update(t, dets, 18., 0., 'Old Richmond Road')

  def test_blurred_flip_of_the_same_sign_ignored(self):
    self.feed(self.f, 80, self.t, u=0.22)  # |u| * v = 4+
    assert self.f.state.speed_limit == 60

  def test_sharp_reading_of_another_value_accepted(self):
    self.feed(self.f, 80, self.t, u=0.05)  # near the image centre: no smear
    assert self.f.state.speed_limit == 80

  def test_another_sign_later_accepted_even_at_the_side(self):
    t = drive(self.f, 10., self.t, v_ego=18., road='Old Richmond Road')  # held limit not read for 10 s
    self.feed(self.f, 80, t, u=0.22)
    assert self.f.state.speed_limit == 80

  def test_can_be_turned_off(self):
    f = SignFilter(FilterParams(check_at_sign=False, max_sweep=0.))
    for t, dets in approaching(60, 4):
      f.update(t, dets, 18., 0., 'Old Richmond Road')
    self.feed(f, 80, 0.8, u=0.22)
    assert f.state.speed_limit == 80
