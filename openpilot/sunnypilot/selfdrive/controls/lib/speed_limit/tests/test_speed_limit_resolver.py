"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import random
import time

from openpilot.common.parameterized import parameterized

from openpilot.cereal import custom
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit import LIMIT_MAX_MAP_DATA_AGE

from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_resolver import SpeedLimitResolver, ALL_SOURCES
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.common import Policy, VisionMode
from openpilot.common.test import OpenpilotTestCase

SpeedLimitSource = custom.LongitudinalPlanSP.SpeedLimit.Source


def create_mock(properties, mocker):
  mock = mocker.MagicMock()
  for _property, value in properties.items():
    setattr(mock, _property, value)
  return mock


def setup_sm_mock(mocker, vision_alive=True):
  cruise_speed_limit = random.uniform(0, 120)
  live_map_data_limit = random.uniform(0, 120)
  vision_limit = random.uniform(0, 120)

  car_state = create_mock({
    'gasPressed': False,
    'brakePressed': False,
    'standstill': False,
  }, mocker)
  car_state_sp = create_mock({
    'speedLimit': cruise_speed_limit,
  }, mocker)
  live_map_data = create_mock({
    'speedLimit': live_map_data_limit,
    'speedLimitValid': True,
    'speedLimitAhead': 0.,
    'speedLimitAheadValid': 0.,
    'speedLimitAheadDistance': 0.,
  }, mocker)
  live_vision = create_mock({
    'speedLimit': vision_limit,
    'speedLimitValid': True,
    'schoolZone': False,
    'workZone': False,
    'holdReleased': False,
  }, mocker)
  gps_data = create_mock({
    'unixTimestampMillis': time.monotonic() * 1e3,
  }, mocker)
  sm_mock = mocker.MagicMock()
  sm_mock.__getitem__.side_effect = lambda key: {
    'carState': car_state,
    'liveMapDataSP': live_map_data,
    'carStateSP': car_state_sp,
    'liveVisionSpeedLimitSP': live_vision,
    'gpsLocation': gps_data,
  }[key]
  sm_mock.alive = {'liveVisionSpeedLimitSP': vision_alive}
  return sm_mock


parametrized_policies = parameterized.expand(
  [
    (Policy.car_state_only, 'carStateSP', SpeedLimitSource.car),
    (Policy.car_state_priority, 'carStateSP', SpeedLimitSource.car),
    (Policy.map_data_only, 'liveMapDataSP', SpeedLimitSource.map),
    (Policy.map_data_priority, 'liveMapDataSP', SpeedLimitSource.map),
  ],
  names=["policy", "sm_key", "function_key"]
)


def resolver_class():
  return SpeedLimitResolver


class TestSpeedLimitResolverValidation(OpenpilotTestCase):

  @parameterized.expand(list(Policy), names=["policy"])
  def test_initial_state(self, resolver_class, policy):
    resolver = resolver_class()
    resolver.policy = policy
    for source in ALL_SOURCES:
      if source in resolver.limit_solutions:
        assert resolver.limit_solutions[source] == 0.
        assert resolver.distance_solutions[source] == 0.

  @parametrized_policies
  def test_resolver(self, resolver_class, policy, sm_key, function_key, mocker):
    resolver = resolver_class()
    resolver.policy = policy
    sm_mock = setup_sm_mock(mocker)
    source_speed_limit = sm_mock[sm_key].speedLimit

    # Assert the resolver
    resolver.update(source_speed_limit, sm_mock)
    assert resolver.speed_limit == source_speed_limit
    assert resolver.source == ALL_SOURCES[function_key]

  def test_resolver_combined(self, resolver_class, mocker):
    resolver = resolver_class()
    resolver.policy = Policy.combined
    sm_mock = setup_sm_mock(mocker)
    socket_to_source = {'carStateSP': SpeedLimitSource.car, 'liveMapDataSP': SpeedLimitSource.map}
    minimum_key, minimum_speed_limit = min(
      ((key, sm_mock[key].speedLimit) for key in
       socket_to_source.keys()), key=lambda x: x[1])

    # Assert the resolver
    resolver.update(minimum_speed_limit, sm_mock)
    assert resolver.speed_limit == minimum_speed_limit
    assert resolver.source == socket_to_source[minimum_key]

  @parametrized_policies
  def test_parser(self, resolver_class, policy, sm_key, function_key, mocker):
    resolver = resolver_class()
    resolver.policy = policy
    sm_mock = setup_sm_mock(mocker)
    source_speed_limit = sm_mock[sm_key].speedLimit

    # Assert the parsing
    resolver.update(source_speed_limit, sm_mock)
    assert resolver.limit_solutions[ALL_SOURCES[function_key]] == source_speed_limit
    assert resolver.distance_solutions[ALL_SOURCES[function_key]] == 0.

  @parameterized.expand(list(Policy), names=["policy"])
  def test_resolve_interaction_in_update(self, resolver_class, policy, mocker):
    v_ego = 50
    resolver = resolver_class()
    resolver.policy = policy

    sm_mock = setup_sm_mock(mocker)
    resolver.update(v_ego, sm_mock)

    # After resolution
    assert resolver.speed_limit is not None
    assert resolver.distance is not None
    assert resolver.source is not None

  @parameterized.expand(list(Policy), names=["policy"])
  def test_old_map_data_ignored(self, resolver_class, policy, mocker):
    resolver = resolver_class()
    resolver.policy = policy
    sm_mock = mocker.MagicMock()
    sm_mock['gpsLocation'].unixTimestampMillis = (time.monotonic() - 2 * LIMIT_MAX_MAP_DATA_AGE) * 1e3
    resolver._get_from_map_data(sm_mock)
    assert resolver.limit_solutions[SpeedLimitSource.map] == 0.
    assert resolver.distance_solutions[SpeedLimitSource.map] == 0.


class TestSpeedLimitResolverVision(OpenpilotTestCase):

  @parameterized.expand(list(Policy), names=["policy"])
  def test_vision_off_ignored(self, resolver_class, policy, mocker):
    resolver = resolver_class()
    resolver.policy = policy
    resolver.vision_mode = VisionMode.off
    resolver.update(20, setup_sm_mock(mocker))
    assert resolver.limit_solutions[SpeedLimitSource.vision] == 0.
    assert resolver.source != SpeedLimitSource.vision

  @parameterized.expand([(p,) for p in Policy if p != Policy.combined], names=["policy"])
  def test_vision_priority(self, resolver_class, policy, mocker):
    resolver = resolver_class()
    resolver.policy = policy
    resolver.vision_mode = VisionMode.priority
    sm_mock = setup_sm_mock(mocker)
    resolver.update(20, sm_mock)
    assert resolver.source == SpeedLimitSource.vision
    assert resolver.speed_limit == sm_mock['liveVisionSpeedLimitSP'].speedLimit

  def test_school_zone_only_with_vision_source(self, resolver_class, mocker):
    resolver = resolver_class()
    resolver.policy = Policy.map_data_only
    resolver.vision_mode = VisionMode.priority
    sm_mock = setup_sm_mock(mocker)
    sm_mock['liveVisionSpeedLimitSP'].schoolZone = True
    resolver.update(20, sm_mock)
    assert resolver.source == SpeedLimitSource.vision and resolver.school_zone

    resolver.vision_mode = VisionMode.off  # the map's limit is shown: no school plate
    resolver.update(20, sm_mock)
    assert resolver.source != SpeedLimitSource.vision and not resolver.school_zone

  def test_work_zone_whatever_the_source(self, resolver_class, mocker):
    # a work zone is about the place, not the limit: the plate goes on the map's limit too
    resolver = resolver_class()
    resolver.policy = Policy.map_data_only
    resolver.vision_mode = VisionMode.fallback
    sm_mock = setup_sm_mock(mocker)
    sm_mock['liveVisionSpeedLimitSP'].workZone = True
    resolver.update(20, sm_mock)
    assert resolver.source == SpeedLimitSource.map and resolver.work_zone

    sm_mock.alive = {'liveVisionSpeedLimitSP': False}  # signd stopped
    resolver.update(20, sm_mock)
    assert not resolver.work_zone

  def test_hold_released_passed_on(self, resolver_class, mocker):
    # the camera dropped its low limit: the map's limit comes back, and SLA must ask before speeding up to it
    resolver = resolver_class()
    resolver.policy = Policy.map_data_only
    resolver.vision_mode = VisionMode.priority
    sm_mock = setup_sm_mock(mocker)
    sm_mock['liveVisionSpeedLimitSP'].speedLimitValid = False
    sm_mock['liveVisionSpeedLimitSP'].holdReleased = True
    resolver.update(20, sm_mock)
    assert resolver.source == SpeedLimitSource.map and resolver.hold_released

    sm_mock.alive = {'liveVisionSpeedLimitSP': False}  # signd stopped
    resolver.update(20, sm_mock)
    assert not resolver.hold_released

  @parameterized.expand([(p,) for p in Policy if p != Policy.combined], names=["policy"])
  def test_vision_fallback(self, resolver_class, policy, mocker):
    resolver = resolver_class()
    # updating twice reloads params, so set them there too
    resolver.params.put("SpeedLimitPolicy", int(policy), block=True)
    resolver.params.put("SpeedLimitVision", int(VisionMode.fallback), block=True)
    resolver.policy = policy
    resolver.vision_mode = VisionMode.fallback
    sm_mock = setup_sm_mock(mocker)

    # other sources have data: vision is not used
    resolver.update(20, sm_mock)
    assert resolver.source != SpeedLimitSource.vision

    # no car or map data (e.g. a car without speed limit on CAN, outside map coverage): vision is used
    sm_mock['carStateSP'].speedLimit = 0.
    sm_mock['liveMapDataSP'].speedLimitValid = False
    resolver.update(20, sm_mock)
    assert resolver.source == SpeedLimitSource.vision
    assert resolver.speed_limit == sm_mock['liveVisionSpeedLimitSP'].speedLimit

  @parameterized.expand([(VisionMode.fallback,), (VisionMode.priority,)], names=["vision_mode"])
  def test_vision_combined_takes_lowest(self, resolver_class, vision_mode, mocker):
    resolver = resolver_class()
    resolver.policy = Policy.combined
    resolver.vision_mode = vision_mode
    sm_mock = setup_sm_mock(mocker)
    sm_mock['carStateSP'].speedLimit = 30.
    sm_mock['liveMapDataSP'].speedLimit = 25.
    sm_mock['liveVisionSpeedLimitSP'].speedLimit = 20.
    resolver.update(20, sm_mock)
    assert resolver.source == SpeedLimitSource.vision
    assert resolver.speed_limit == 20.

  @parameterized.expand([(VisionMode.fallback,), (VisionMode.priority,)], names=["vision_mode"])
  def test_vision_stale_or_invalid_ignored(self, resolver_class, vision_mode, mocker):
    resolver = resolver_class()
    resolver.policy = Policy.map_data_only
    resolver.vision_mode = vision_mode

    resolver.update(20, setup_sm_mock(mocker, vision_alive=False))
    assert resolver.limit_solutions[SpeedLimitSource.vision] == 0.

    sm_mock = setup_sm_mock(mocker)
    sm_mock['liveVisionSpeedLimitSP'].speedLimitValid = False
    resolver.update(20, sm_mock)
    assert resolver.limit_solutions[SpeedLimitSource.vision] == 0.
