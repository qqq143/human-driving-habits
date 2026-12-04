"""Engineering tests with synthetic inputs. These are not simulator runs."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from round19_runtime import startup_decision, verified_applied
from round19_solver import perf_counter, rollout_origin, rollout_step, search, validate
from round20_transition import LaunchState, TransitionResponse


SETTINGS = json.loads((ROOT/"configs/personal_driving.json").read_text())["mpc"]


def motion(mode="moving", speed=1., outside=""):
    return dict(reason="outside_full_feature_support" if outside else "", outside=outside,
                mode=mode, speed=speed, acceleration=0., rule="base", raw=speed)


class ChangingPedalPlant:
    narx = dict(dt=.05, delay_steps=0)

    def step(self, v, a, t, b, pt, pb, mode, gear, clock, enforce):
        rejected = (clock[0] == 10 and t < .214) or (clock[0] == 11 and t > .2)
        return motion(outside="throttle" if rejected else "")


def origin():
    return dict(frame=10, v=1., a=0., gear=1, mode="moving", station=0., t=.2, b=0.,
                hist=((1., 1, .2, 0.),)*9, past=(.2,)*9, lookback=120, clock=(9, 0., 0),
                idle=0, caps=np.ones(24)*2, remaining=60.)


class Round20Tests(unittest.TestCase):
    def test_prefix_finds_plan_with_two_different_pedal_changes(self):
        plant = ChangingPedalPlant()
        o = origin()
        bounded, offered = [], []
        targets = [0., .2, .3]
        search(plant, SETTINGS, o, "bounded", targets, None,
               perf_counter()+2, lambda u, _: bounded.append(u))
        stats = search(plant, SETTINGS, o, "prefix", targets, None,
                       perf_counter()+2, lambda u, _: offered.append(u))
        self.assertFalse(bounded)
        self.assertEqual(stats["prefix_steps"], 24)
        self.assertTrue(offered)
        for plan in offered:
            self.assertGreaterEqual(plan[0], .214)
            self.assertLessEqual(plan[1], .2)
            verified, why = validate(plant, o, plan, SETTINGS)
            self.assertIsNone(why)
            self.assertEqual(len(verified["u"]), 24)

    def test_expired_prefix_does_not_offer_controls(self):
        offers = []
        search(ChangingPedalPlant(), SETTINGS, origin(), "prefix", [0.], None,
               perf_counter()-.001, lambda u, _: offers.append(u))
        self.assertEqual(offers, [])

    def test_startup_releases_with_rate_limit_and_stays_separate_from_mpc(self):
        readback = 1.
        for frame in range(16):
            obs = dict(frame=frame, v=0., t=0., b=readback)
            decision = startup_decision(obs, SETTINGS, 1e-6)
            self.assertEqual(decision["status"], "starting")
            self.assertAlmostEqual(readback-decision["brake"], .03)
            readback = decision["brake"]
            self.assertFalse(verified_applied(decision, 1e-6))
        self.assertIsNone(startup_decision(dict(frame=16, v=0., t=0., b=readback), SETTINGS, 1e-6))
        failed = startup_decision(dict(frame=16, v=.1, t=0., b=readback), SETTINGS, 1e-6)
        self.assertEqual((failed["status"], failed["brake"]), ("fallback", 1.))

    def test_launch_state_does_not_rewrite_measured_gear_or_leak_across_branches(self):
        plant = TransitionResponse.__new__(TransitionResponse)
        plant.narx = dict(dt=.05, delay_steps=0)
        plant.base = SimpleNamespace(step=lambda *args: motion("launch", .0))
        plant.local = {"engagement": SimpleNamespace(predict=lambda _x: (True, .1, True))}
        o = dict(origin(), v=0., a=0., gear=0, t=0., hist=((0., 0, 0., 0.),)*9, clock=(0, 0., 0))
        initial = rollout_origin(plant, o)
        powered, _ = rollout_step(plant, initial, .2, .05, 120, 1)
        coast, _ = rollout_step(plant, initial, 0., .05, 120, 1)
        self.assertEqual(initial.transition, LaunchState(False, 0, 0))
        self.assertEqual(powered.transition, LaunchState(True, 0, 1))
        self.assertEqual(powered.gear, 0)
        self.assertEqual(powered.hist[-1][1], 0)
        self.assertFalse(coast.transition.engaged)

    def test_braking_candidate_never_treats_domain_failure_as_valid(self):
        plant = TransitionResponse.__new__(TransitionResponse)
        plant.narx = dict(dt=.05, delay_steps=0)
        calls = []
        plant.local = {"braking": SimpleNamespace(predict=lambda x: calls.append(x))}
        plant.base = SimpleNamespace(step=lambda *args: motion("braking", .9, outside="brake_change"))
        p, _ = plant.advance(LaunchState(False, 0, 1), 1., 0., 0., .12, 0., .1,
                             "moving", 1, (0, 0., 0), True)
        self.assertEqual(p["reason"], "outside_full_feature_support")
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
