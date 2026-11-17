import unittest
from dataclasses import FrozenInstanceError, replace

from dilemma_zone.adapters.outbound.deceleration import FixedDecelerationPolicyAdapter
from dilemma_zone.application.ports.common.dto import DrivingContext, Movement
from dilemma_zone.application.ports.deceleration_policy.dto import DecelerationPolicy


class DecelerationPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = DecelerationPolicy(
            version="reference-v1",
            source="reference document",
            applicability="controlled test conditions",
            deceleration_mps2=3.048,
        )

    def test_policy_rejects_nonpositive_nonfinite_or_boolean_deceleration(self) -> None:
        for value in (0.0, -1.0, float("inf"), float("nan"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(self.policy, deceleration_mps2=value)

    def test_policy_requires_provenance_and_applicability(self) -> None:
        for field in ("version", "source", "applicability"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(
                    self.policy,
                    version=" " if field == "version" else self.policy.version,
                    source=" " if field == "source" else self.policy.source,
                    applicability=" "
                    if field == "applicability"
                    else self.policy.applicability,
                )

    def test_adapter_returns_an_immutable_policy_for_the_context(self) -> None:
        adapter = FixedDecelerationPolicyAdapter(self.policy)
        context = DrivingContext(
            approach_id="approach",
            movement=Movement.STRAIGHT,
            signal_id="signal",
            stop_line_id="line",
        )
        policy = adapter.read_policy(context)
        self.assertEqual(policy, self.policy)
        attribute = "deceleration_mps2"
        with self.assertRaises(FrozenInstanceError):
            setattr(policy, attribute, 1.0)
