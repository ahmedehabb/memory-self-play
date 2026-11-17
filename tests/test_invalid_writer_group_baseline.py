"""Invalid-return caps must use the final baseline when several branches fail."""
import itertools

import pytest

from quarl.memsp.multisession import cap_invalid_writes


@pytest.mark.parametrize('returns,invalid', [
    ([0.8333333, 5.5, 4.1666665, 4.5833335], [False, False, True, True]),
    ([10.0, 9.0, 0.0, 0.0], [True, True, False, False]),
    ([10.0, 10.0, 0.0, 0.0], [False, True, True, True]),
    ([3.0, 2.0, -1.0, 0.0], [True, True, True, True]),
    ([0.7, 0.7, 0.7], [True, True, True]),
])
def test_multiple_invalid_returns_cannot_exceed_final_group_mean(returns, invalid):
    records = [[{'contract_valid': not flag} for flag in invalid]]
    rewards = [list(returns)]
    cap_invalid_writes(records, rewards, [[{} for _ in returns]])
    baseline = sum(rewards[0]) / len(returns)
    for old, new, flag in zip(returns, rewards[0], invalid):
        assert new <= old
        if flag:
            assert new <= baseline + 1e-12
        else:
            assert new == old


def test_mixed_overflow_and_contract_failures_are_order_independent():
    records = [{'contract_valid': True}, {'overflow': True},
               {'contract_valid': False}, {'contract_valid': True}]
    returns = [0.8333333, 5.5, 4.1666665, -1.0]
    expected = None
    for order in itertools.permutations(range(4)):
        values = [[returns[i] for i in order]]
        cap_invalid_writes([[records[i] for i in order]], values, [[{} for _ in order]])
        restored = [0.0] * 4
        for index, value in zip(order, values[0]):
            restored[index] = value
        if expected is None:
            expected = restored
        assert restored == pytest.approx(expected)
        baseline = sum(restored) / 4
        assert restored[1] <= baseline + 1e-12
        assert restored[2] <= baseline + 1e-12
