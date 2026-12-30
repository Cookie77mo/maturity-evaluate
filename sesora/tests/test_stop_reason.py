"""停止原因语义测试（不依赖集群）。

验证 run_loop 在两种不同退出条件下给出正确的 stop_reason：
- 三个预算（实验数 / 时间 / token）确实耗尽 → budget_exhausted
- 仅迭代轮次达到 max_experiments + 2（含只读观测动作）→ iteration_cap

背景：原实现把两种情况都标记为 budget_exhausted，导致报告误判为「预算不足」。
"""
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import assessment.pipeline as pipeline
from common.models import Budget


def _make_ctx(budget: Budget, iterations: int) -> pipeline.AssessmentContext:
    return pipeline.AssessmentContext(
        cfg=MagicMock(),
        run_id="test-run",
        run_dir=Path("."),
        profile={},
        budget=budget,
        iterations=iterations,
    )


class TestStopReason(unittest.TestCase):
    def _run(self, ctx):
        with patch.multiple(
            pipeline,
            step_collect=MagicMock(),
            step_deterministic=MagicMock(),
            step_hypothesis_agent=MagicMock(),
            step_select=MagicMock(return_value=None),
            step_execute=MagicMock(),
            step_finalize=MagicMock(return_value={}),
        ):
            return pipeline.run_loop(ctx)

    def test_iteration_cap_when_only_rounds_exceeded(self):
        # max_experiments=1 → 轮次上限 3；iterations 已达 10，但三个预算仍充足
        budget = Budget(max_experiments=1, max_wall_time_s=3600, max_tokens=200000)
        ctx = _make_ctx(budget, iterations=10)
        self._run(ctx)
        self.assertTrue(budget.available(), "前提：预算应仍然可用")
        self.assertEqual(ctx.stop_reason, "iteration_cap")

    def test_budget_exhausted_when_experiments_used_up(self):
        budget = Budget(max_experiments=1)
        budget.used_experiments = 1  # 实验名额耗尽
        ctx = _make_ctx(budget, iterations=0)
        self._run(ctx)
        self.assertFalse(budget.available())
        self.assertEqual(ctx.stop_reason, "budget_exhausted")


if __name__ == "__main__":
    unittest.main()
