"""
Solver Generator Agent — structured problem → executable code → results.
"""
import json
import textwrap
from dataclasses import dataclass
from typing import Any, Optional
from core.compute_engine import ComputeEngine, StressResult, WaveResult

engine = ComputeEngine()


@dataclass
class SolverResult:
    problem_type: str
    result: Any
    code_executed: str
    execution_time_ms: float
    success: bool
    error_message: str = ""

    def summary(self) -> str:
        if not self.success:
            return f"求解失败: {self.error_message}"
        if hasattr(self.result, "summary"):
            return self.result.summary()
        return str(self.result)[:500]


class SolverGenerator:
    """
    Agent 2 — Solver Generator.
    Takes a PhysicsProblem, generates solver code, executes it,
    and returns numerical results.
    """

    SYSTEM_PROMPT = """你是一个数值求解专家。根据给定的物理问题参数，生成并执行 Python 数值求解代码。

## 可用求解器
1. ComputeEngine.analyze_stress(sigma_xx, sigma_yy, tau_xy) → 应力分析
2. ComputeEngine.solve_wave_1d(length, wave_speed, duration, ...) → 一维波动
3. ComputeEngine.solve_heat_2d(width, height, ...) → 二维热传导

## 输出格式
严格的 JSON：
{
  "solver": "analyze_stress | solve_wave_1d | solve_heat_2d",
  "arguments": { ... },
  "stability_check": "Courant数验证或网格无关性分析",
  "notes": "数值方案选择理由"
}
只输出 JSON。"""

    @classmethod
    def solve(cls, problem, use_api: bool = False) -> SolverResult:
        """Route to the correct solver based on problem_type."""
        import time
        t0 = time.perf_counter()

        try:
            if use_api:
                solver_name, args = cls._solve_via_api(problem)
            else:
                solver_name, args = cls._solve_local(problem)

            code = cls._generate_code(solver_name, args)

            if solver_name == "analyze_stress":
                result = engine.analyze_stress(**args)
            elif solver_name == "solve_wave_1d":
                result = engine.solve_wave_1d(**args)
            elif solver_name == "solve_heat_2d":
                result = engine.solve_heat_2d(**args)
            else:
                return SolverResult(
                    problem_type=problem.problem_type,
                    result=None,
                    code_executed="",
                    execution_time_ms=0,
                    success=False,
                    error_message=f"Unknown solver: {solver_name}",
                )

            elapsed = (time.perf_counter() - t0) * 1000
            return SolverResult(
                problem_type=problem.problem_type,
                result=result,
                code_executed=code,
                execution_time_ms=elapsed,
                success=True,
            )
        except Exception as e:
            elapsed = (time.perf_counter() - t0) * 1000
            return SolverResult(
                problem_type=problem.problem_type,
                result=None,
                code_executed="",
                execution_time_ms=elapsed,
                success=False,
                error_message=str(e),
            )

    @classmethod
    def _solve_local(cls, problem) -> tuple[str, dict]:
        """Map problem type to solver + args."""
        ptype = problem.problem_type
        params = problem.params

        if ptype == "stress_analysis":
            return "analyze_stress", {
                "sigma_xx": params.get("sigma_xx", 100),
                "sigma_yy": params.get("sigma_yy", 50),
                "tau_xy": params.get("tau_xy", 30),
            }
        elif ptype == "wave_1d":
            return "solve_wave_1d", {
                "length": params.get("length", 10.0),
                "wave_speed": params.get("wave_speed", 1000.0),
                "duration": params.get("duration", 0.05),
                "nx": min(params.get("nx", 101), 500),
                "source_freq": params.get("source_freq", 200.0),
            }
        elif ptype == "heat_2d":
            return "solve_heat_2d", {
                "width": params.get("width", 1.0),
                "height": params.get("height", 1.0),
                "alpha": params.get("alpha", 0.01),
                "hot_spot_temp": params.get("hot_spot_temp", 100.0),
            }
        else:
            raise ValueError(f"Unknown problem type: {ptype}")

    @classmethod
    def _generate_code(cls, solver_name: str, args: dict) -> str:
        """Generate readable code string for audit trail."""
        args_str = ", ".join(f"{k}={v}" for k, v in args.items())
        return f"ComputeEngine.{solver_name}({args_str})"

    @classmethod
    def _solve_via_api(cls, problem) -> tuple[str, dict]:
        """Claude API integration for solver selection + code gen."""
        try:
            import anthropic
            from config import config
            client = anthropic.Anthropic(api_key=config.api_key)
            resp = client.messages.create(
                model=config.model,
                max_tokens=config.max_tokens,
                system=cls.SYSTEM_PROMPT,
                messages=[{
                    "role": "user",
                    "content": f"问题: {problem.summary()}",
                }],
            )
            content = resp.content[0].text.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("\n", 1)[0]
            data = json.loads(content)
            return data["solver"], data["arguments"]
        except Exception:
            return cls._solve_local(problem)
