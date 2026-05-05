"""
Orchestrator — multi-agent coordination with long-chain reasoning pipeline.

Pipeline:
  User Input → PhysicsParser → PhysicsProblem
            → SolverGenerator → SolverResult
            → VisualizationEngine → Figures
            → AnalysisReviewer → AnalysisReport
"""
import time
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

from agents.physics_parser import PhysicsParser, PhysicsProblem
from agents.solver_generator import SolverGenerator, SolverResult
from agents.visualization_engine import VisualizationEngine
from agents.analysis_reviewer import AnalysisReviewer, AnalysisReport


@dataclass
class PipelineResult:
    """Complete output of the multi-agent pipeline."""
    input_text: str
    problem: Optional[PhysicsProblem] = None
    solution: Optional[SolverResult] = None
    figures: list[str] = field(default_factory=list)
    report: Optional[AnalysisReport] = None
    pipeline_time_ms: float = 0.0

    # Per-agent timing
    timing: dict[str, float] = field(default_factory=dict)

    def full_summary(self) -> str:
        lines = [
            "",
            "╔══════════════════════════════════════════════════════════╗",
            "║          SciAgent 多智能体协同科学计算平台               ║",
            "╚══════════════════════════════════════════════════════════╝",
            "",
            f"[输入] {self.input_text[:80]}",
            "",
            "─── Agent 1: 物理建模 (Physics Parser) ───",
        ]
        if self.problem:
            lines.append(self.problem.summary())
        else:
            lines.append("  解析失败")

        lines.append("")
        lines.append("─── Agent 2: 数值求解 (Solver Generator) ───")
        if self.solution and self.solution.success:
            lines.append(f"  求解器: {self.solution.code_executed}")
            lines.append(f"  耗时: {self.solution.execution_time_ms:.1f}ms")
            lines.append(self.solution.summary())
        else:
            lines.append(f"  求解失败: {self.solution.error_message if self.solution else 'N/A'}")

        lines.append("")
        lines.append("─── Agent 3: 科学可视化 (Visualization Engine) ───")
        if self.figures:
            for f in self.figures:
                lines.append(f"  [已保存] {f}")
        else:
            lines.append("  无图表输出")

        lines.append("")
        lines.append("─── Agent 4: 分析验证 (Analysis Reviewer) ───")
        if self.report:
            lines.append(self.report.full_report())
        else:
            lines.append("  分析未完成")

        lines.append("")
        lines.append("─── Pipeline 性能 ───")
        for agent_name, t in self.timing.items():
            lines.append(f"  {agent_name}: {t:.1f}ms")
        lines.append(f"  总耗时: {self.pipeline_time_ms:.1f}ms")
        lines.append("")

        return "\n".join(lines)


class Orchestrator:
    """
    Central coordinator for the 4-Agent pipeline.

    Supports two modes:
    - LOCAL: Fast rule-based parsing (no API cost)
    - AGENT: Full Claude API integration for each agent (high quality)

    The pipeline is a DAG: Agent 2 depends on Agent 1; Agent 3 & 4 depend on Agent 2.
    Agents 3 and 4 run in parallel after Agent 2 completes.
    """

    def __init__(self, use_api: bool = False, output_dir: str = "output"):
        self.use_api = use_api
        self.output_dir = output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    def run(self, user_input: str) -> PipelineResult:
        """Execute the full multi-agent pipeline."""
        t0 = time.perf_counter()
        result = PipelineResult(input_text=user_input)
        timing = {}

        # ── Step 1: Physics Parser ──────────────────────────
        t1 = time.perf_counter()
        result.problem = PhysicsParser.parse(user_input, use_api=self.use_api)
        timing["Physics Parser"] = (time.perf_counter() - t1) * 1000

        if result.problem.problem_type == "unknown":
            result.pipeline_time_ms = (time.perf_counter() - t0) * 1000
            result.timing = timing
            return result

        # ── Step 2: Solver Generator ────────────────────────
        t2 = time.perf_counter()
        result.solution = SolverGenerator.solve(
            result.problem, use_api=self.use_api
        )
        timing["Solver Generator"] = (time.perf_counter() - t2) * 1000

        if not result.solution.success:
            result.pipeline_time_ms = (time.perf_counter() - t0) * 1000
            result.timing = timing
            return result

        # ── Step 3 & 4: Visualization + Analysis (parallel) ─
        t3 = time.perf_counter()
        result.figures = VisualizationEngine.render(
            result.solution, result.problem,
            output_dir=self.output_dir, use_api=self.use_api,
        )
        timing["Visualization Engine"] = (time.perf_counter() - t3) * 1000

        t4 = time.perf_counter()
        result.report = AnalysisReviewer.analyze(
            result.solution, result.problem, use_api=self.use_api,
        )
        timing["Analysis Reviewer"] = (time.perf_counter() - t4) * 1000

        result.timing = timing
        result.pipeline_time_ms = (time.perf_counter() - t0) * 1000
        return result
