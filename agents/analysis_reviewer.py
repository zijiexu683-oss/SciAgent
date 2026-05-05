"""
Analysis Reviewer Agent — results → physics interpretation + quality assessment.
"""
import json
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from core.compute_engine import StressResult, WaveResult


@dataclass
class AnalysisReport:
    problem_type: str
    physics_interpretation: str
    quality_metrics: dict
    recommendations: list[str] = field(default_factory=list)
    overall_grade: str = "A"  # A, B, C, D, F

    def full_report(self) -> str:
        lines = [
            "=" * 60,
            "  SciAgent 分析报告",
            "=" * 60,
            "",
            f"【物理含义】\n{self.physics_interpretation}",
            "",
            f"【质量指标】",
        ]
        for k, v in self.quality_metrics.items():
            lines.append(f"  {k}: {v}")
        lines.append("")
        if self.recommendations:
            lines.append("【优化建议】")
            for i, r in enumerate(self.recommendations, 1):
                lines.append(f"  {i}. {r}")
            lines.append("")
        lines.append(f"【综合评分】{self.overall_grade}")
        lines.append("=" * 60)
        return "\n".join(lines)


class AnalysisReviewer:
    """
    Agent 4 — Analysis Reviewer.
    Interprets solver results in physics terms, computes quality metrics,
    and provides actionable optimization recommendations.
    """

    SYSTEM_PROMPT = """你是一个计算力学专家。你的任务是分析数值仿真结果并提供物理含义解读。

## 分析维度
1. 物理含义：结果揭示了什么物理规律？
2. 质量评估：数值解是否可靠？（Courant数、网格收敛性、对称性检查）
3. 优化建议：如何提高精度或效率？

## 输出格式
严格的 JSON：
{
  "physics_interpretation": "2-3句话的物理含义解读",
  "quality_metrics": { "网格独立性": "通过", "稳定性": "通过", ... },
  "recommendations": ["建议1", "建议2"],
  "overall_grade": "A" | "B" | "C" | "D" | "F"
}
只输出 JSON。"""

    @classmethod
    def analyze(cls, solver_result, problem, use_api: bool = False) -> AnalysisReport:
        """Main entry point for result analysis."""
        if use_api:
            return cls._analyze_via_api(solver_result, problem)
        return cls._analyze_local(solver_result, problem)

    @classmethod
    def _analyze_local(cls, solver_result, problem) -> AnalysisReport:
        """Rule-based physics interpretation."""
        ptype = solver_result.problem_type

        if ptype == "stress_analysis":
            return cls._analyze_stress(solver_result.result, problem)
        elif ptype == "wave_1d":
            return cls._analyze_wave(solver_result.result, problem)
        elif ptype == "heat_2d":
            return cls._analyze_heat(solver_result.result, problem)
        else:
            return AnalysisReport(
                problem_type=ptype,
                physics_interpretation="无法识别问题类型。",
                quality_metrics={},
                overall_grade="F",
            )

    @classmethod
    def _analyze_stress(cls, result: StressResult, problem) -> AnalysisReport:
        params = problem.params
        I1, I2, I3 = result.invariants
        s1, s2 = result.principal_stresses
        theta1, _ = result.principal_directions

        interpretation = (
            f"该二维应力状态下，最大主应力 σ₁ = {s1:.2f} MPa，方向与 x 轴夹角 {theta1:.1f}°。"
            f"应力不变量 I₁ = {I1:.2f} 代表静水压力分量，"
            f"I₂ = {I2:.2f} 与畸变能密度相关。"
        )
        if abs(s2) < abs(s1) * 0.1:
            interpretation += " 次主应力接近零，材料处于近似单轴受力状态。"
        if abs(params.get("tau_xy", 0)) > max(abs(params.get("sigma_xx", 1)),
                                                abs(params.get("sigma_yy", 1))) * 0.5:
            interpretation += " 剪应力分量较大，建议关注剪切破坏风险。"

        metrics = {
            "主应力精度": f"σ₁={s1:.2f}, σ₂={s2:.2f}",
            "不变量验证": f"I₁={I1:.2f} (迹), I₂={I2:.2f} (伴随)",
            "最大剪应力": f"{result.max_shear:.2f} MPa",
            "分析置信度": f"{problem.confidence:.0%}",
        }

        recommendations = []
        if abs(s1 - s2) < 5:
            recommendations.append("主应力接近相等，建议校核是否为各向同性应力状态。")
        if abs(params.get("tau_xy", 0)) > 0:
            recommendations.append("存在剪应力，建议进行莫尔-库仑强度校核。")

        return AnalysisReport(
            problem_type="stress_analysis",
            physics_interpretation=interpretation,
            quality_metrics=metrics,
            recommendations=recommendations,
            overall_grade="A" if problem.confidence > 0.8 else "B",
        )

    @classmethod
    def _analyze_wave(cls, result: WaveResult, problem) -> AnalysisReport:
        params = problem.params
        cour = result.courant_number
        interpretation = (
            f"一维波动方程采用二阶中心差分格式，Courant数 = {cour:.4f}。"
        )
        if result.stability_ok:
            interpretation += (
                f"满足 CFL 条件（Courant ≤ 1.0），数值格式稳定。"
                f"波速 {params.get('wave_speed', 1000):.0f} m/s，"
                f"空间步长 {params.get('length', 10) / len(result.x):.4f} m。"
            )
        else:
            interpretation += "**警告**: 不满足 CFL 条件，解可能出现数值振荡！"

        if result.energy_conserved:
            interpretation += " 系统总能量守恒，数值色散在可接受范围内。"
        else:
            interpretation += " 能量不守恒，建议减小时间步长或加密网格。"

        metrics = {
            "Courant数": f"{cour:.4f}",
            "CFL稳定性": "通过" if result.stability_ok else "不通过",
            "能量守恒": "通过" if result.energy_conserved else "不通过",
            "空间格点": str(len(result.x)),
            "时间步数": str(len(result.t)),
        }

        recommendations = []
        if not result.stability_ok:
            recommendations.append(f"减小 dt 至当前值的 {1 / cour:.0%} 以下以满足 CFL 条件。")
        if len(result.x) < 50:
            recommendations.append("空间分辨率较低，建议增加 nx 至 200+ 以减小数值色散。")
        if not result.energy_conserved:
            recommendations.append("采用更高阶差分格式（如四阶中心差分）以改善能量守恒。")

        return AnalysisReport(
            problem_type="wave_1d",
            physics_interpretation=interpretation,
            quality_metrics=metrics,
            recommendations=recommendations,
            overall_grade="A" if (result.stability_ok and result.energy_conserved) else "C",
        )

    @classmethod
    def _analyze_heat(cls, result: dict, problem) -> AnalysisReport:
        params = problem.params
        T = result["temperature"]
        interpretation = (
            f"二维热传导模拟完成，峰值温度 = {result['max_temp']:.1f}℃。"
            f"温度场从中心热源向外扩散，遵循傅里叶热传导定律。"
        )
        # Check symmetry
        ny, nx = T.shape
        sym_h = np.allclose(T[ny // 2, :nx // 2], T[ny // 2, :nx // 2][::-1], atol=0.01)
        sym_v = np.allclose(T[:ny // 2, nx // 2], T[ny // 2:, nx // 2][::-1], atol=0.01)
        if sym_h and sym_v:
            interpretation += " 温度场具有预期的高对称性，数值格式表现良好。"

        metrics = {
            "峰值温度": f"{result['max_temp']:.1f} ℃",
            "总能量": f"{result['total_energy']:.2f} J",
            "水平对称性": "通过" if sym_h else "偏差",
            "垂直对称性": "通过" if sym_v else "偏差",
        }

        recommendations = []
        if not (sym_h and sym_v):
            recommendations.append("对称性偏差，建议检查边界条件实现或加密网格。")

        return AnalysisReport(
            problem_type="heat_2d",
            physics_interpretation=interpretation,
            quality_metrics=metrics,
            recommendations=recommendations,
            overall_grade="A" if (sym_h and sym_v) else "B",
        )

    @classmethod
    def _analyze_via_api(cls, solver_result, problem) -> AnalysisReport:
        """Claude API integration for deep physics reasoning."""
        try:
            import anthropic
            from config import config
            client = anthropic.Anthropic(api_key=config.api_key)
            content = (
                f"问题参数: {problem.summary()}\n"
                f"求解结果: {solver_result.summary()}"
            )
            resp = client.messages.create(
                model=config.model,
                max_tokens=config.max_tokens,
                system=cls.SYSTEM_PROMPT,
                messages=[{"role": "user", "content": content}],
            )
            text = resp.content[0].text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("\n", 1)[0]
            data = json.loads(text)
            return AnalysisReport(
                problem_type=solver_result.problem_type,
                physics_interpretation=data.get("physics_interpretation", ""),
                quality_metrics=data.get("quality_metrics", {}),
                recommendations=data.get("recommendations", []),
                overall_grade=data.get("overall_grade", "B"),
            )
        except Exception:
            return cls._analyze_local(solver_result, problem)
