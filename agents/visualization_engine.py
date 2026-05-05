"""
Visualization Engine Agent — numerical results → publication-quality figures.
"""
from pathlib import Path
from typing import Any, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core.compute_engine import StressResult, WaveResult, ComputeEngine

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

engine = ComputeEngine()


class VisualizationEngine:
    """
    Agent 3 — Visualization Engine.
    Generates figures from solver results with auto-layout and
    physics-appropriate plot types.
    """

    SYSTEM_PROMPT = """你是一个科学可视化专家。根据求解结果，自动选择最合适的图表类型。

## 可视化类型
- stress_analysis → 拉梅应力椭圆 + 主应力标记 + 莫尔圆
- wave_1d → 波场传播快照 (多时刻叠加)
- heat_2d → 2D 温度等高线图 + 热流矢量

## 输出格式
严格的 JSON：
{
  "charts": ["lame_ellipse", "mohr_circle", "wave_snapshots", "heat_contour"],
  "layout": { "rows": 1, "cols": 2 },
  "annotations": ["主应力方向用红色箭头标记", "Courant数标注在图例中"]
}
只输出 JSON。"""

    @classmethod
    def render(cls, solver_result, problem, output_dir: str = "output",
               use_api: bool = False) -> list[str]:
        """Generate all relevant figures. Returns list of saved paths."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        saved = []

        if solver_result.problem_type == "stress_analysis":
            path = cls._render_stress_analysis(
                solver_result.result, problem.params, output_dir
            )
            saved.append(path)

        elif solver_result.problem_type == "wave_1d":
            path = cls._render_wave_snapshots(
                solver_result.result, problem.params, output_dir
            )
            saved.append(path)

        elif solver_result.problem_type == "heat_2d":
            path = cls._render_heat_field(
                solver_result.result, problem.params, output_dir
            )
            saved.append(path)

        return saved

    @classmethod
    def _render_stress_analysis(
        cls, result: StressResult, params: dict, output_dir: str
    ) -> str:
        sigma_n, tau_n = engine.lame_ellipse(
            params["sigma_xx"], params["sigma_yy"], params["tau_xy"]
        )
        s1, s2 = result.principal_stresses

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Lame's ellipse
        ax1.plot(sigma_n, tau_n, linewidth=2, color="#2196F3", label="拉梅应力椭圆")
        ax1.scatter([s1, s2], [0, 0], c="#F44336", s=100, zorder=5, label="主应力")
        ax1.axhline(0, color="gray", linewidth=0.5)
        ax1.axvline(0, color="gray", linewidth=0.5)
        ax1.set_xlabel("正应力 σ (MPa)")
        ax1.set_ylabel("剪应力 τ (MPa)")
        ax1.set_title("拉梅应力椭圆")
        ax1.legend()
        ax1.axis("equal")
        ax1.grid(True, alpha=0.3)

        # Mohr's circle
        center = (s1 + s2) / 2.0
        radius = abs(s1 - s2) / 2.0
        circle = plt.Circle((center, 0), radius, fill=False,
                            color="#4CAF50", linewidth=2, label="莫尔圆")
        ax2.add_patch(circle)
        ax2.scatter([s1, s2], [0, 0], c="#F44336", s=100, zorder=5)
        ax2.axhline(0, color="gray", linewidth=0.5)
        ax2.axvline(0, color="gray", linewidth=0.5)
        ax2.set_xlabel("正应力 σ (MPa)")
        ax2.set_ylabel("剪应力 τ (MPa)")
        ax2.set_title("莫尔应力圆")
        ax2.legend()
        ax2.axis("equal")
        ax2.grid(True, alpha=0.3)

        fig.suptitle(
            f"二维应力分析  σxx={params['sigma_xx']}, "
            f"σyy={params['sigma_yy']}, τxy={params['tau_xy']}",
            fontsize=13, fontweight="bold",
        )
        plt.tight_layout()
        path = str(Path(output_dir) / "stress_analysis.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    @classmethod
    def _render_wave_snapshots(
        cls, result: WaveResult, params: dict, output_dir: str
    ) -> str:
        fig, ax = plt.subplots(figsize=(12, 6))

        colors = plt.cm.viridis(np.linspace(0, 1, len(result.u_history)))
        for i, u in enumerate(result.u_history):
            label = f"t={i * 10 * (params.get('duration', 0.05) / len(result.u_history)):.3f}s" if i % (len(result.u_history) // 5) == 0 else ""
            ax.plot(result.x, u, color=colors[i],
                    linewidth=1.5 if label else 0.6,
                    label=label)

        ax.set_xlabel("位置 x (m)")
        ax.set_ylabel("位移 u")
        ax.set_title(
            f"一维波动方程有限差分模拟\n"
            f"Courant数 = {result.courant_number:.4f} "
            f"({'稳定' if result.stability_ok else '不稳定!'})"
        )
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        path = str(Path(output_dir) / "wave_snapshots.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    @classmethod
    def _render_heat_field(
        cls, result: dict, params: dict, output_dir: str
    ) -> str:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        T = result["temperature"]
        X, Y = np.meshgrid(result["x"], result["y"])

        # Contour fill
        cf = ax1.contourf(X, Y, T, levels=20, cmap="hot")
        plt.colorbar(cf, ax=ax1, label="温度 (℃)")
        ax1.set_xlabel("x (m)")
        ax1.set_ylabel("y (m)")
        ax1.set_title("二维温度分布")
        ax1.set_aspect("equal")

        # Centerline profile
        center_y = T.shape[0] // 2
        ax2.plot(result["x"], T[center_y, :], linewidth=2, color="#FF5722")
        ax2.set_xlabel("x (m)")
        ax2.set_ylabel("温度 (℃)")
        ax2.set_title(f"中线 (y={result['y'][center_y]:.2f}m) 温度剖面")
        ax2.grid(True, alpha=0.3)

        fig.suptitle(
            f"二维热传导模拟  峰值温度 = {result['max_temp']:.1f}℃",
            fontsize=13, fontweight="bold",
        )
        plt.tight_layout()
        path = str(Path(output_dir) / "heat_conduction.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path
