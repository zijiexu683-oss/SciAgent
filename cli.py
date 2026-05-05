#!/usr/bin/env python3
"""
SciAgent CLI — Multi-Agent Collaborative Scientific Computing Platform.

Usage:
    python cli.py "分析平面应力 σxx=100MPa σyy=50MPa τxy=30MPa"
    python cli.py "一维波传播 长度10m 波速1000m/s"
    python cli.py "二维热传导 宽度1m 高度1m 热源100度"
    python cli.py --demo              # Run all demo cases
    python cli.py --agent "..."       # Use Claude API mode
"""
import argparse
import sys
import io
from pathlib import Path

# Force UTF-8 on Windows to handle math symbols (σ₁, τ, etc.)
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from agents.orchestrator import Orchestrator
from config import config, Mode


DEMO_CASES = [
    {
        "name": "平面应力分析",
        "input": "分析一个二维平面应力状态，σxx=100MPa，σyy=50MPa，τxy=30MPa。请计算主应力、应力不变量并绘制拉梅应力椭圆。",
    },
    {
        "name": "一维波动方程",
        "input": "一根长10m的细杆，波速1000m/s，在中心施加频率200Hz的高斯脉冲，模拟0.05秒内的波传播过程。",
    },
    {
        "name": "二维热传导",
        "input": "一个1m×1m的平板，热扩散系数α=0.01，中心有100℃的热源，模拟1秒后的温度分布。",
    },
]


def print_banner():
    print(r"""
  ███████╗ ██████╗██╗ █████╗  ██████╗ ███████╗███╗   ██╗████████╗
  ██╔════╝██╔════╝██║██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝
  ███████╗██║     ██║███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║
  ╚════██║██║     ██║██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║
  ███████║╚██████╗██║██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║
  ╚══════╝ ╚═════╝╚═╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝

     Multi-Agent Collaborative Scientific Computing Platform
     4-Agent Pipeline: Parse → Solve → Visualize → Analyze
    """)


def run_single(input_text: str, use_api: bool = False):
    """Run a single problem through the pipeline."""
    orch = Orchestrator(use_api=use_api)
    result = orch.run(input_text)
    print(result.full_summary())

    if result.figures:
        print(f"[图表文件]: {', '.join(result.figures)}")

    return result


def run_demo():
    """Run all demo cases."""
    print_banner()
    print(f"运行模式: {config.mode.value}")
    print(f"演示案例数: {len(DEMO_CASES)}")
    print()

    results = []
    for i, case in enumerate(DEMO_CASES, 1):
        print(f"\n{'='*60}")
        print(f"  案例 {i}/{len(DEMO_CASES)}: {case['name']}")
        print(f"{'='*60}")
        result = run_single(case["input"], use_api=config.is_agent_mode)
        results.append(result)

    # Summary
    print("\n" + "=" * 60)
    print("  演示汇总")
    print("=" * 60)
    for i, (case, result) in enumerate(zip(DEMO_CASES, results), 1):
        status = "✓" if result.solution and result.solution.success else "✗"
        grade = result.report.overall_grade if result.report else "N/A"
        print(f"  {status} 案例{i}: {case['name']} (评分: {grade})")

    total_time = sum(r.pipeline_time_ms for r in results)
    total_figs = sum(len(r.figures) for r in results)
    print(f"\n总耗时: {total_time:.0f}ms | 生成图表: {total_figs} 张")
    print(f"平均每案例: {total_time / len(results):.0f}ms")


def main():
    parser = argparse.ArgumentParser(
        description="SciAgent — 多智能体协同科学计算平台",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python cli.py "分析平面应力 100MPa 50MPa 30MPa"
  python cli.py --demo
  python cli.py --agent "solve 1D wave equation, length=10m, c=1000m/s"
  python cli.py --local "二维热传导 宽度1m 高度1m"
        """,
    )
    parser.add_argument(
        "input", nargs="?", default="",
        help="自然语言描述的物理问题（不指定则运行 --demo）",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="运行所有演示案例",
    )
    parser.add_argument(
        "--agent", action="store_true",
        help="使用 Claude API 模式（需设置 ANTHROPIC_API_KEY 环境变量）",
    )
    parser.add_argument(
        "--local", action="store_true",
        help="强制使用本地规则模式（默认）",
    )
    parser.add_argument(
        "--model", type=str, default="claude-sonnet-4-6",
        help="Claude 模型名称 (仅 --agent 模式)",
    )
    parser.add_argument(
        "--output", type=str, default="output",
        help="输出目录 (默认: output)",
    )

    args = parser.parse_args()

    # Determine mode
    use_api = False
    if args.agent:
        use_api = True
        config.mode = Mode.AGENT
        config.model = args.model
        if not config.api_key:
            print("错误: --agent 模式需要设置 ANTHROPIC_API_KEY 环境变量")
            print("回退到本地模式...")
            use_api = False
            config.mode = Mode.LOCAL

    # Run
    if args.demo or (not args.input):
        import argparse as _argparse
        run_demo()
    else:
        print_banner()
        result = run_single(args.input, use_api=use_api)
        if result.figures:
            print(f"\n[图表文件]: {', '.join(result.figures)}")


if __name__ == "__main__":
    main()
