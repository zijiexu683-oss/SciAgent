# SciAgent — Multi-Agent Collaborative Scientific Computing Platform

4-Agent long-chain reasoning pipeline for automated physics simulation: Parse -> Solve -> Visualize -> Analyze.

## Architecture

```
User Input (Natural Language)
    |
    Agent 1: Physics Parser    -- NL -> structured physics model
    |
    Agent 2: Solver Generator  -- model -> numerical code + execution
    |
    +-- Agent 3: Visualization Engine  -- results -> publication figures
    +-- Agent 4: Analysis Reviewer      -- results -> physics interpretation + grading
          (run in parallel)
```

## Quick Start

```bash
# Run all demo cases
python cli.py --demo

# Single problem
python cli.py "平面应力分析 sigma_xx=100MPa sigma_yy=50MPa tau_xy=30MPa"
python cli.py "一维波传播 长度10m 波速1000m/s"
python cli.py "二维热传导 宽度1m 高度1m 热源100度"

# Claude API mode (requires ANTHROPIC_API_KEY)
python cli.py --agent "solve 1D wave equation, length=10m, c=1000m/s"
```

## Project Structure

```
SciAgent/
  agents/
    physics_parser.py       # Agent 1: NL -> physics model
    solver_generator.py     # Agent 2: model -> numerical solution
    visualization_engine.py # Agent 3: results -> charts
    analysis_reviewer.py    # Agent 4: results -> interpretation
    orchestrator.py         # Multi-agent coordinator
  core/
    compute_engine.py       # Pure numerical solvers (NumPy)
  cli.py                    # CLI entry point
  config.py                 # Configuration
```

## Requirements

- Python 3.10+
- numpy, matplotlib
- anthropic (optional, for --agent mode)
