"""
Physics Parser Agent — natural language → structured physics problem.
"""
import json
import re
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class PhysicsProblem:
    problem_type: str        # stress_analysis, wave_1d, heat_2d, unknown
    params: dict
    confidence: float        # 0.0 - 1.0
    raw_input: str

    def summary(self) -> str:
        return (
            f"问题类型: {self.problem_type}\n"
            f"参数: {json.dumps(self.params, ensure_ascii=False, indent=2)}\n"
            f"置信度: {self.confidence:.2f}"
        )


class PhysicsParser:
    """
    Agent 1 — Physics Parser.
    Converts natural-language physics descriptions into structured
    PhysicsProblem objects.
    """

    SYSTEM_PROMPT = """你是一个物理建模专家。你的任务是将用户输入的自然语言描述转换为结构化的物理问题。

请分析输入文本，识别问题类型并提取参数。

输出严格的 JSON 格式：
{
  "problem_type": "stress_analysis" | "wave_1d" | "heat_2d" | "unknown",
  "params": { ... 问题参数 ... },
  "confidence": 0.0 到 1.0 之间的置信度
}

## 问题类型与参数

### stress_analysis (平面应力分析)
参数: sigma_xx (MPa), sigma_yy (MPa), tau_xy (MPa)

### wave_1d (一维波动方程)
参数: length (m), wave_speed (m/s), duration (s), source_freq (Hz)

### heat_2d (二维热传导)
参数: width (m), height (m), alpha (热扩散系数), hot_spot_temp (℃)

只输出 JSON，不要其他内容。"""

    # ── Local mode: keyword + regex extraction ──────────────────

    STRESS_PATTERNS = [
        (r"σ[_]?xx\s*[=：:]\s*([\d.]+)", "sigma_xx"),
        (r"σ[_]?yy\s*[=：:]\s*([\d.]+)", "sigma_yy"),
        (r"τ[_]?xy\s*[=：:]\s*([\d.]+)", "tau_xy"),
        (r"sigma[_]?xx\s*[=：:]\s*([\d.]+)", "sigma_xx"),
        (r"sigma[_]?yy\s*[=：:]\s*([\d.]+)", "sigma_yy"),
        (r"tau[_]?xy\s*[=：:]\s*([\d.]+)", "tau_xy"),
    ]

    WAVE_PATTERNS = [
        (r"(?:长度|length|杆长)\s*[=：:]?\s*([\d.]+)\s*(?:m|米)?", "length"),
        (r"(?:波速|wave.speed|c)\s*[=：:]?\s*([\d.]+)", "wave_speed"),
        (r"(?:时长|duration)\s*[=：:]?\s*([\d.]+)", "duration"),
        (r"(?:频率|freq|frequency)\s*[=：:]?\s*([\d.]+)", "source_freq"),
    ]

    HEAT_PATTERNS = [
        (r"(?:宽度|width|w)\s*[=：:]?\s*([\d.]+)", "width"),
        (r"(?:高度|height|h)\s*[=：:]?\s*([\d.]+)", "height"),
        (r"(?:扩散系数|alpha|α)\s*[=：:]?\s*([\d.]+)", "alpha"),
        (r"(?:温度|temp|T)\s*[=：:]?\s*([\d.]+)", "hot_spot_temp"),
    ]

    @classmethod
    def parse(cls, text: str, use_api: bool = False) -> PhysicsProblem:
        """Main entry point. Uses local rule engine unless use_api=True."""
        if use_api:
            return cls._parse_via_api(text)
        return cls._parse_local(text)

    @classmethod
    def _parse_local(cls, text: str) -> PhysicsProblem:
        """Rule-based parser: keyword matching + regex."""
        text_lower = text.lower()

        # Determine problem type by keyword
        stress_kw = any(kw in text for kw in [
            "应力", "stress", "主应力", "principal", "拉梅", "lame",
            "σ", "张量", "tensor"
        ])
        wave_kw = any(kw in text for kw in [
            "波动方程", "wave equation", "波动", "wave", "一维波",
            "杆", "弦", "振动", "vibration", "有限差分"
        ])
        heat_kw = any(kw in text for kw in [
            "热传导", "heat", "温度", "temperature", "扩散", "diffusion",
            "热方程", "thermal"
        ])

        if stress_kw:
            return cls._extract_stress(text)
        elif wave_kw:
            return cls._extract_wave(text)
        elif heat_kw:
            return cls._extract_heat(text)
        else:
            # Try numeric extraction — if 3+ numbers, guess stress analysis
            nums = re.findall(r"(\d+(?:\.\d+)?)\s*(?:MPa|GPa|Pa)", text)
            if len(nums) >= 3:
                return PhysicsProblem(
                    problem_type="stress_analysis",
                    params={
                        "sigma_xx": float(nums[0]),
                        "sigma_yy": float(nums[1]),
                        "tau_xy": float(nums[2]),
                    },
                    confidence=0.75,
                    raw_input=text,
                )
            return PhysicsProblem(
                problem_type="unknown",
                params={},
                confidence=0.0,
                raw_input=text,
            )

    @classmethod
    def _extract_stress(cls, text: str) -> PhysicsProblem:
        params = {"sigma_xx": 100.0, "sigma_yy": 50.0, "tau_xy": 30.0}
        for pattern, key in cls.STRESS_PATTERNS:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                params[key] = float(m.group(1))
        return PhysicsProblem(
            problem_type="stress_analysis",
            params=params,
            confidence=0.90,
            raw_input=text,
        )

    @classmethod
    def _extract_wave(cls, text: str) -> PhysicsProblem:
        params = {"length": 10.0, "wave_speed": 1000.0,
                  "duration": 0.05, "source_freq": 200.0}
        for pattern, key in cls.WAVE_PATTERNS:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                params[key] = float(m.group(1))
        return PhysicsProblem(
            problem_type="wave_1d",
            params=params,
            confidence=0.85,
            raw_input=text,
        )

    @classmethod
    def _extract_heat(cls, text: str) -> PhysicsProblem:
        params = {"width": 1.0, "height": 1.0,
                  "alpha": 0.01, "hot_spot_temp": 100.0}
        for pattern, key in cls.HEAT_PATTERNS:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                params[key] = float(m.group(1))
        return PhysicsProblem(
            problem_type="heat_2d",
            params=params,
            confidence=0.80,
            raw_input=text,
        )

    @classmethod
    def _parse_via_api(cls, text: str) -> PhysicsProblem:
        """
        Claude API integration for full NLU.
        Requires valid ANTHROPIC_API_KEY.
        """
        try:
            import anthropic
            from config import config
            client = anthropic.Anthropic(api_key=config.api_key)
            resp = client.messages.create(
                model=config.model,
                max_tokens=config.max_tokens,
                system=cls.SYSTEM_PROMPT,
                messages=[{"role": "user", "content": text}],
            )
            content = resp.content[0].text.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("\n", 1)[0]
            data = json.loads(content)
            return PhysicsProblem(
                problem_type=data.get("problem_type", "unknown"),
                params=data.get("params", {}),
                confidence=data.get("confidence", 0.0),
                raw_input=text,
            )
        except Exception:
            return cls._parse_local(text)  # Fallback
