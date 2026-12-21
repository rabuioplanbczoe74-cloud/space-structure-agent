"""Application configuration. Importing this module never requests credentials."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    thinking: str = ""
    api_timeout: float = 180.0
    max_tokens: int = 16384
    api_retries: int = 2
    execution_timeout: float = 45.0
    max_retries: int = 2  # Additional attempts after the first generation.
    output_dir: Path = PROJECT_ROOT / "outputs"
    max_dofs: int = 900
    optimization_iterations: int = 200
    optimization_evaluations: int = 400
    optimization_seconds: float = 300.0
    optimization_final_reserve: float = 60.0
    optimization_tolerance: float = 1e-5
    optimization_design_tolerance: float | None = None
    # Retained for compatibility with existing Config callers and environment files.
    optimization_kkt_tolerance: float | None = None

    @property
    def design_tolerance(self) -> float:
        if self.optimization_design_tolerance is None:
            return self.optimization_tolerance
        return self.optimization_design_tolerance

    @property
    def kkt_tolerance(self) -> float:
        if self.optimization_kkt_tolerance is None:
            return self.optimization_tolerance
        return self.optimization_kkt_tolerance


def load_config(env_file: Path | None = None) -> Config:
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    output = Path(os.getenv("OUTPUT_DIR", "outputs")).expanduser()
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    design_tolerance = os.getenv("OPTIMIZATION_DESIGN_TOLERANCE")
    kkt_tolerance = os.getenv("OPTIMIZATION_KKT_TOLERANCE")
    config = Config(
        api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        base_url=os.getenv("DEEPSEEK_API_BASE_URL", Config.base_url).rstrip("/"),
        model=os.getenv("DEEPSEEK_MODEL_NAME", Config.model),
        thinking=os.getenv("DEEPSEEK_THINKING", Config.thinking).strip(),
        api_timeout=float(os.getenv("API_TIMEOUT", "180")),
        max_tokens=int(os.getenv("DEEPSEEK_MAX_TOKENS", str(Config.max_tokens))),
        api_retries=int(os.getenv("DEEPSEEK_API_RETRIES", str(Config.api_retries))),
        execution_timeout=float(os.getenv("CODE_EXECUTION_TIMEOUT", "45")),
        max_retries=int(os.getenv("MAX_RETRY_COUNT", "2")),
        output_dir=output.resolve(),
        max_dofs=int(os.getenv("MAX_MODEL_DOFS", "900")),
        optimization_iterations=int(os.getenv("OPTIMIZATION_MAX_ITERATIONS", "200")),
        optimization_evaluations=int(os.getenv("OPTIMIZATION_MAX_EVALUATIONS", "400")),
        optimization_seconds=float(os.getenv("OPTIMIZATION_SECONDS", "300")),
        optimization_final_reserve=float(os.getenv("OPTIMIZATION_FINAL_RESERVE", "60")),
        optimization_tolerance=float(os.getenv("OPTIMIZATION_TOLERANCE", "1e-5")),
        optimization_design_tolerance=float(design_tolerance) if design_tolerance is not None else None,
        optimization_kkt_tolerance=float(kkt_tolerance) if kkt_tolerance is not None else None,
    )
    if any(not math.isfinite(value) or value <= 0 for value in (config.api_timeout, config.execution_timeout)):
        raise ValueError("API_TIMEOUT 和 CODE_EXECUTION_TIMEOUT 必须为有限正数")
    if config.api_retries < 0 or config.max_retries < 0:
        raise ValueError("重试次数不能为负数")
    if config.max_tokens < 1024 or config.max_dofs < 3:
        raise ValueError("DEEPSEEK_MAX_TOKENS 至少 1024，MAX_MODEL_DOFS 至少 3")
    if config.optimization_iterations < 1 or config.optimization_evaluations < 2:
        raise ValueError("优化迭代必须为正，评价预算至少为 2")
    if (not all(math.isfinite(x) and x > 0 for x in (
            config.optimization_seconds, config.optimization_final_reserve,
            config.optimization_tolerance, config.design_tolerance, config.kkt_tolerance))
            or config.optimization_final_reserve >= config.optimization_seconds):
        raise ValueError("优化时间和容差必须为有限正数，最终预留须小于总时间")
    return config
