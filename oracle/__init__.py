"""ORACLE: Open-world Recognition through Adaptive Classical Learning and Evidence."""

from .config import OracleConfig
from .pipeline import OraclePipeline, OracleResult, Detection

__all__ = ["OracleConfig", "OraclePipeline", "OracleResult", "Detection"]
