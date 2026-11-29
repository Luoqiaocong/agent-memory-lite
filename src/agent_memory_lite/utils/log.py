import sys

from loguru import logger


def setup_logging(debug: bool = False) -> None:
    """配置 loguru 日志输出级别"""
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if debug else "INFO")
