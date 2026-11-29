import time


def now_ms() -> float:
    """获取当前毫秒级时间戳"""
    return float(int(time.time() * 1000))
