# 信号生成模块
# Signal Generation Module

import numpy as np
from typing import Optional, Callable


def unit_step(n: np.ndarray) -> np.ndarray:
    """单位阶跃序列 u[n]"""
    return np.where(n >= 0, 1.0, 0.0)


def unit_impulse(n: np.ndarray, k: int = 0) -> np.ndarray:
    """单位冲激序列 δ[n-k]"""
    return np.where(n == k, 1.0, 0.0)


def ramp_signal(n: np.ndarray) -> np.ndarray:
    """单位斜坡序列 r[n] = n·u[n]"""
    return np.where(n >= 0, n, 0.0)


def sinusoidal(
    n: np.ndarray,
    amplitude: float = 1.0,
    frequency: float = 0.1,
    phase: float = 0.0
) -> np.ndarray:
    """正弦序列 x[n] = A·sin(2πfn + φ)"""
    return amplitude * np.sin(2 * np.pi * frequency * n + phase)


def exponential(
    n: np.ndarray,
    a: complex = 0.9,
    real: bool = True
) -> np.ndarray:
    """指数序列 a^n"""
    if real:
        return np.real(a ** n)
    return a ** n


def rectangular_pulse(n: np.ndarray, n0: int, n1: int) -> np.ndarray:
    """矩形脉冲序列"""
    return np.where((n >= n0) & (n <= n1), 1.0, 0.0)


def periodic_signal(
    n: np.ndarray,
    period: int,
    generator: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """周期信号生成"""
    n_mod = n % period
    return generator(n_mod)


def white_noise(n: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """白噪声信号"""
    rng = np.random.default_rng()
    return rng.normal(0, sigma, size=n.shape)
