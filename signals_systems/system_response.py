# 系统响应模块
# System Response Module

import numpy as np
from scipy import signal as sig


def lti_system_response(
    b: np.ndarray,
    a: np.ndarray,
    x: np.ndarray,
    axis: int = -1
) -> tuple:
    """
    计算 LTI 系统的响应
    使用差分方程: a[0]*y[n] + a[1]*y[n-1] + ... = b[0]*x[n] + b[1]*x[n-1] + ...
    """
    y = sig.lfilter(b, a, x, axis=axis)
    return y


def impulse_response(b: np.ndarray, a: np.ndarray, n: int) -> np.ndarray:
    """计算系统冲激响应 h[n]"""
    # 冲激信号
    x = np.zeros(n)
    x[0] = 1.0
    return lti_system_response(b, a, x)


def step_response(b: np.ndarray, a: np.ndarray, n: int) -> np.ndarray:
    """计算系统阶跃响应 s[n]"""
    x = np.ones(n)
    return lti_system_response(b, a, x)


def system_frequency_response(
    b: np.ndarray,
    a: np.ndarray,
    worN: int = 512
) -> tuple:
    """计算系统频率响应 H(e^jω)"""
    w, H = sig.freqz(b, a, worN=worN)
    return w, H


def zero_pole_plot(b: np.ndarray, a: np.ndarray, ax=None):
    """绘制系统零极点图"""
    z, p, k = sig.tf2zpk(b, a)
    if ax is None:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
    unit_circle = np.exp(1j * np.linspace(0, 2*np.pi, 100))
    ax.plot(unit_circle.real, unit_circle.imag, 'k--', linewidth=0.8)
    ax.scatter(np.real(z), np.imag(z), marker='o', s=80, facecolors='none',
               edgecolors='b', label='Zeros')
    ax.scatter(np.real(p), np.imag(p), marker='x', s=80, c='r', label='Poles')
    ax.axhline(0, color='k', linewidth=0.5)
    ax.axvline(0, color='k', linewidth=0.5)
    ax.set_xlabel('Real')
    ax.set_ylabel('Imaginary')
    ax.set_title('Zero-Pole Plot')
    ax.legend()
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    return z, p


def ss_to_tf(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert state-space representation to transfer function.

    State-space form:
        dx/dt = A*x + B*u
        y     = C*x + D*u

    Returns:
        num: Numerator polynomial coefficients (2-D array, one row per output)
        den: Denominator polynomial coefficients (1-D array)
    """
    num, den = sig.ss2tf(A, B, C, D)
    return num, den


def convolution(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """计算线性卷积"""
    return np.convolve(x, h, mode='full')


def circular_convolution(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """计算圆周卷积"""
    N = max(len(x1), len(x2))
    x1 = np.pad(x1, (0, N - len(x1)))
    x2 = np.pad(x2, (0, N - len(x2)))
    X1 = np.fft.fft(x1)
    X2 = np.fft.fft(x2)
    return np.fft.ifft(X1 * X2).real
