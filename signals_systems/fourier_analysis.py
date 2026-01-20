# 傅里叶分析模块
# Fourier Analysis Module

import numpy as np
from scipy import signal as sig


def dft(x: np.ndarray) -> np.ndarray:
    """离散傅里叶变换 (DFT)"""
    N = len(x)
    n = np.arange(N)
    k = n.reshape(-1, 1)
    W = np.exp(-2j * np.pi * k * n / N)
    return np.dot(W, x)


def idft(X: np.ndarray) -> np.ndarray:
    """逆离散傅里叶变换 (IDFT)"""
    N = len(X)
    n = np.arange(N)
    k = n.reshape(-1, 1)
    W = np.exp(2j * np.pi * k * n / N)
    return np.dot(W, X) / N


def fft(x: np.ndarray) -> np.ndarray:
    """快速傅里叶变换 (FFT) - 使用 numpy 实现"""
    N = len(x)
    if N <= 16:
        return dft(x)
    if N % 2 != 0:
        return dft(x)  # 回退到 DFT

    even_fft = fft(x[::2])
    odd_fft = fft(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N) / N)
    return np.concatenate([even_fft + factor[:N//2] * odd_fft,
                           even_fft + factor[N//2:] * odd_fft])


def fftfreq(n: int, d: float = 1.0) -> np.ndarray:
    """生成 FFT 频率轴"""
    return np.fft.fftfreq(n, d)


def magnitude_spectrum(x: np.ndarray, d: float = 1.0) -> tuple:
    """计算幅度谱"""
    X = np.fft.fft(x)
    freq = np.fft.fftfreq(len(x), d)
    magnitude = np.abs(X)
    return freq, magnitude


def phase_spectrum(x: np.ndarray, d: float = 1.0) -> tuple:
    """计算相位谱"""
    X = np.fft.fft(x)
    freq = np.fft.fftfreq(len(x), d)
    phase = np.angle(X)
    return freq, phase


def ctft(x: np.ndarray, t: np.ndarray) -> tuple:
    """连续时间傅里叶变换 (CTFT)"""
    dt = t[1] - t[0]
    f = np.fft.fftshift(np.fft.fftfreq(len(t), dt))
    X = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x))) * dt
    return f, X


def stft(
    x: np.ndarray,
    fs: float = 1.0,
    window: str = 'hann',
    nperseg: int = 256,
    noverlap: int = None
) -> tuple:
    """短时傅里叶变换 (STFT)"""
    f, t, Zxx = sig.stft(x, fs=fs, window=window,
                         nperseg=nperseg, noverlap=noverlap)
    return f, t, np.abs(Zxx)
