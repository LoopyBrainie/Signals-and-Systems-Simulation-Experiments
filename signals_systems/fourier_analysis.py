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


def fourier_series_coeffs_rectangular(T: float, T0: float, N: int = 10) -> tuple:
    """
    计算周期矩形脉冲信号的傅里叶级数系数

    信号在一个周期内定义：
    - 当 |t| < T0 时，幅值为 1
    - 当 T0 < |t| < T/2 时，幅值为 0

    傅里叶级数系数：
    X_k = (2*T0/T) * sinc(k * 2*T0/T)
    其中 sinc(x) = sin(πx)/(πx)

    Args:
        T: 信号周期 (s)
        T0: 脉冲半宽度 (s)，即脉冲从 -T0 到 T0
        N: 计算的谐波次数 (计算 -N 到 N)

    Returns:
        k: 谐波次数数组
        X_k: 傅里叶级数系数数组
        omega_1: 基波角频率 (rad/s)
    """
    omega_1 = 2 * np.pi / T  # 基波角频率
    duty_cycle = 2 * T0 / T  # 占空比 (2*T0 因为正负都有)

    k = np.arange(-N, N + 1)
    # 使用 sinc 函数: sinc(x) = sin(πx)/(πx)
    # X_k = duty_cycle * sinc(k * duty_cycle)
    x = k * duty_cycle
    # 避免除以零
    with np.errstate(divide='ignore', invalid='ignore'):
        X_k = duty_cycle * np.where(
            x == 0,
            1.0,
            np.sin(np.pi * x) / (np.pi * x)
        )

    return k, X_k, omega_1


def fourier_series_synthesis(k: np.ndarray, X_k: np.ndarray,
                             omega_1: float, t: np.ndarray) -> np.ndarray:
    """
    根据傅里叶级数系数合成时域信号

    y(t) = Σ X_k * exp(j*k*ω₁*t)

    Args:
        k: 谐波次数数组
        X_k: 傅里叶级数系数数组
        omega_1: 基波角频率 (rad/s)
        t: 时间数组

    Returns:
        y: 合成的时域信号
    """
    t = np.asarray(t)
    y = np.zeros_like(t, dtype=complex)

    for i, k_i in enumerate(k):
        y += X_k[i] * np.exp(1j * k_i * omega_1 * t)

    return np.real(y)


def rc_lowpass_response(H0: float, tau: float, omega: np.ndarray) -> np.ndarray:
    """
    计算一阶RC低通滤波器的频率响应

    H(jω) = H0 / (1 + jω*τ)

    其中 τ = RC 是时间常数

    Args:
        H0: 直流增益
        tau: 时间常数 RC (s)
        omega: 角频率数组 (rad/s)

    Returns:
        H: 频率响应数组 (复数)
    """
    omega = np.asarray(omega)
    H = H0 / (1 + 1j * omega * tau)
    return H


def apply_fs_to_lti_system(k: np.ndarray, X_k: np.ndarray,
                           omega_1: float, tau: float) -> tuple:
    """
    将傅里叶级数系数通过LTI系统

    对于系统 H(jω)，输出系数为：
    Y_k = H(j*k*ω₁) * X_k

    对于RC低通滤波器: H(jω) = 1/(1 + jω*τ)

    Args:
        k: 谐波次数数组
        X_k: 输入傅里叶级数系数
        omega_1: 基波角频率
        tau: RC时间常数

    Returns:
        Y_k: 输出傅里叶级数系数
        H_k: 系统在各次谐波的频率响应
    """
    omega_k = k * omega_1  # 各次谐波的角频率
    H_k = rc_lowpass_response(1.0, tau, omega_k)  # 直流增益为1
    Y_k = H_k * X_k
    return Y_k, H_k
