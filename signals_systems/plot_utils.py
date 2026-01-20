# 绘图工具模块
# Plotting Utilities Module

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import Optional, List


def setup_plot(
    title: str = "",
    xlabel: str = "n",
    ylabel: str = "x[n]",
    figsize: tuple = (10, 6)
) -> tuple:
    """设置绘图参数"""
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    return fig, ax


def plot_signal(
    n: np.ndarray,
    x: np.ndarray,
    title: str = "Signal",
    xlabel: str = "n",
    ylabel: str = "x[n]",
    figsize: tuple = (10, 6),
    show_stems: bool = True
) -> Figure:
    """绘制离散信号"""
    fig, ax = plt.subplots(figsize=figsize)

    if show_stems:
        ax.stem(n, x, linefmt='b-', markerfmt='bo', basefmt='k-')
    else:
        ax.plot(n, x, 'b-', linewidth=1.5)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.axvline(x=0, color='k', linewidth=0.5)

    plt.tight_layout()
    return fig


def plot_continuous_signal(
    t: np.ndarray,
    x: np.ndarray,
    title: str = "Continuous Signal",
    xlabel: str = "t",
    ylabel: str = "x(t)",
    figsize: tuple = (10, 6)
) -> Figure:
    """绘制连续时间信号"""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(t, x, 'b-', linewidth=1.5)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.axvline(x=0, color='k', linewidth=0.5)
    plt.tight_layout()
    return fig


def plot_magnitude_phase(
    freq: np.ndarray,
    magnitude: np.ndarray,
    phase: np.ndarray = None,
    title: str = "Frequency Response",
    figsize: tuple = (12, 6)
) -> Figure:
    """绘制幅度谱和相位谱"""
    fig, axes = plt.subplots(2, 1, figsize=figsize)

    # 幅度谱
    axes[0].stem(freq, magnitude, linefmt='b-', markerfmt='bo', basefmt='k-')
    axes[0].set_ylabel('Magnitude')
    axes[0].set_title(f'{title} - Magnitude')
    axes[0].grid(True, alpha=0.3)

    # 相位谱
    if phase is not None:
        axes[1].stem(freq, phase, linefmt='r-', markerfmt='ro', basefmt='k-')
        axes[1].set_ylabel('Phase (rad)')
        axes[1].set_xlabel('Frequency (rad)')
        axes[1].set_title(f'{title} - Phase')
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_frequency_response(
    w: np.ndarray,
    H: np.ndarray,
    title: str = "Frequency Response",
    figsize: tuple = (12, 8)
) -> Figure:
    """绘制系统频率响应 (幅度和相位)"""
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    magnitude = np.abs(H)
    phase = np.angle(H)

    # 幅度 (线性)
    axes[0, 0].plot(w, magnitude, 'b-')
    axes[0, 0].set_ylabel('Magnitude')
    axes[0, 0].set_title(f'{title} - Magnitude (Linear)')
    axes[0, 0].grid(True, alpha=0.3)

    # 幅度 (dB)
    axes[0, 1].plot(w, 20 * np.log10(magnitude + 1e-10), 'b-')
    axes[0, 1].set_ylabel('Magnitude (dB)')
    axes[0, 1].set_title(f'{title} - Magnitude (dB)')
    axes[0, 1].grid(True, alpha=0.3)

    # 相位
    axes[1, 0].plot(w, phase, 'r-')
    axes[1, 0].set_ylabel('Phase (rad)')
    axes[1, 0].set_xlabel('Frequency (rad)')
    axes[1, 0].set_title(f'{title} - Phase')
    axes[1, 0].grid(True, alpha=0.3)

    # 极坐标图
    axes[1, 1].plot(H.real, H.imag, 'b-')
    axes[1, 1].set_xlabel('Real')
    axes[1, 1].set_ylabel('Imaginary')
    axes[1, 1].set_title(f'{title} - H(e^{{jω}})')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_aspect('equal')

    plt.tight_layout()
    return fig


def plot_comparison(
    n: np.ndarray,
    signals: List[tuple],
    title: str = "Signal Comparison",
    figsize: tuple = (12, 8)
) -> Figure:
    """绘制多个信号对比"""
    fig, ax = plt.subplots(figsize=figsize)

    colors = ['b', 'r', 'g', 'm', 'c', 'y', 'k']
    for i, (label, data, color) in enumerate(signals):
        color = colors[i % len(colors)]
        ax.stem(n, data, linefmt=f'{color}-', markerfmt=f'{color}o',
                basefmt='k-', label=label)

    ax.set_title(title)
    ax.set_xlabel('n')
    ax.set_ylabel('Amplitude')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def save_figure(fig: Figure, filename: str, formats: List[str] = ['png', 'pdf']) -> None:
    """保存图像到多种格式"""
    for fmt in formats:
        filepath = Path(filename).with_suffix(f'.{fmt}')
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
