# 实验一：正弦信号的抽样
# Experiment 1: Sampling of Sinusoidal Signal

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['mathtext.fontset'] = 'stix'


def plot_all_sampling(f: float, fs_list: list[float],
                      t_start: float, t_end: float) -> plt.Figure:
    """
    绘制所有抽样频率的对比图

    Args:
        f: 信号频率 (Hz)
        fs_list: 抽样频率列表 (Hz)
        t_start: 起始时间 (s)
        t_end: 结束时间 (s)

    Returns:
        matplotlib figure object
    """
    n_subplots = len(fs_list)
    fig, axes = plt.subplots(n_subplots, 1, figsize=(10, 2.3 * n_subplots))
    if n_subplots == 1:
        axes = [axes]

    # 连续信号 (高分辨率)
    t_cont = np.linspace(t_start, t_end, 2000)
    x_cont = np.sin(2 * np.pi * f * t_cont)

    for ax, fs in zip(axes, fs_list):
        Ts = 1 / fs
        n = np.arange(0, int((t_end - t_start) / Ts) + 1)
        t_samples = n * Ts + t_start
        x_samples = np.sin(2 * np.pi * f * t_samples)

        # 绘制连续信号
        ax.plot(t_cont, x_cont, 'b-', linewidth=1.5,
                label=rf'$x_1(t)$', alpha=0.7)

        # 绘制抽样信号
        markerline, stemlines, _ = ax.stem(
            t_samples, x_samples,
            linefmt='r-', markerfmt='ro', basefmt='k-'
        )
        plt.setp(stemlines, linewidth=1.2)
        plt.setp(markerline, markersize=6, markerfacecolor='white', markeredgewidth=1.5)

        ax.set_xlabel(r'Time $t$ (s)')
        ax.set_ylabel(r'Amplitude')
        ax.set_title(f'$f_s = {fs}$ Hz  ($T_s = {Ts:.4f}$ s,  $N = {len(n)}$)')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim([t_start, t_end])
        ax.set_ylim([-1.3, 1.3])
        ax.axhline(y=0, color='k', linewidth=0.5)

        # 状态提示
        nyquist = fs / 2
        status = "OK" if nyquist > f else "ALIASING!"
        color = 'lightgreen' if nyquist > f else 'lightcoral'
        ax.text(0.98, 0.95, f'Nyquist: {nyquist:.0f}Hz  |  {status}',
                transform=ax.transAxes, fontsize=9, verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.7))

    fig.suptitle(r'Sinusoidal Signal Sampling: $x_1(t)=\sin(2\pi \cdot 10 \cdot t)$'
                 f'  (0 < t < {t_end} s)', fontsize=12, fontweight='bold', y=0.98)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def run_all():
    """运行实验一的所有部分"""
    from pathlib import Path

    # 输出目录
    output_dir = Path(__file__).parent.parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    # 参数设置
    f = 10  # 信号频率 (Hz)
    fs_list = [40, 20, 30, 50]  # 抽样频率 (Hz)
    t_start = 0.0  # 起始时间 (s)
    t_end = 0.2  # 结束时间 (s)

    print("=" * 60)
    print("Experiment 1: Sampling of Sinusoidal Signal")
    print("=" * 60)

    print(f"\nSignal: $x_1(t) = \\sin(2\\pi \\cdot {f} \\cdot t)$")
    print(f"  - Frequency: {f} Hz")
    print(f"  - Time range: {t_start} < t < {t_end} s")

    print(f"\nSampling Parameters:")
    for fs in fs_list:
        Ts = 1 / fs
        n_samples = int((t_end - t_start) / Ts) + 1
        nyquist = fs / 2
        status = "OK" if nyquist > f else "ALIASING!"
        print(f"  fs = {fs:2d} Hz: Ts = {Ts:.4f}s,  N = {n_samples:2d},  "
              f"Nyquist = {nyquist:.0f}Hz -> {status}")

    # 绘制所有抽样频率的对比图
    fig = plot_all_sampling(f, fs_list, t_start, t_end)
    output_path = output_dir / "experiment_01_sampling.png"
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\nFigure saved: {output_path}")
    plt.close(fig)

    print("\nExperiment completed!")


if __name__ == "__main__":
    run_all()
