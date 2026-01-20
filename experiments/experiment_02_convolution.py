# 实验二：卷积的数值计算
# Experiment 2: Numerical Computation of Convolution

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['mathtext.fontset'] = 'stix'


def analytical_convolution(t: np.ndarray) -> np.ndarray:
    """
    解析法计算卷积 y_a(t) = x_a(t) * h_a(t)

    其中:
    - x_a(t) = u(t) - u(t-1) (矩形脉冲，0到1秒)
    - h_a(t) = e^(-t) * u(t) (指数衰减)

    解析解:
    - t < 0: y_a(t) = 0
    - 0 <= t < 1: y_a(t) = 1 - e^(-t)
    - t >= 1: y_a(t) = 1 - e^(-1)

    Returns:
        卷积结果数组
    """
    y = np.zeros_like(t, dtype=float)
    mask_0_to_1 = (t >= 0) & (t < 1)
    mask_t_ge_1 = t >= 1

    y[mask_0_to_1] = 1 - np.exp(-t[mask_0_to_1])
    y[mask_t_ge_1] = 1 - np.exp(-1)

    return y


def numerical_convolution(x: np.ndarray, h: np.ndarray, Ts: float) -> tuple:
    """
    数值法计算卷积

    y[n] = Ts * (x[n] * h[n])

    Args:
        x: 离散信号 x[n] = x_a(n*Ts)
        h: 离散信号 h[n] = h_a(n*Ts)
        Ts: 采样间隔 (s)

    Returns:
        (t, y): 时间数组和卷积结果
    """
    # 线性卷积
    conv_full = np.convolve(x, h, mode='full')
    # 乘以 Ts
    conv_scaled = Ts * conv_full
    # 时间轴
    n = np.arange(len(conv_scaled))
    t = n * Ts
    return t, conv_scaled


def continuous_signal_xa(t: np.ndarray) -> np.ndarray:
    """
    连续信号 x_a(t) = u(t) - u(t-1)
    矩形脉冲，宽度为1秒
    """
    return np.where((t >= 0) & (t < 1), 1.0, 0.0)


def continuous_signal_ha(t: np.ndarray) -> np.ndarray:
    """
    连续信号 h_a(t) = e^(-t) * u(t)
    指数衰减
    """
    return np.where(t >= 0, np.exp(-t), 0.0)


def discretize_signal(xa_func, t: np.ndarray) -> np.ndarray:
    """
    将连续信号离散化
    """
    return xa_func(t)


def compute_errors(t_analytical: np.ndarray, y_analytical: np.ndarray,
                   t_numerical: np.ndarray, y_numerical: np.ndarray) -> dict:
    """
    计算数值解与解析解之间的误差

    通过插值将数值解插值到解析解的时间点上，然后计算误差
    """
    from scipy.interpolate import interp1d

    # 创建插值函数
    interp_func = interp1d(t_numerical, y_numerical, kind='linear',
                           bounds_error=False, fill_value=0)

    # 在解析解的时间点上插值
    y_numerical_interp = interp_func(t_analytical)

    # 计算误差
    absolute_error = np.abs(y_analytical - y_numerical_interp)
    # 相对误差（避免除以0）
    y_abs = np.abs(y_analytical)
    y_abs_safe = np.where(y_abs != 0, y_abs, 1.0)  # 避免除以0
    relative_error = absolute_error / y_abs_safe
    relative_error = np.where(y_abs != 0, relative_error, 0)

    # 均方根误差
    rmse = np.sqrt(np.mean(absolute_error ** 2))

    # 最大误差
    max_error = np.max(absolute_error)

    return {
        'absolute_error': absolute_error,
        'relative_error': relative_error,
        'rmse': rmse,
        'max_error': max_error
    }


def plot_comparison(Ts_list: list[float], t_start: float, t_end: float) -> plt.Figure:
    """
    绘制不同采样间隔下数值卷积与解析解的对比图

    Args:
        Ts_list: 采样间隔列表 (s)
        t_start: 起始时间 (s)
        t_end: 结束时间 (s)

    Returns:
        matplotlib figure object
    """
    n_plots = len(Ts_list) + 1
    fig, axes = plt.subplots(n_plots, 1, figsize=(12, 3.5 * n_plots))
    if len(Ts_list) == 1:
        axes = [axes[0], axes[1]]

    # 解析解的时间轴（高分辨率）
    t_analytical = np.linspace(t_start, t_end, 5000)
    y_analytical = analytical_convolution(t_analytical)

    # 绘制原始信号和解析解
    xa = continuous_signal_xa(t_analytical)
    ha = continuous_signal_ha(t_analytical)

    axes[0].plot(t_analytical, xa, 'b-', linewidth=1.5, label=r'$x_a(t) = u(t) - u(t-1)$')
    axes[0].plot(t_analytical, ha, 'r--', linewidth=1.5, label=r'$h_a(t) = e^{-t}u(t)$')
    axes[0].plot(t_analytical, y_analytical, 'g-', linewidth=2, label=r'$y_a(t) = x_a(t) * h_a(t)$')
    axes[0].set_xlabel(r'Time $t$ (s)')
    axes[0].set_ylabel(r'Amplitude')
    axes[0].set_title(r'Signals and Analytical Convolution Result')
    axes[0].legend(loc='right')
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0, color='k', linewidth=0.5)
    axes[0].set_xlim([t_start, t_end])
    axes[0].set_ylim([-0.1, 1.2])

    # 存储误差用于最后的对比图
    error_data = {}

    # 绘制不同采样间隔的数值解
    for idx, Ts in enumerate(Ts_list):
        ax = axes[idx + 1]

        # 离散时间轴
        n = np.arange(0, int((t_end - t_start) / Ts) + 1)
        t_disc = n * Ts

        # 离散化信号
        x_disc = discretize_signal(continuous_signal_xa, t_disc)
        h_disc = discretize_signal(continuous_signal_ha, t_disc)

        # 数值卷积
        t_conv, y_conv = numerical_convolution(x_disc, h_disc, Ts)

        # 计算误差（限制在t_end范围内）
        mask = t_conv <= t_end
        t_conv_masked = t_conv[mask]
        y_conv_masked = y_conv[mask]

        # 插值到解析解时间点计算误差
        errors = compute_errors(t_analytical, y_analytical,
                                t_conv_masked, y_conv_masked)
        error_data[Ts] = errors

        # 绘制
        ax.plot(t_analytical, y_analytical, 'b-', linewidth=1.5,
                label=r'Analytical', alpha=0.7)
        ax.stem(t_conv_masked, y_conv_masked, linefmt='r-', markerfmt='ro',
                basefmt='k-', label=r'Numerical ($T_s=$' + f'{Ts})')

        ax.set_xlabel(r'Time $t$ (s)')
        ax.set_ylabel(r'Amplitude')
        ax.set_title(f'Numerical Convolution: $T_s = {Ts}$ s  '
                     f'(RMSE = {errors["rmse"]:.6f})')
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='k', linewidth=0.5)
        ax.set_xlim([t_start, t_end])
        ax.set_ylim([-0.1, 1.1])

    fig.suptitle(r'Convolution Numerical Computation: $x_a(t) = u(t) - u(t-1)$, '
                 r'$h_a(t) = e^{-t}u(t)$',
                 fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    return fig, error_data


def plot_error_comparison(Ts_list: list[float], error_data: dict,
                          t_start: float, t_end: float) -> plt.Figure:
    """
    绘制不同采样间隔下的误差对比图
    """
    fig, ax = plt.subplots(figsize=(12, 4))

    t_analytical = np.linspace(t_start, t_end, 5000)

    # 解析解
    y_analytical = analytical_convolution(t_analytical)

    colors = plt.cm.viridis(np.linspace(0, 0.8, len(Ts_list)))

    for idx, Ts in enumerate(Ts_list):
        from scipy.interpolate import interp1d

        # 离散时间轴
        t_numerical = np.arange(0, t_end + Ts, Ts)

        # 离散化信号
        x_disc = discretize_signal(continuous_signal_xa, t_numerical)
        h_disc = discretize_signal(continuous_signal_ha, t_numerical)

        # 数值卷积（使用足够的时间范围）
        t_conv, y_conv = numerical_convolution(x_disc, h_disc, Ts)

        # 限制在t_end范围内
        mask = t_conv <= t_end
        t_conv_masked = t_conv[mask]
        y_conv_masked = y_conv[mask]

        # 插值数值解到解析解时间点
        interp_func = interp1d(t_conv_masked, y_conv_masked, kind='linear',
                               bounds_error=False, fill_value=0)
        y_num_interp = interp_func(t_analytical)

        abs_error = np.abs(y_analytical - y_num_interp)

        ax.semilogy(t_analytical, abs_error, color=colors[idx],
                    linewidth=1.5, label=f'$T_s = {Ts}$ s')

    ax.set_xlabel(r'Time $t$ (s)')
    ax.set_ylabel(r'Absolute Error (log scale)')
    ax.set_title('Absolute Error: Numerical vs Analytical Solution')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([t_start, t_end])

    plt.tight_layout()
    return fig


def run_all():
    """运行实验二的所有部分"""
    from pathlib import Path

    # 输出目录
    output_dir = Path(__file__).parent.parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    # 参数设置
    Ts_list = [1.0, 0.5, 0.2, 0.1]  # 不同的采样间隔 (s)
    t_start = 0.0    # 起始时间 (s) - 符合题目要求
    t_end = 10.0     # 结束时间 (s)

    print("=" * 70)
    print("Experiment 2: Numerical Computation of Convolution")
    print("=" * 70)

    # 打印解析解信息
    print("\n" + "-" * 50)
    print("Part 1: Analytical Solution")
    print("-" * 50)
    print("Signals:")
    print("  x_a(t) = u(t) - u(t-1)  (rectangular pulse, 0 < t < 1)")
    print("  h_a(t) = e^(-t) * u(t)  (exponential decay)")
    print("\nAnalytical convolution result:")
    print("  y_a(t) = 0                      , t < 0")
    print("  y_a(t) = 1 - e^(-t)            , 0 <= t < 1")
    print("  y_a(t) = 1 - e^(-1) ≈ 0.6321   , t >= 1")
    print(f"\nFinal value (t -> infinity): y_a(t) -> {1 - np.exp(-1):.4f}")

    # 打印数值计算信息
    print("\n" + "-" * 50)
    print("Part 2: Numerical Computation")
    print("-" * 50)
    print(f"Time range: {t_start} < t < {t_end} s")
    print(f"Sampling intervals: {Ts_list} s")

    for Ts in Ts_list:
        n_samples = int((t_end - t_start) / Ts) + 1
        print(f"  Ts = {Ts:.1f}s: N = {n_samples:4d} samples")

    # 对比图
    fig, error_data = plot_comparison(Ts_list, t_start, t_end)
    output_path = output_dir / "experiment_02_convolution_comparison.png"
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\nFigure saved: {output_path}")
    plt.close(fig)

    # 误差对比图
    fig_err = plot_error_comparison(Ts_list, error_data, t_start, t_end)
    output_path_err = output_dir / "experiment_02_convolution_errors.png"
    fig_err.savefig(output_path_err, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Figure saved: {output_path_err}")
    plt.close(fig_err)

    # 打印误差统计
    print("\n" + "-" * 50)
    print("Error Analysis (RMSE and Max Error)")
    print("-" * 50)
    print(f"{'Ts (s)':<10} {'RMSE':<15} {'Max Error':<15}")
    print("-" * 40)
    for Ts in Ts_list:
        errors = error_data[Ts]
        print(f"{Ts:<10.1f} {errors['rmse']:<15.6f} {errors['max_error']:<15.6f}")

    print("\n" + "-" * 50)
    print("Conclusions:")
    print("-" * 50)
    print("1. As Ts decreases (sampling interval gets smaller),")
    print("   the numerical approximation improves (RMSE decreases).")
    print("2. The error is largest near t=0 and t=1 (transition regions).")
    print("3. For t >= 1, both numerical and analytical solutions approach")
    print("   the constant value 1 - e^(-1) ≈ 0.6321.")

    print("\nExperiment completed!")


if __name__ == "__main__":
    run_all()
