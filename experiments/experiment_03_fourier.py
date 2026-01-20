# 实验三：傅里叶级数和滤波
# Experiment 3: Fourier Series and Filtering

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['mathtext.fontset'] = 'stix'

from signals_systems.fourier_analysis import (
    fourier_series_coeffs_rectangular,
    fourier_series_synthesis,
    rc_lowpass_response,
    apply_fs_to_lti_system
)


def print_theoretical_proof():
    """打印理论证明：Y_k = H(k*omega_1)*X_k"""
    print("=" * 70)
    print("Part 1: Theoretical Proof: Y_k = H(k*omega_1)*X_k")
    print("=" * 70)
    print()
    print("Given:")
    print("  - Input periodic signal: x(t) with period T")
    print("  - Fourier series coefficients of x(t): X_k")
    print("  - LTI system impulse response: h(t)")
    print("  - System frequency response: H(jw) = CTFT{h(t)}")
    print("  - Output periodic signal: y(t) with same period T")
    print()
    print("Proof:")
    print("-" * 70)
    print("1. Fourier series representation of input:")
    print("   x(t) = sum[X_k * exp(j*k*w1*t)],  where w1 = 2*pi/T")
    print()
    print("2. Output of LTI system (linearity and time-invariance):")
    print("   y(t) = x(t) * h(t) = sum[X_k * (exp(j*k*w1*t) * h(t))]")
    print()
    print("3. Frequency response property:")
    print("   LTI{exp(j*k*w1*t) * h(t)} = H(j*k*w1) * exp(j*k*w1*t)")
    print("   where H(jw) = CTFT{h(t)}")
    print()
    print("4. Therefore:")
    print("   y(t) = sum[X_k * H(j*k*w1) * exp(j*k*w1*t)]")
    print()
    print("5. Compare with output Fourier series:")
    print("   y(t) = sum[Y_k * exp(j*k*w1*t)]")
    print()
    print("Conclusion:")
    print("   Y_k = H(j*k*w1) * X_k,  where w1 = 2*pi/T  [QED]")
    print()
    print("This shows that each harmonic component is scaled by the")
    print("system's frequency response at that harmonic frequency.")
    print()


def rectangular_pulse_signal(t: np.ndarray, T: float, T0: float) -> np.ndarray:
    """
    周期矩形脉冲信号

    x(t) = sum rect((t-nT)/(2T0))

    在一个周期内：
    - |t| < T0 时，幅值为 1
    - T0 < |t| < T/2 时，幅值为 0
    """
    # 将时间映射到 [-T/2, T/2]
    t_mod = ((t + T/2) % T) - T/2
    return np.where(np.abs(t_mod) < T0, 1.0, 0.0)


def plot_input_signal_and_fs(t: np.ndarray, T: float, T0: float,
                              N: int) -> plt.Figure:
    """
    绘制输入方波信号及其傅里叶级数合成
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. 原始方波信号
    ax1 = axes[0, 0]
    x_original = rectangular_pulse_signal(t, T, T0)
    ax1.plot(t, x_original, 'b-', linewidth=1.5, label='$x(t)$')
    ax1.fill_between(t, x_original, alpha=0.3)
    ax1.set_xlabel(r'Time $t$ (s)')
    ax1.set_ylabel(r'Amplitude')
    ax1.set_title(r'Input Periodic Rectangular Pulse')
    ax1.axhline(y=0, color='k', linewidth=0.5)
    ax1.axvline(x=0, color='k', linewidth=0.5, linestyle='--', alpha=0.5)
    # 添加脉冲边缘参考线
    ax1.axvline(x=-T0, color='r', linewidth=1.5, linestyle='--', alpha=0.7)
    ax1.axvline(x=T0, color='r', linewidth=1.5, linestyle='--', alpha=0.7)
    ax1.set_xlim([t[0], t[-1]])
    ax1.set_ylim([-0.1, 1.1])
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.text(0.02, 0.95, f'Period $T$ = {T} s\nPulse width $2T_0$ = {2*T0} s\nDuty cycle = {2*T0/T:.1%}',
             transform=ax1.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 2. 傅里叶级数系数 (幅度谱)
    ax2 = axes[0, 1]
    k, X_k, omega_1 = fourier_series_coeffs_rectangular(T, T0, N)
    magnitude = np.abs(X_k)

    # 只显示正频率部分 (k >= 0)
    k_pos = k[N:]  # k >= 0
    mag_pos = magnitude[N:]

    ax2.stem(k_pos, mag_pos, linefmt='b-', markerfmt='bo', basefmt='k-')
    ax2.plot(k_pos, mag_pos, 'b--', alpha=0.5)
    ax2.set_xlabel(r'Harmonic Number $k$')
    ax2.set_ylabel(r'$|X_k|$')
    ax2.set_title(r'Fourier Series Coefficients $|X_k|$')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([-1, N + 1])
    ax2.set_ylim([0, 0.3])
    ax2.axhline(y=0, color='k', linewidth=0.5)

    # 3. 不同N值下的合成信号对比
    ax3 = axes[1, 0]
    colors = plt.cm.viridis(np.linspace(0, 0.8, 5))
    N_values = [3, 5, 10, 20, 50]

    # 绘制原始信号
    ax3.plot(t, x_original, 'k-', linewidth=2, label='Original', alpha=0.5)

    for idx, n_val in enumerate(N_values):
        k_n, X_k_n, _ = fourier_series_coeffs_rectangular(T, T0, n_val)
        x_synth = fourier_series_synthesis(k_n, X_k_n, omega_1, t)
        ax3.plot(t, x_synth, color=colors[idx], linewidth=1.5,
                 label=f'$N$ = {n_val}')

    ax3.set_xlabel(r'Time $t$ (s)')
    ax3.set_ylabel(r'Amplitude')
    ax3.set_title(r'Signal Synthesis: Different $N$ Terms')
    ax3.legend(loc='upper right', ncol=2)
    ax3.set_xlim([t[0], t[-1]])
    ax3.set_ylim([-0.15, 1.15])
    ax3.grid(True, alpha=0.3)
    ax3.axhline(y=0, color='k', linewidth=0.5)
    # 添加脉冲边缘参考线
    for n in range(-1, 2):
        ax3.axvline(x=n*T - T0, color='r', linewidth=1, linestyle=':', alpha=0.4)
        ax3.axvline(x=n*T + T0, color='r', linewidth=1, linestyle=':', alpha=0.4)

    # 4. 放大视图：过渡区域
    ax4 = axes[1, 1]
    t_zoom = np.linspace(-T0 - 0.1, T0 + 0.1, 1000)
    x_zoom = rectangular_pulse_signal(t_zoom, T, T0)

    ax4.plot(t_zoom, x_zoom, 'k-', linewidth=2, label='Original', alpha=0.5)

    for idx, n_val in enumerate(N_values):
        k_n, X_k_n, _ = fourier_series_coeffs_rectangular(T, T0, n_val)
        x_synth = fourier_series_synthesis(k_n, X_k_n, omega_1, t_zoom)
        ax4.plot(t_zoom, x_synth, color=colors[idx], linewidth=1.5,
                 label=f'$N$ = {n_val}')

    ax4.set_xlabel(r'Time $t$ (s)')
    ax4.set_ylabel(r'Amplitude')
    ax4.set_title(r'Zoomed: Gibbs Phenomenon near $t = \pm T_0$')
    ax4.legend(loc='upper right')
    ax4.set_xlim([t_zoom[0], t_zoom[-1]])
    ax4.set_ylim([-0.25, 1.25])
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=0, color='k', linewidth=0.5)
    ax4.axhline(y=1, color='k', linewidth=0.5, linestyle=':')
    # 标注脉冲边缘
    ax4.axvline(x=-T0, color='r', linewidth=1.5, linestyle='--', alpha=0.7)
    ax4.axvline(x=T0, color='r', linewidth=1.5, linestyle='--', alpha=0.7)
    # 添加箭头标注
    ax4.annotate(r'$t = -T_0$', xy=(-T0, 0.5), xytext=(-T0-0.05, 0.7),
                fontsize=10, ha='right', arrowprops=dict(arrowstyle='->', color='r'))
    ax4.annotate(r'$t = T_0$', xy=(T0, 0.5), xytext=(T0+0.05, 0.7),
                fontsize=10, ha='left', arrowprops=dict(arrowstyle='->', color='r'))

    fig.suptitle(r'Part 2: Square Wave Fourier Series Analysis and Synthesis'
                 f'\n$T$ = {T} s, $T_0$ = {T0} s (Duty cycle = {2*T0/T:.1%})',
                 fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_rc_filter_and_output(T: float, T0: float, tau: float,
                               N: int) -> plt.Figure:
    """
    绘制RC低通滤波器及其对输入信号的响应
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    omega_1 = 2 * np.pi / T

    # 1. RC低通滤波器频率响应
    ax1 = axes[0, 0]
    omega = np.linspace(0, 20 * omega_1, 1000)
    H = rc_lowpass_response(1.0, tau, omega)
    H_mag = np.abs(H)
    H_phase = np.angle(H)

    ax1.semilogx(omega / omega_1, H_mag, 'b-', linewidth=2, label=r'$|H(j\omega)|$')
    ax1.set_xlabel(r'Normalized Frequency $\omega/\omega_1$')
    ax1.set_ylabel(r'Magnitude')
    ax1.set_title(r'RC Lowpass Filter Frequency Response')
    ax1.set_xlim([0.01, 20])
    ax1.set_ylim([0, 1.1])
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=1/np.sqrt(2), color='r', linestyle='--', alpha=0.5,
                label=r'$1/\sqrt{2}$ cutoff')
    ax1.axvline(x=1/(tau*omega_1), color='g', linestyle=':', alpha=0.7,
                label=f'$k = {int(1/(tau*omega_1))}$ harmonic')
    ax1.legend(loc='upper right', fontsize=9)

    ax1_twin = ax1.twinx()
    ax1_twin.semilogx(omega / omega_1, H_phase * 180 / np.pi, 'r-',
                      linewidth=1.5, label=r'$\angle H$')
    ax1_twin.set_ylabel(r'Phase (deg)', color='red')
    ax1_twin.set_ylim([-100, 10])
    ax1_twin.tick_params(axis='y', labelcolor='red')
    ax1_twin.legend(loc='lower right', fontsize=9)
    ax1.text(0.02, 0.95,
             fr'$RC$ = {tau} s' + '\n' +
             fr'$\omega_c = 1/\tau$ = {1/tau:.1f} rad/s' + '\n' +
             fr'$f_c = 1/(2\pi\tau)$ = {1/(2*np.pi*tau):.2f} Hz',
             transform=ax1.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 2. 系统在各次谐波的响应 H_k
    ax2 = axes[0, 1]
    k, X_k, _ = fourier_series_coeffs_rectangular(T, T0, N)
    Y_k, H_k = apply_fs_to_lti_system(k, X_k, omega_1, tau)

    k_pos = k[N:]  # k >= 0
    H_mag_k = np.abs(H_k)[N:]
    H_phase_k = np.angle(H_k)[N:] * 180 / np.pi

    ax2.bar(k_pos - 0.2, H_mag_k, width=0.4, color='steelblue', alpha=0.7,
            label=r'$|H_k|$')
    ax2.set_xlabel(r'Harmonic Number $k$')
    ax2.set_ylabel(r'$|H_k|$', color='steelblue')
    ax2.tick_params(axis='y', labelcolor='steelblue')
    ax2.set_title(r'System Response at Harmonics: $H_k = H(jk\omega_1)$')
    ax2.set_ylim([0, 1.1])

    ax2_twin = ax2.twinx()
    ax2_twin.plot(k_pos, H_phase_k, 'ro-', linewidth=1.5, markersize=4,
                  label=r'$\angle H_k$')
    ax2_twin.set_ylabel(r'Phase (deg)', color='red')
    ax2_twin.tick_params(axis='y', labelcolor='red')
    ax2_twin.set_ylim([-100, 10])

    ax2.grid(True, alpha=0.3, axis='y')
    ax2.axhline(y=0, color='k', linewidth=0.5)

    # 3. 输入输出傅里叶系数对比
    ax3 = axes[1, 0]
    X_mag = np.abs(X_k)[N:]
    Y_mag = np.abs(Y_k)[N:]

    width = 0.35
    x_pos = np.arange(len(k_pos))

    ax3.bar(x_pos - width/2, X_mag, width, color='steelblue', alpha=0.7,
            label=r'$|X_k|$ (input)')
    ax3.bar(x_pos + width/2, Y_mag, width, color='darkorange', alpha=0.7,
            label=r'$|Y_k|$ (output)')
    ax3.set_xlabel(r'Harmonic Number $k$')
    ax3.set_ylabel(r'Magnitude')
    ax3.set_title(r'FS Coefficients: Input $|X_k|$ vs Output $|Y_k|$')
    ax3.set_xticks(x_pos[::2])  # 每隔一个显示
    ax3.set_xticklabels(k_pos[::2])
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.axhline(y=0, color='k', linewidth=0.5)

    # 4. 输入输出信号对比
    ax4 = axes[1, 1]
    t = np.linspace(-1.5 * T, 1.5 * T, 2000)

    # 原始输入信号
    x_original = rectangular_pulse_signal(t, T, T0)
    ax4.plot(t, x_original, 'b-', linewidth=2, label='$x(t)$ original', alpha=0.5)

    # 合成输入信号 (使用N项)
    x_synth = fourier_series_synthesis(k, X_k, omega_1, t)
    ax4.plot(t, x_synth, 'b--', linewidth=1.5, label=f'$x_N(t)$ ($N$={N})')

    # 合成输出信号
    y_synth = fourier_series_synthesis(k, Y_k, omega_1, t)
    ax4.plot(t, y_synth, 'r-', linewidth=2, label=f'$y(t)$ output')

    ax4.set_xlabel(r'Time $t$ (s)')
    ax4.set_ylabel(r'Amplitude')
    ax4.set_title(r'Input vs Output Signal (Lowpass Filtering Effect)')
    ax4.legend(loc='upper right')
    ax4.set_xlim([t[0], t[-1]])
    ax4.set_ylim([-0.1, 1.1])
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=0, color='k', linewidth=0.5)
    # 添加脉冲边缘参考线
    for n in range(-1, 2):
        ax4.axvline(x=n*T - T0, color='gray', linewidth=1, linestyle=':', alpha=0.5)
        ax4.axvline(x=n*T + T0, color='gray', linewidth=1, linestyle=':', alpha=0.5)

    fig.suptitle(r'Part 3: RC Lowpass Filter Response to Square Wave'
                 f'\n$T$ = {T} s, $T_0$ = {T0} s, $RC$ = {tau} s',
                 fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def print_calculations(T: float, T0: float, tau: float, N: int):
    """打印详细的计算结果"""
    omega_1 = 2 * np.pi / T

    print("\n" + "=" * 70)
    print("Part 2: Square Wave Fourier Series Calculations")
    print("=" * 70)
    print(f"\nParameters:")
    print(f"  Period T = {T} s")
    print(f"  Pulse half-width T0 = {T0} s")
    print(f"  Pulse width = 2T0 = {2*T0} s")
    print(f"  Duty cycle = 2T0/T = {2*T0/T:.1%}")
    print(f"  Fundamental frequency f1 = 1/T = {1/T:.2f} Hz")
    print(f"  Fundamental angular frequency w1 = {omega_1:.4f} rad/s")

    print(f"\nFourier Series Coefficients:")
    print(f"  X_k = (2T0/T) * sinc(k * 2T0/T)")
    print(f"  X_k = {2*T0/T:.4f} * sinc(k * {2*T0/T:.4f})")
    print()
    print(f"  k      | X_k (real)     | |X_k|")
    print(f"  " + "-" * 35)

    k, X_k, _ = fourier_series_coeffs_rectangular(T, T0, N)
    for i in range(len(k)):
        print(f"  {k[i]:+3d}    | {X_k[i].real:+.6f}      | {np.abs(X_k[i]):.6f}")

    print("\n" + "=" * 70)
    print("Part 3: RC Lowpass Filter Calculations")
    print("=" * 70)
    print(f"\nRC Lowpass Filter:")
    print(f"  H(jw) = 1 / (1 + jw*RC)")
    print(f"  Time constant tau = RC = {tau} s")
    print(f"  Cutoff frequency fc = 1/(2*pi*tau) = {1/(2*np.pi*tau):.4f} Hz")
    print(f"  Cutoff angular frequency wc = 1/tau = {1/tau:.4f} rad/s")

    print(f"\nSystem Response at Harmonics:")
    print(f"  H(j*k*w1) = 1 / (1 + j*k*w1*tau)")
    print()
    print(f"  k   | w = k*w1 (rad/s) | |H(jw)|    | angle H(jw) (deg)")
    print(f"  " + "-" * 55)

    Y_k, H_k = apply_fs_to_lti_system(k, X_k, omega_1, tau)
    for i in range(len(k)):
        omega_k = k[i] * omega_1
        mag = np.abs(H_k[i])
        phase = np.angle(H_k[i]) * 180 / np.pi
        print(f"  {k[i]:+3d} | {omega_k:+.4f}        | {mag:.6f}   | {phase:+.2f}")

    print(f"\nOutput Fourier Series Coefficients:")
    print(f"  Y_k = H(j*k*w1) * X_k")
    print()
    print(f"  k   | X_k            | H_k           | Y_k = H_k * X_k")
    print(f"  " + "-" * 65)

    for i in range(len(k)):
        real_part = H_k[i].real
        imag_part = H_k[i].imag
        sign = '+' if imag_part >= 0 else ''
        print(f"  {k[i]:+3d} | {X_k[i]:+.6f}      | {real_part:+.4f}{sign}{imag_part:+.4f}j | {Y_k[i]:+.6f}")


def run_all():
    """运行实验三的所有部分"""
    from pathlib import Path

    # 输出目录
    output_dir = Path(__file__).parent.parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    # 参数设置
    T = 1.0       # 周期 (s)
    T0 = T / 4    # 脉冲半宽度: T0/T = 1/4, 所以占空比 = 2T0/T = 1/2 = 50%
    tau = 0.1     # RC时间常数 (s)
    N = 20        # 傅里叶级数项数
    omega_1 = 2 * np.pi / T  # 基波角频率

    print("=" * 70)
    print("Experiment 3: Fourier Series and Filtering")
    print("=" * 70)

    # Part 1: 理论证明
    print_theoretical_proof()

    # Part 2 & 3: 计算
    print_calculations(T, T0, tau, N)

    # 时间轴 (显示3个周期)
    t = np.linspace(-1.5 * T, 1.5 * T, 2000)

    # Part 2: 方波信号的傅里叶级数分析和合成
    print("\n" + "=" * 70)
    print("Generating plots...")
    print("=" * 70)

    fig1 = plot_input_signal_and_fs(t, T, T0, N)
    output_path1 = output_dir / "experiment_03_square_wave_fs.png"
    fig1.savefig(output_path1, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Figure saved: {output_path1}")
    plt.close(fig1)

    # Part 3: RC低通滤波器响应
    fig2 = plot_rc_filter_and_output(T, T0, tau, N)
    output_path2 = output_dir / "experiment_03_rc_filter_response.png"
    fig2.savefig(output_path2, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Figure saved: {output_path2}")
    plt.close(fig2)

    print("\n" + "=" * 70)
    print("Conclusions:")
    print("=" * 70)
    print("1. The Fourier series of a periodic rectangular pulse is:")
    print(f"   X_k = (2T0/T) * sinc(k * 2T0/T) = {2*T0/T:.4f} * sinc(k/{N})")
    print("2. The sinc envelope causes higher harmonics to decay as 1/k")
    print("3. The RC lowpass filter attenuates high-frequency harmonics:")
    print(f"   |H(j*k*w1)| = 1/sqrt(1 + (k*w1*tau)^2)")
    print(f"   At k = 10: |H| = {1/np.sqrt(1 + (10*omega_1*tau)**2):.4f}")
    print("4. This filtering effect causes the output signal to become")
    print("   smoother (less sharp edges) compared to the input.")
    print("5. The output waveform has reduced overshoot and slower rise time")

    print("\nExperiment 3 completed!")


if __name__ == "__main__":
    run_all()
