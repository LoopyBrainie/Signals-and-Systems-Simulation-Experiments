# Experiment 7: State-Space Representation from Transfer Function

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['mathtext.fontset'] = 'stix'

from scipy import signal
from scipy.linalg import eig
import sympy as sp
from pathlib import Path

from signals_systems.system_response import ss_to_tf


def analyze_transfer_function():
    """
    Analyze transfer function H(s) = s / (s^2 + 3s + 2)

    Returns:
        num: Numerator polynomial coefficients
        den: Denominator polynomial coefficients
        sys: Transfer function system object
    """
    # H(s) = s / (s^2 + 3s + 2)
    # Numerator: s = 0*s^2 + 1*s + 0
    # Denominator: s^2 + 3s + 2

    num = [0, 1, 0]  # s coefficient: s^1
    den = [1, 3, 2]  # s^2 + 3s + 2

    sys = signal.TransferFunction(num, den)

    return num, den, sys


def compute_poles_and_zeros(num, den):
    """
    Compute system poles and zeros

    Poles: values that make denominator zero (s^2 + 3s + 2 = 0)
    Zeros: values that make numerator zero (s = 0)
    """
    # Use tf2zpk to compute zeros and poles
    zeros, poles, gain = signal.tf2zpk(num, den)

    # Or use roots directly to compute poles
    poles_direct = np.roots(den)

    return zeros, poles, poles_direct, gain


def transfer_function_to_ss(num, den):
    """
    Convert transfer function to state-space model

    H(s) = Y(s)/U(s) = s / (s^2 + 3s + 2)

    Standard form:
        dx/dt = A*x + B*u
        y = C*x + D*u

    Using signal.tf2ss for conversion
    """
    A, B, C, D = signal.tf2ss(num, den)

    return A, B, C, D


def state_space_to_transfer_function(A, B, C, D):
    """
    Convert state-space model back to transfer function (inverse transform).

    State-space form:
        dx/dt = A*x + B*u
        y     = C*x + D*u

    Uses H(s) = C*(sI - A)^{-1}*B + D to recover the transfer function.

    Returns:
        num: Recovered numerator polynomial coefficients
        den: Recovered denominator polynomial coefficients
    """
    num, den = ss_to_tf(A, B, C, D)

    return num, den


def compute_eigenvalues(A):
    """
    Compute eigenvalues of matrix A

    Eigenvalues satisfy: det(lambda*I - A) = 0
    """
    eigenvalues, eigenvectors = np.linalg.eig(A)

    return eigenvalues, eigenvectors


def symbolic_computation():
    """
    使用 SymPy 进行符号计算（类似 MATLAB symbolic toolbox）

    求解:
    1. 系统函数的极点: roots of D(s) = 0
    2. 矩阵 A 的特征值: det(λI - A) = 0
    """
    print("\n" + "=" * 70)
    print("MATLAB-like Symbolic Computation using SymPy")
    print("=" * 70)

    # 定义符号变量
    s = sp.symbols('s')

    # ========================================
    # Part 1: 符号计算极点
    # ========================================
    print("\n" + "-" * 70)
    print("Part 1: Symbolic Computation of Poles")
    print("-" * 70)

    # 系统函数 D(s) = s^2 + 3s + 2
    D_s = s**2 + 3*s + 2
    print(f"\nDenominator polynomial: D(s) = {sp.expand(D_s)}")

    # 求解 D(s) = 0
    poles_sym = sp.solve(sp.Eq(D_s, 0), s)
    print(f"Poles (roots of D(s)=0): {poles_sym}")

    # 因式分解
    print(f"\nFactorization: D(s) = {sp.factor(D_s)}")

    # 验证
    print(f"\nVerification:")
    for p in poles_sym:
        print(f"  D({p}) = {D_s.subs(s, p)} = {float(D_s.subs(s, p))}")

    # ========================================
    # Part 2: 符号计算特征值
    # ========================================
    print("\n" + "-" * 70)
    print("Part 2: Symbolic Computation of Eigenvalues of A")
    print("-" * 70)

    # 定义矩阵 A (使用 sympy)
    A_sym = sp.Matrix([[-3, -2], [1, 0]])
    print(f"\nMatrix A:")
    sp.pprint(A_sym)

    # 计算特征值
    lambda_sym = A_sym.eigenvals()
    print(f"\nEigenvalues (symbolic): {lambda_sym}")

    # 计算特征值（数值）
    lambda_numeric = A_sym.eigenvals()
    print(f"\nEigenvalues as roots of det(λI - A) = 0:")

    # 计算特征多项式
    lam = sp.symbols('lam')
    char_poly = sp.det(lam*sp.eye(2) - A_sym)
    print(f"  Characteristic polynomial: det(λI - A) = {sp.expand(char_poly)}")

    # 求解特征方程
    eigenvalues_sym = sp.solve(sp.Eq(char_poly, 0), lam)
    print(f"  Eigenvalues: {eigenvalues_sym}")

    # ========================================
    # Part 3: 状态空间推导（符号）
    # ========================================
    print("\n" + "-" * 70)
    print("Part 3: Derivation of State-Space from Transfer Function")
    print("-" * 70)

    # 定义输入输出
    u = sp.Function('u')(s)
    x1, x2 = sp.symbols('x1 x2')
    X = sp.Matrix([x1, x2])

    # 对于 H(s) = s/(s^2+3s+2) = Y(s)/U(s)
    # 可以写成: (s^2+3s+2)Y(s) = sU(s)
    # 拉普拉斯逆变换: y'' + 3y' + 2y = u'
    #
    # 选取状态变量: x1 = y, x2 = y' = x1'
    # 则: x1' = x2
    #     x2' = y'' = -3y' - 2y + u' = -3x2 - 2x1 + u'
    #     y = x1

    print("\nTransfer function: H(s) = s / (s^2 + 3s + 2)")
    print("\nDerivation:")
    print("  H(s) = Y(s)/U(s) = s / (s^2 + 3s + 2)")
    print("  => (s^2 + 3s + 2)Y(s) = sU(s)")
    print("  => y''(t) + 3y'(t) + 2y(t) = u'(t)")
    print("\nChoose state variables:")
    print("  x1 = y(t),  x2 = y'(t) = x1'(t)")
    print("\nState equations:")
    print("  x1' = x2")
    print("  x2' = -2x1 - 3x2 + u'")
    print("  y   = x1")

    # 构造状态空间
    A_ss = sp.Matrix([[0, 1], [-2, -3]])
    B_ss = sp.Matrix([[0], [1]])

    print(f"\nResulting state matrices:")
    print(f"\nA =")
    sp.pprint(A_ss)
    print(f"\nB =")
    sp.pprint(B_ss)

    return poles_sym, eigenvalues_sym


def save_results_to_file(output_dir, num, den, zeros, poles, A, B, C, D, eigenvalues, num_ss, den_ss):
    """Save all computation results to a text file"""
    output_file = output_dir / "experiment_07_computation_results.txt"

    with open(output_file, 'w', encoding='utf-8') as f:
        import sys
        from io import StringIO

        # Capture print output
        old_stdout = sys.stdout
        sys.stdout = buffer = StringIO()

        # Write header
        f.write("=" * 70 + "\n")
        f.write("Experiment 7: State-Space Representation from Transfer Function\n")
        f.write("Computational Results\n")
        f.write("=" * 70 + "\n\n")

        # Part 1: Transfer Function
        f.write("-" * 70 + "\n")
        f.write("Part 1: Transfer Function Model\n")
        f.write("-" * 70 + "\n\n")
        f.write(f"System function: H(s) = s / (s^2 + 3s + 2)\n\n")
        f.write(f"Numerator coefficients: {num}\n")
        f.write(f"  N(s) = {num[0]}s^2 + {num[1]}s + {num[2]}\n")
        f.write(f"  N(s) = s\n\n")
        f.write(f"Denominator coefficients: {den}\n")
        f.write(f"  D(s) = {den[0]}s^2 + {den[1]}s + {den[2]}\n")

        # Part 2: Poles and Zeros
        f.write("\n" + "-" * 70 + "\n")
        f.write("Part 2: Poles and Zeros\n")
        f.write("-" * 70 + "\n\n")
        f.write(f"Zeros: {zeros}\n")
        f.write(f"  Zero location: z = {zeros[0]} (zero at origin)\n\n")
        f.write(f"Poles: s^2 + 3s + 2 = 0\n")
        f.write(f"  Roots: s1 = {float(poles[0]):.1f}, s2 = {float(poles[1]):.1f}\n")
        f.write(f"  Factorization: (s + 1)(s + 2) = s^2 + 3s + 2\n")

        # Part 3: State-Space
        f.write("\n" + "-" * 70 + "\n")
        f.write("Part 3: State-Space Representation (tf2ss)\n")
        f.write("-" * 70 + "\n\n")
        f.write("State equation matrices:\n\n")
        f.write("A = \n")
        f.write(f"  [{A[0,0]:+8.4f}  {A[0,1]:+8.4f}]\n")
        f.write(f"  [{A[1,0]:+8.4f}  {A[1,1]:+8.4f}]\n\n")
        f.write(f"B = [{B[0,0]:+8.4f}, {B[1,0]:+8.4f}]^T\n\n")
        f.write(f"C = [{C[0,0]:+8.4f}  {C[0,1]:+8.4f}]\n\n")
        f.write(f"D = [{D[0,0]:+8.4f}]\n\n")
        f.write("State equations:\n")
        f.write("  dx/dt = A*x + B*u\n")
        f.write("  y     = C*x + D*u\n\n")
        f.write("Verification (ss2tf):\n")
        f.write(f"  Recovered numerator:  {num_ss[0]}\n")
        f.write(f"  Recovered denominator: {den_ss}\n")

        # Part 4: Eigenvalues and Stability
        f.write("\n" + "-" * 70 + "\n")
        f.write("Part 4: Matrix A Eigenvalues and Stability\n")
        f.write("-" * 70 + "\n\n")
        f.write("Characteristic equation: det(λI - A) = 0\n")
        f.write(f"  det(λI - A) = λ^2 + 3λ + 2\n\n")
        f.write(f"Eigenvalues of A:\n")
        for i, ev in enumerate(eigenvalues):
            f.write(f"  λ{i+1} = {ev.real:.4f}\n")
        f.write(f"\nPoles vs Eigenvalues:\n")
        f.write(f"  Poles of H(s): {float(poles[0]):.1f}, {float(poles[1]):.1f}\n")
        f.write(f"  Eigenvalues of A: {float(eigenvalues[0].real):.1f}, {float(eigenvalues[1].real):.1f}\n")
        f.write(f"  -> They are equal!\n\n")
        f.write("Stability Analysis:\n")
        f.write(f"  All poles have negative real parts: -2.0, -1.0\n")
        f.write(f"  -> System is BIBO Stable\n")

        # MATLAB Commands Summary
        f.write("\n" + "=" * 70 + "\n")
        f.write("MATLAB-like Commands Used:\n")
        f.write("=" * 70 + "\n\n")
        f.write("  tf(num, den)        - Create transfer function\n")
        f.write("  tf2zpk(num, den)    - Convert to zeros, poles, gain\n")
        f.write("  tf2ss(num, den)     - Convert to state-space\n")
        f.write("  ss2tf(A, B, C, D)   - Convert state-space to TF\n")
        f.write("  eig(A)              - Compute eigenvalues\n")
        f.write("  roots(poly)         - Find polynomial roots\n\n")

        f.write("=" * 70 + "\n")
        f.write("End of Results\n")
        f.write("=" * 70 + "\n")

        sys.stdout = old_stdout

    return output_file


def numerical_verification():
    """
    使用数值计算验证（类似 MATLAB 数值计算）
    """
    print("\n" + "=" * 70)
    print("Numerical Computation Verification (MATLAB-style)")
    print("=" * 70)

    # 定义系统
    num = [0, 1, 0]  # s
    den = [1, 3, 2]  # s^2 + 3s + 2

    print("\n" + "-" * 70)
    print("tf object (MATLAB style): sys = tf([0 1 0], [1 3 2])")
    print("-" * 70)

    # 创建传递函数对象
    sys = signal.TransferFunction(num, den)
    print(f"\nTransfer function created:")
    print(f"  Numerator: {sys.num}")
    print(f"  Denominator: {sys.den}")

    # 计算极点
    print("\n" + "-" * 70)
    print("[z, p, k] = tf2zpk(num, den)")
    print("-" * 70)
    z, p, k = signal.tf2zpk(num, den)
    print(f"\nZeros (z): {z}")
    print(f"Poles (p): {p}")
    print(f"Gain (k): {k}")

    # 状态空间转换
    print("\n" + "-" * 70)
    print("[A, B, C, D] = tf2ss(num, den)")
    print("-" * 70)
    A, B, C, D = signal.tf2ss(num, den)
    print(f"\nA =")
    print(A)
    print(f"\nB =")
    print(B)
    print(f"\nC =")
    print(C)
    print(f"\nD =")
    print(D)

    # 特征值计算
    print("\n" + "-" * 70)
    print("eig(A) - Eigenvalue decomposition")
    print("-" * 70)
    eigenvalues, eigenvectors = eig(A)
    print(f"\nEigenvalues of A:")
    for i, ev in enumerate(eigenvalues):
        print(f"  λ{i+1} = {ev:.4f}")

    # 验证极点 = 特征值
    print("\n" + "-" * 70)
    print("Verification: Poles = Eigenvalues")
    print("-" * 70)
    print(f"Poles:     {p}")
    print(f"Eigenvalues: {eigenvalues}")
    print(f"Match: {np.allclose(sorted(p), sorted(eigenvalues.real))}")


def print_results(num, den, zeros, poles, poles_direct, A, B, C, D, eigenvalues):
    """Print detailed calculation results"""
    print("=" * 70)
    print("Experiment 7: State-Space from Transfer Function")
    print("=" * 70)

    print("\n" + "-" * 70)
    print("Part 1: Transfer Function Model")
    print("-" * 70)
    print(f"\nSystem function: H(s) = s / (s^2 + 3s + 2)")
    print(f"\nNumerator coefficients: {num}")
    print(f"  N(s) = {num[0]}s^2 + {num[1]}s + {num[2]}")
    print(f"  N(s) = s")
    print(f"\nDenominator coefficients: {den}")
    print(f"  D(s) = {den[0]}s^2 + {den[1]}s + {den[2]}")

    print("\n" + "-" * 70)
    print("Part 2: Poles and Zeros")
    print("-" * 70)

    print(f"\nZeros: {zeros}")
    print(f"  Zero location: z = {zeros[0]} (zero at origin)")

    print(f"\nPoles:")
    print(f"  Using tf2zpk: {poles}")
    print(f"  Using roots: {poles_direct}")

    print(f"\nVerification: s^2 + 3s + 2 = 0")
    print(f"  (s + 1)(s + 2) = s^2 + 3s + 2")
    print(f"  Poles: s1 = -1, s2 = -2")

    print("\n" + "-" * 70)
    print("Part 3: State-Space Representation")
    print("-" * 70)

    print(f"\nState equation matrices:")
    print(f"\nA =")
    for row in A:
        print(f"  [{row[0]:+8.4f}  {row[1]:+8.4f}]")

    print(f"\nB = [{B[0, 0]:+8.4f}, {B[1, 0]:+8.4f}]^T")

    print(f"\nC = [{C[0, 0]:+8.4f}  {C[0, 1]:+8.4f}]")

    print(f"\nD = [{D[0, 0]:+8.4f}]")

    print(f"\nState equations:")
    print(f"  dx/dt = A*x + B*u")
    print(f"  y     = C*x + D*u")

    print(f"\nVerification - SS to TF conversion:")
    num_ss, den_ss = signal.ss2tf(A, B, C, D)
    print(f"  Numerator from SS: {num_ss[0]}")
    print(f"  Denominator from SS: {den_ss}")

    print("\n" + "-" * 70)
    print("Part 4: Matrix A Eigenvalues and System Stability")
    print("-" * 70)

    print(f"\nMatrix A eigenvalues:")
    for i, ev in enumerate(eigenvalues):
        real_part = ev.real
        imag_part = ev.imag
        if abs(imag_part) < 1e-10:
            print(f"  lambda{i+1} = {real_part:+.4f} (real)")
        else:
            sign = '+' if imag_part >= 0 else ''
            print(f"  lambda{i+1} = {real_part:+.4f} {sign} {imag_part:+.4f}j (complex)")

    print(f"\nPoles vs Eigenvalues comparison:")
    print(f"  Poles of H(s): {poles}")
    print(f"  Eigenvalues of A: {eigenvalues}")
    print(f"  -> They are equal! This is because poles = eigenvalues")

    # System stability check
    print(f"\nSystem stability analysis:")
    all_stable = True
    for ev in eigenvalues:
        if ev.real > 0:
            all_stable = False
            break

    if all_stable:
        print(f"  All poles have negative real parts: {[f'{ev.real:.4f}' for ev in eigenvalues]}")
        print(f"  All poles are in the left half-plane (Re[s] < 0)")
        print(f"  -> System is STABLE (BIBO Stable)")
    else:
        print(f"  Some poles in right half-plane (Re[s] > 0)")
        print(f"  -> System is UNSTABLE")

    return num_ss, den_ss


def plot_results(poles, eigenvalues, A):
    """Plot system analysis results"""
    fig = plt.figure(figsize=(14, 10))

    # 1. S-plane pole-zero plot
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.axhline(y=0, color='k', linewidth=1.5)
    ax1.axvline(x=0, color='k', linewidth=1.5)

    # Plot poles (X)
    for p in poles:
        ax1.plot(p.real, p.imag, 'rx', markersize=14, markeredgewidth=2.5,
                 label='Poles' if p == poles[0] else '')

    # Plot zero (O)
    ax1.plot(0, 0, 'ko', markersize=10, fillstyle='none', markeredgewidth=2,
             label='Zero')

    # Annotate pole locations with better positioning
    for i, p in enumerate(poles):
        offset_x = 0.35 if p.real < -0.5 else 0.25
        offset_y = 0.25 if i == 0 else -0.3
        ax1.annotate(f's{i+1} = {p.real:.0f}',
                     xy=(p.real, p.imag),
                     xytext=(p.real + offset_x, p.imag + offset_y),
                     fontsize=11, fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color='red', lw=1.5))

    ax1.set_xlabel(r'Real Axis $\sigma$', fontsize=11)
    ax1.set_ylabel(r'Imaginary Axis $j\omega$', fontsize=11)
    ax1.set_title(r'S-Plane: Poles ($\times$) and Zero ($O$)', fontsize=12)
    ax1.set_xlim(-3.5, 1)
    ax1.set_ylim(-1, 1)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right', fontsize=10)

    # Stable region shading
    ax1.axvspan(-4, 0, alpha=0.15, color='green')
    ax1.text(-2.5, 0.85, 'Stable\nRegion', fontsize=10, ha='center', fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

    # 2. Pole location bar chart
    ax2 = fig.add_subplot(2, 2, 2)
    pole_values = [p.real for p in poles]
    colors = ['green' if p < 0 else 'red' for p in pole_values]
    bars = ax2.bar(range(1, len(poles) + 1), pole_values, color=colors, alpha=0.7,
                   width=0.6, edgecolor='black', linewidth=1)
    ax2.axhline(y=0, color='k', linewidth=1.5)
    ax2.set_xlabel('Pole Index', fontsize=11)
    ax2.set_ylabel('Real Part', fontsize=11)
    ax2.set_title(r'Pole Locations (Real Parts)', fontsize=12)
    ax2.set_xticks(range(1, len(poles) + 1))
    ax2.set_xticklabels([f'p{i+1}' for i in range(len(poles))], fontsize=11)
    ax2.set_ylim(-3, 0.5)
    ax2.grid(True, alpha=0.3, axis='y')

    # Value labels - placed below the x-axis line
    for i, (bar, val) in enumerate(zip(bars, pole_values)):
        ax2.text(bar.get_x() + bar.get_width()/2, val + 0.15,
                 f'{val:.1f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    # 3. Matrix A heatmap
    ax3 = fig.add_subplot(2, 2, 3)
    im = ax3.imshow(A, cmap='RdBu_r', aspect='equal', vmin=-4, vmax=4)
    ax3.set_title(r'State Matrix $A$', fontsize=12)
    ax3.set_xlabel('Column', fontsize=11)
    ax3.set_ylabel('Row', fontsize=11)
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(['0', '1'], fontsize=10)
    ax3.set_yticks([0, 1])
    ax3.set_yticklabels(['0', '1'], fontsize=10)

    # Value annotations with better contrast
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            color = 'white' if abs(A[i, j]) > 2 else 'black'
            ax3.text(j, i, f'{A[i, j]:.1f}',
                    ha='center', va='center', color=color, fontsize=13, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax3, shrink=0.8)
    cbar.ax.tick_params(labelsize=9)

    # 4. Summary text
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')

    summary_text = (
        "System Analysis Summary\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "Transfer Function:\n"
        "              s\n"
        "   H(s) = ────────────────\n"
        "          s^2 + 3s + 2\n\n"
        "Poles:  s = -1, s = -2\n"
        "Zero:   s = 0\n\n"
        "State-Space Matrices:\n"
        "    ┌           ┐    ┌   ┐\n"
        "    │ -3   -2   │    │ 0 │\n"
        "A = │           │ B =│   │\n"
        "    │  1    0   │    │ 1 │\n"
        "    └           ┘    └   ┘\n\n"
        "    C = [0   1]    D = [0]\n\n"
        "Stability Analysis:\n"
        "  * All poles have negative real parts\n"
        "  * System is BIBO Stable\n"
        "  * Natural response: e^(-t) + e^(-2t)"
    )

    ax4.text(0.02, 0.98, summary_text, transform=ax4.transAxes,
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, edgecolor='orange'))

    fig.suptitle(r'Experiment 7: State-Space Representation Analysis'
                 r'  $H(s) = \frac{s}{s^2 + 3s + 2}$',
                 fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=(0, 0, 1, 0.95))

    return fig


def plot_transform_validation(num_orig, den_orig, num_recovered, den_recovered):
    """
    Plot validation figure comparing original transfer function with the
    one recovered via the round-trip: TF → State-Space → TF.

    Subplots:
        1. Impulse response comparison
        2. Step response comparison
        3. Bode magnitude comparison
        4. Coefficient error bar chart
    """
    fig = plt.figure(figsize=(14, 10))

    # Build transfer function objects
    sys_orig = signal.TransferFunction(num_orig, den_orig)
    sys_recovered = signal.TransferFunction(num_recovered, den_recovered)

    # --- 1. Impulse response ---
    ax1 = fig.add_subplot(2, 2, 1)
    t_imp, y_imp_orig = signal.impulse(sys_orig, T=np.linspace(0, 6, 500))
    t_imp_r, y_imp_rec = signal.impulse(sys_recovered, T=np.linspace(0, 6, 500))

    ax1.plot(t_imp, y_imp_orig, 'b-', linewidth=2, label='Original TF')
    ax1.plot(t_imp_r, y_imp_rec, 'r--', linewidth=2, label='Recovered TF')
    ax1.set_xlabel('Time (s)', fontsize=11)
    ax1.set_ylabel('h(t)', fontsize=11)
    ax1.set_title('Impulse Response Comparison', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='k', linewidth=0.5)

    # --- 2. Step response ---
    ax2 = fig.add_subplot(2, 2, 2)
    t_step, y_step_orig = signal.step(sys_orig, T=np.linspace(0, 6, 500))
    t_step_r, y_step_rec = signal.step(sys_recovered, T=np.linspace(0, 6, 500))

    ax2.plot(t_step, y_step_orig, 'b-', linewidth=2, label='Original TF')
    ax2.plot(t_step_r, y_step_rec, 'r--', linewidth=2, label='Recovered TF')
    ax2.set_xlabel('Time (s)', fontsize=11)
    ax2.set_ylabel('s(t)', fontsize=11)
    ax2.set_title('Step Response Comparison', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='k', linewidth=0.5)

    # --- 3. Bode magnitude ---
    ax3 = fig.add_subplot(2, 2, 3)
    w = np.logspace(-2, 2, 500)
    _, mag_orig, _ = signal.bode(sys_orig, w)
    _, mag_rec, _ = signal.bode(sys_recovered, w)

    ax3.semilogx(w, mag_orig, 'b-', linewidth=2, label='Original TF')
    ax3.semilogx(w, mag_rec, 'r--', linewidth=2, label='Recovered TF')
    ax3.set_xlabel(r'Frequency (rad/s)', fontsize=11)
    ax3.set_ylabel('Magnitude (dB)', fontsize=11)
    ax3.set_title('Bode Magnitude Comparison', fontsize=12)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3, which='both')

    # --- 4. Coefficient error ---
    ax4 = fig.add_subplot(2, 2, 4)

    # Pad to equal length for comparison
    max_num_len = max(len(num_orig), len(num_recovered))
    num_o = np.pad(num_orig, (max_num_len - len(num_orig), 0))
    num_r = np.pad(num_recovered, (max_num_len - len(num_recovered), 0))
    num_err = np.abs(num_o - num_r)

    max_den_len = max(len(den_orig), len(den_recovered))
    den_o = np.pad(den_orig, (max_den_len - len(den_orig), 0))
    den_r = np.pad(den_recovered, (max_den_len - len(den_recovered), 0))
    den_err = np.abs(den_o - den_r)

    labels = [f'n[{i}]' for i in range(len(num_err))] + \
             [f'd[{i}]' for i in range(len(den_err))]
    errors = np.concatenate([num_err, den_err])
    colors = ['steelblue'] * len(num_err) + ['coral'] * len(den_err)

    bars = ax4.bar(range(len(errors)), errors, color=colors, alpha=0.8,
                   edgecolor='black', linewidth=0.8)
    ax4.set_xticks(range(len(errors)))
    ax4.set_xticklabels(labels, fontsize=9)
    ax4.set_xlabel('Coefficient Index', fontsize=11)
    ax4.set_ylabel('Absolute Error', fontsize=11)
    ax4.set_title('Coefficient Round-Trip Error (TF→SS→TF)', fontsize=12)
    ax4.grid(True, alpha=0.3, axis='y')

    # Annotate max error
    max_err = np.max(errors)
    ax4.text(0.98, 0.95,
             f'Max error: {max_err:.2e}',
             transform=ax4.transAxes, fontsize=10, ha='right', va='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9))

    # Custom legend for bar colors
    from matplotlib.patches import Patch
    ax4.legend(handles=[Patch(facecolor='steelblue', label='Numerator'),
                        Patch(facecolor='coral', label='Denominator')],
               fontsize=10)

    fig.suptitle(
        r'Validation: Forward (TF$\rightarrow$SS) and Inverse (SS$\rightarrow$TF) Transform Equivalence'
        '\n'
        r'$H(s) = \frac{s}{s^2 + 3s + 2}$',
        fontsize=13, fontweight='bold', y=0.99)
    plt.tight_layout(rect=(0, 0, 1, 0.93))

    return fig


def run_all():
    """Run all parts of Experiment 7"""
    output_dir = Path(__file__).parent.parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    print("=" * 70)
    print("Experiment 7: State-Space Representation from Transfer Function")
    print("=" * 70)

    # 1. Define transfer function
    num, den, sys_tf = analyze_transfer_function()

    # 2. Compute poles and zeros
    zeros, poles, poles_direct, gain = compute_poles_and_zeros(num, den)

    # 3. Convert to state-space (forward transform)
    A, B, C, D = transfer_function_to_ss(num, den)

    # 4. Convert state-space back to transfer function (inverse transform)
    num_recovered, den_recovered = state_space_to_transfer_function(A, B, C, D)

    # 5. Compute eigenvalues of matrix A
    eigenvalues, eigenvectors = compute_eigenvalues(A)

    # 6. MATLAB-like numerical verification
    numerical_verification()

    # 7. Symbolic computation (SymPy)
    symbolic_computation()

    # 8. Print results summary
    num_ss, den_ss = print_results(num, den, zeros, poles, poles_direct,
                                   A, B, C, D, eigenvalues)

    # 9. Print inverse transform results
    print("\n" + "=" * 70)
    print("Part 5: Inverse Transform (State-Space → Transfer Function)")
    print("=" * 70)
    print(f"\nRecovered numerator:   {num_recovered[0]}")
    print(f"Recovered denominator: {den_recovered}")
    print(f"\nOriginal  numerator:   {num}")
    print(f"Original  denominator: {den}")
    coeff_match = (
        np.allclose(np.array(num), num_recovered[0]) and
        np.allclose(np.array(den), den_recovered)
    )
    print(f"\nCoefficients match: {coeff_match}")

    # 10. Save results to text file
    print("\n" + "=" * 70)
    print("Saving computation results to file...")
    print("=" * 70)
    txt_file = save_results_to_file(output_dir, num, den, zeros, poles,
                                    A, B, C, D, eigenvalues, num_ss, den_ss)
    print(f"Text file saved: {txt_file}")

    # 11. Generate plots
    print("\n" + "=" * 70)
    print("Generating plots...")
    print("=" * 70)

    fig = plot_results(poles, eigenvalues, A)
    output_path = output_dir / "experiment_07_state_space.png"
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Figure saved: {output_path}")
    plt.close(fig)

    # 12. Generate validation figure
    fig_val = plot_transform_validation(
        np.array(num, dtype=float), np.array(den, dtype=float),
        num_recovered[0], den_recovered
    )
    val_path = output_dir / "experiment_07_transform_validation.png"
    fig_val.savefig(val_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Validation figure saved: {val_path}")
    plt.close(fig_val)

    print("\n" + "=" * 70)
    print("Conclusions:")
    print("=" * 70)
    print("1. Transfer Function: H(s) = s / (s^2 + 3s + 2)")
    print("2. Poles (roots of denominator): s = -1, s = -2")
    print("3. Zero (root of numerator): s = 0")
    print("4. State-space matrices A, B, C, D obtained via tf2ss")
    print("5. Eigenvalues of A match the system poles exactly")
    print("6. System is stable since all poles have negative real parts")
    print("   - Stable region: Left half of s-plane (Re[s] < 0)")
    print("   - Poles at s = -1 and s = -2 are both in the stable region")

    print("\n" + "=" * 70)
    print("Verification: H(s) from state-space matches original H(s)")
    print("=" * 70)
    print(f"  Original numerator:   {num}")
    print(f"  Recovered numerator:  {num_ss[0]}")
    print(f"  Original denominator: {den}")
    print(f"  Recovered denominator: {den_ss}")

    print("\n" + "=" * 70)
    print("Summary of MATLAB-like Commands Used:")
    print("=" * 70)
    print("  tf()          - Create transfer function object")
    print("  tf2zpk()      - Convert TF to zeros, poles, gain")
    print("  tf2ss()       - Convert TF to state-space")
    print("  ss2tf()       - Convert state-space to TF")
    print("  eig()         - Compute eigenvalues")
    print("  roots()       - Find polynomial roots")
    print("  sympy.solve() - Symbolic equation solving")

    print("\nExperiment 7 completed!")


if __name__ == "__main__":
    run_all()
