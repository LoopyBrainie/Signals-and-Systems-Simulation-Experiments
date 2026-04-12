# 信号与系统仿真实验包
# Signals and Systems Simulation Experiments Package

from .signal_generation import (
    unit_step,
    unit_impulse,
    ramp_signal,
    sinusoidal,
    exponential,
    rectangular_pulse,
    periodic_signal,
    white_noise
)

from .fourier_analysis import (
    dft,
    idft,
    fft,
    fftfreq,
    magnitude_spectrum,
    phase_spectrum,
    ctft,
    stft
)

from .system_response import (
    lti_system_response,
    impulse_response,
    step_response,
    system_frequency_response,
    zero_pole_plot,
    ss_to_tf,
    convolution,
    circular_convolution
)

from .plot_utils import (
    setup_plot,
    plot_signal,
    plot_continuous_signal,
    plot_magnitude_phase,
    plot_frequency_response,
    plot_comparison,
    save_figure
)

__all__ = [
    # Signal generation
    'unit_step', 'unit_impulse', 'ramp_signal', 'sinusoidal',
    'exponential', 'rectangular_pulse', 'periodic_signal', 'white_noise',

    # Fourier analysis
    'dft', 'idft', 'fft', 'fftfreq', 'magnitude_spectrum',
    'phase_spectrum', 'ctft', 'stft',

    # System response
    'lti_system_response', 'impulse_response', 'step_response',
    'system_frequency_response', 'zero_pole_plot', 'ss_to_tf',
    'convolution', 'circular_convolution',

    # Plot utilities
    'setup_plot', 'plot_signal', 'plot_continuous_signal',
    'plot_magnitude_phase', 'plot_frequency_response',
    'plot_comparison', 'save_figure'
]
