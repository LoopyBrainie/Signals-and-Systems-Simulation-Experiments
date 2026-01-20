# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Signals and Systems Simulation Experiments - an educational Python project for simulating and visualizing signals, systems, and their analysis (Fourier transforms, convolution, frequency response, etc.).

## Commands

```bash
# Run the main application with interactive experiment selection
uv run main.py

# Run a specific experiment module directly
uv run python -m experiments.experiment_01_signals

# Run with Python directly (after installing dependencies)
python main.py
```

## Architecture

This project follows a modular library pattern:

```
project/
├── main.py              # Entry point - interactive menu for running experiments
├── signals_systems/     # Core library (imported by experiments)
│   ├── signal_generation.py   # Signal generators (step, impulse, ramp, sinusoidal, exponential, etc.)
│   ├── fourier_analysis.py    # DFT/FFT, CTFT, STFT implementations
│   ├── system_response.py     # LTI system response, convolution, zero-pole plots
│   └── plot_utils.py          # Matplotlib visualization utilities
└── experiments/         # Standalone experiment scripts
    ├── experiment_01_signals.py      # Basic discrete-time signals
    ├── experiment_02_convolution.py  # Linear/circular convolution
    ├── experiment_03_fourier.py      # Fourier analysis
    └── experiment_04_frequency_response.py  # System frequency response
```

**Key Pattern**: Experiments in `experiments/` import from `signals_systems/` and define a `run_all()` function that `main.py` calls.

## Dependencies

- **numpy** - Array operations and math
- **scipy** - Signal processing (lfilter, freqz, stft)
- **matplotlib** - Plotting and visualization

## Code Conventions

- Use NumPy arrays (`np.ndarray`) for signal representations
- Time/index domain uses `n` or `t` arrays; frequency domain uses `freq` or `w`
- Functions return tuples for multi-value results (e.g., `freq, magnitude`)
- Plotting functions return `matplotlib.figure.Figure` objects

## Module Design Principles

- Each component in `signals_systems/` must be **independent and decoupled**
- Components should be importable and usable on their own without depending on other internal modules
- Avoid circular imports between modules
- Shared types or utilities can be defined in `__init__.py` or a dedicated `types.py` if needed

## Development Guidelines

### Signal Processing Implementation

- All signal processing functionality must be implemented in the `signals_systems/` module
- If existing components don't meet requirements or are missing, add or modify code in `signals_systems/`, not in experiment scripts
- Experiments in `experiments/` should only contain experiment orchestration and visualization code

### NumPy and SciPy Best Practices

- Use `numpy` and `scipy` documentation via context7 for reference
- Follow official API conventions and recommended patterns
- Prefer vectorized operations over loops
- Use appropriate dtype and avoid unnecessary type conversions

### Visualization Standards

- Follow signal and system simulation experiment plotting conventions
- Include proper axis labels, titles, and units
- Use stem plots for discrete signals, line plots for continuous signals
- Add grid lines, reference axes (x=0, y=0), and legends where appropriate
- Maintain consistent figure sizes and layout (use `plt.tight_layout()`)
