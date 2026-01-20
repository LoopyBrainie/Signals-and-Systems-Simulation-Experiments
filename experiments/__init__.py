# 实验模块
# Experiments Module

"""
信号与系统仿真实验

Available Experiments:
- experiment_01_sampling: 正弦信号抽样
- experiment_02_convolution: 卷积的数值计算
- experiment_07_state_space: 由系统函数求状态方程
"""

from experiments import experiment_01_sampling
from experiments import experiment_02_convolution
from experiments import experiment_07_state_space

__all__ = [
    'experiment_01_sampling',
    'experiment_02_convolution',
    'experiment_07_state_space',
]
