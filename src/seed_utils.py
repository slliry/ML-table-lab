"""
Утилиты для обеспечения воспроизводимости экспериментов.
"""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True):
    """
    Устанавливает seed для всех генераторов случайных чисел.
    
    Args:
        seed (int): Значение seed для воспроизводимости
        deterministic (bool): Если True, отключает cudnn.benchmark для полной детерминированности
    """
    # Python random
    random.seed(seed)
    
    # OS environment
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    print(f"Seed установлен: {seed}, deterministic: {deterministic}")


def get_device():
    """
    Возвращает доступное устройство для вычислений.
    
    Returns:
        torch.device: CUDA если доступна, иначе CPU
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}")
    return device