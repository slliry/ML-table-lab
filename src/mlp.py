"""
Многослойный перцептрон (MLP) для классификации и регрессии.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """
    Многослойный перцептрон с настраиваемой функцией активации.
    
    Архитектура: input -> 256 -> 128 -> 64 -> output
    """
    
    def __init__(self, input_size: int, output_size: int, activation: str = 'relu', 
                 dropout_rate: float = 0.2, task_type: str = 'classification'):
        """
        Args:
            input_size (int): Размер входного слоя
            output_size (int): Размер выходного слоя
            activation (str): Функция активации ('relu', 'lrelu', 'gelu', 'tanh', 'silu')
            dropout_rate (float): Вероятность dropout
            task_type (str): Тип задачи ('classification' или 'regression')
        """
        super(MLP, self).__init__()
        
        self.task_type = task_type
        self.activation_name = activation
        
        # Определение слоев
        self.fc1 = nn.Linear(input_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, output_size)
        
        # Dropout слои
        self.dropout = nn.Dropout(dropout_rate)
        
        # Выбор функции активации
        self.activation = self._get_activation(activation)
        
        # Инициализация весов
        self._initialize_weights()
    
    def _get_activation(self, activation: str):
        """Возвращает функцию активации по названию."""
        activations = {
            'relu': nn.ReLU(),
            'lrelu': nn.LeakyReLU(negative_slope=0.01),
            'gelu': nn.GELU(),
            'tanh': nn.Tanh(),
            'silu': nn.SiLU()
        }
        
        if activation not in activations:
            raise ValueError(f"Неподдерживаемая активация: {activation}")
        
        return activations[activation]
    
    def _initialize_weights(self):
        """Инициализация весов в зависимости от функции активации."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if self.activation_name in ['relu', 'lrelu', 'silu']:
                    # Kaiming инициализация для ReLU-подобных активаций
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                elif self.activation_name in ['tanh', 'gelu']:
                    # Xavier инициализация для tanh и GELU
                    nn.init.xavier_normal_(module.weight)
                
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        """Прямой проход через сеть."""
        # Первый скрытый слой
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # Второй скрытый слой
        x = self.fc2(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # Третий скрытый слой
        x = self.fc3(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # Выходной слой
        x = self.fc4(x)
        
        return x
    
    def get_num_parameters(self):
        """Возвращает количество обучаемых параметров."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(input_size: int, output_size: int, activation: str = 'relu', 
                task_type: str = 'classification', device: torch.device = None):
    """
    Создает и инициализирует модель MLP.
    
    Args:
        input_size (int): Размер входного слоя
        output_size (int): Размер выходного слоя  
        activation (str): Функция активации
        task_type (str): Тип задачи
        device (torch.device): Устройство для вычислений
    
    Returns:
        MLP: Инициализированная модель
    """
    model = MLP(input_size, output_size, activation, task_type=task_type)
    
    if device is not None:
        model = model.to(device)
    
    print(f"Создана модель с {model.get_num_parameters()} параметрами")
    print(f"Активация: {activation}, Задача: {task_type}")
    
    return model