"""
Модуль для обучения и оценки MLP моделей.
"""

import os
import time
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from mlp import create_model


class EarlyStopping:
    """Класс для ранней остановки обучения."""
    
    def __init__(self, patience=15, min_delta=0, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False
    
    def save_checkpoint(self, model):
        """Сохраняет лучшие веса модели."""
        self.best_weights = copy.deepcopy(model.state_dict())


def prepare_data(X, y, task_type='classification', test_size=0.3, val_size=0.5, random_state=42):
    """
    Подготавливает данные для обучения.
    
    Args:
        X: Признаки
        y: Целевая переменная
        task_type: Тип задачи ('classification' или 'regression')
        test_size: Размер тестовой выборки
        val_size: Размер валидационной выборки (от оставшихся данных)
        random_state: Seed для воспроизводимости
    
    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test, preprocessor)
    """
    # Разделение на train+val и test
    stratify = y if task_type == 'classification' else None
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    
    # Разделение train+val на train и val
    stratify_temp = y_temp if task_type == 'classification' else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=random_state, stratify=stratify_temp
    )
    
    # Определение типов признаков
    if isinstance(X, pd.DataFrame):
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    else:
        # Если X - numpy array, считаем все признаки числовыми
        numeric_features = list(range(X.shape[1]))
        categorical_features = []
    
    # Создание препроцессора
    preprocessor_steps = []
    
    if numeric_features:
        preprocessor_steps.append(('num', StandardScaler(), numeric_features))
    
    if categorical_features:
        preprocessor_steps.append(('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features))
    
    if preprocessor_steps:
        preprocessor = ColumnTransformer(preprocessor_steps)
    else:
        preprocessor = StandardScaler()
    
    # Применение препроцессора
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    
    return X_train_processed, X_val_processed, X_test_processed, y_train, y_val, y_test, preprocessor


def create_data_loaders(X_train, X_val, X_test, y_train, y_val, y_test, 
                       batch_size_train=128, batch_size_eval=256):
    """Создает DataLoader'ы для обучения и оценки."""
    
    # Преобразование в тензоры
    X_train_tensor = torch.FloatTensor(X_train.toarray() if hasattr(X_train, 'toarray') else X_train)
    X_val_tensor = torch.FloatTensor(X_val.toarray() if hasattr(X_val, 'toarray') else X_val)
    X_test_tensor = torch.FloatTensor(X_test.toarray() if hasattr(X_test, 'toarray') else X_test)
    
    y_train_tensor = torch.LongTensor(y_train) if y_train.dtype == 'int64' else torch.FloatTensor(y_train)
    y_val_tensor = torch.LongTensor(y_val) if y_val.dtype == 'int64' else torch.FloatTensor(y_val)
    y_test_tensor = torch.LongTensor(y_test) if y_test.dtype == 'int64' else torch.FloatTensor(y_test)
    
    # Создание датасетов
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    # Создание DataLoader'ов
    train_loader = DataLoader(train_dataset, batch_size=batch_size_train, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size_eval, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size_eval, shuffle=False)
    
    return train_loader, val_loader, test_loader


def train_model(model, train_loader, val_loader, task_type='classification', 
                num_epochs=200, learning_rate=1e-3, weight_decay=1e-4, 
                patience=15, device=None, verbose=True):
    """
    Обучает модель с ранней остановкой.
    
    Returns:
        dict: История обучения с потерями и метриками
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    
    # Определение функции потерь
    if task_type == 'classification':
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()
    
    # Оптимизатор
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    # Ранняя остановка
    early_stopping = EarlyStopping(patience=patience)
    
    # История обучения
    history = {
        'train_loss': [],
        'val_loss': [],
        'epoch': []
    }
    
    # Обучение
    for epoch in range(num_epochs):
        # Тренировка
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            
            if task_type == 'regression':
                outputs = outputs.squeeze()
            
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
        
        # Валидация
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                
                if task_type == 'regression':
                    outputs = outputs.squeeze()
                
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                val_batches += 1
        
        # Средние потери
        avg_train_loss = train_loss / train_batches
        avg_val_loss = val_loss / val_batches
        
        # Сохранение истории
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['epoch'].append(epoch + 1)
        
        if verbose and (epoch + 1) % 20 == 0:
            print(f'Epoch {epoch+1}/{num_epochs}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
        
        # Проверка ранней остановки
        if early_stopping(avg_val_loss, model):
            if verbose:
                print(f'Ранняя остановка на эпохе {epoch+1}')
            break
    
    return history


def evaluate_model(model, test_loader, task_type='classification', device=None):
    """Оценивает модель на тестовых данных."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    model.eval()
    
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            
            if task_type == 'classification':
                probabilities = torch.softmax(outputs, dim=1)
                predictions = torch.argmax(outputs, dim=1)
                all_probabilities.extend(probabilities.cpu().numpy())
            else:
                predictions = outputs.squeeze()
            
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())
    
    # Вычисление метрик
    metrics = {}
    
    if task_type == 'classification':
        metrics['accuracy'] = accuracy_score(all_targets, all_predictions)
        metrics['f1_macro'] = f1_score(all_targets, all_predictions, average='macro')
        
        # ROC-AUC только для бинарной классификации или мультикласса
        try:
            if len(np.unique(all_targets)) == 2:
                # Бинарная классификация
                metrics['roc_auc'] = roc_auc_score(all_targets, np.array(all_probabilities)[:, 1])
            else:
                # Мультикласс
                metrics['roc_auc'] = roc_auc_score(all_targets, all_probabilities, multi_class='ovr')
        except:
            metrics['roc_auc'] = np.nan
    else:
        metrics['rmse'] = np.sqrt(mean_squared_error(all_targets, all_predictions))
        metrics['r2'] = r2_score(all_targets, all_predictions)
    
    return metrics, all_predictions, all_targets


def save_model(model, filepath, metadata=None):
    """Сохраняет модель и метаданные."""
    save_dict = {
        'model_state_dict': model.state_dict(),
        'model_class': model.__class__.__name__,
    }
    
    if metadata:
        save_dict.update(metadata)
    
    torch.save(save_dict, filepath)
    print(f"Модель сохранена: {filepath}")


def load_model(filepath, model_class, **model_kwargs):
    """Загружает модель из файла."""
    checkpoint = torch.load(filepath, map_location='cpu')
    
    model = model_class(**model_kwargs)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model, checkpoint