"""
Утилиты для загрузки и подготовки данных UCI и sklearn.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_breast_cancer, load_wine, fetch_california_housing,
    make_classification, make_regression
)
from sklearn.preprocessing import LabelEncoder
import requests
import os


def load_adult_dataset(data_dir='../data'):
    """
    Загружает датасет UCI Adult (Census Income).
    
    Returns:
        tuple: (X, y) где X - признаки, y - целевая переменная
    """
    # URL для загрузки данных
    train_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    test_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"
    
    # Названия колонок
    columns = [
        'age', 'workclass', 'fnlwgt', 'education', 'education-num',
        'marital-status', 'occupation', 'relationship', 'race', 'sex',
        'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
    ]
    
    try:
        # Попытка загрузить данные
        train_data = pd.read_csv(train_url, names=columns, skipinitialspace=True)
        test_data = pd.read_csv(test_url, names=columns, skipinitialspace=True, skiprows=1)
        
        # Объединение train и test
        data = pd.concat([train_data, test_data], ignore_index=True)
        
        # Очистка данных
        data = data.replace('?', np.nan)
        data = data.dropna()
        
        # Подготовка целевой переменной
        data['income'] = data['income'].str.strip().str.rstrip('.')
        le = LabelEncoder()
        y = le.fit_transform(data['income'])
        
        # Признаки
        X = data.drop('income', axis=1)
        
        print(f"Adult dataset загружен: {X.shape[0]} образцов, {X.shape[1]} признаков")
        return X, y
        
    except Exception as e:
        print(f"Ошибка загрузки Adult dataset: {e}")
        print("Создаем синтетический датасет...")
        return make_classification(n_samples=2000, n_features=14, n_informative=10, 
                                 n_redundant=4, n_classes=2, random_state=42)


def load_breast_cancer_dataset():
    """
    Загружает датасет Breast Cancer из sklearn.
    
    Returns:
        tuple: (X, y) где X - признаки, y - целевая переменная
    """
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = data.target
    
    print(f"Breast Cancer dataset загружен: {X.shape[0]} образцов, {X.shape[1]} признаков")
    return X, y


def load_wine_dataset():
    """
    Загружает датасет Wine из sklearn.
    
    Returns:
        tuple: (X, y) где X - признаки, y - целевая переменная
    """
    data = load_wine(as_frame=True)
    X = data.data
    y = data.target
    
    print(f"Wine dataset загружен: {X.shape[0]} образцов, {X.shape[1]} признаков")
    return X, y


def load_california_housing_dataset():
    """
    Загружает датасет California Housing из sklearn.
    
    Returns:
        tuple: (X, y) где X - признаки, y - целевая переменная
    """
    data = fetch_california_housing(as_frame=True)
    X = data.data
    y = data.target
    
    print(f"California Housing dataset загружен: {X.shape[0]} образцов, {X.shape[1]} признаков")
    return X, y


def load_bike_sharing_dataset(data_dir='../data'):
    """
    Загружает датасет UCI Bike Sharing.
    
    Returns:
        tuple: (X, y) где X - признаки, y - целевая переменная
    """
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00275/Bike-Sharing-Dataset.zip"
    
    try:
        # Попытка загрузить данные
        import zipfile
        import io
        
        response = requests.get(url)
        zip_file = zipfile.ZipFile(io.BytesIO(response.content))
        
        # Читаем daily data
        with zip_file.open('day.csv') as f:
            data = pd.read_csv(f)
        
        # Подготовка данных
        # Удаляем ненужные колонки
        drop_cols = ['instant', 'dteday', 'casual', 'registered']
        X = data.drop(drop_cols + ['cnt'], axis=1)
        y = data['cnt'].values
        
        print(f"Bike Sharing dataset загружен: {X.shape[0]} образцов, {X.shape[1]} признаков")
        return X, y
        
    except Exception as e:
        print(f"Ошибка загрузки Bike Sharing dataset: {e}")
        print("Создаем синтетический датасет...")
        return make_regression(n_samples=500, n_features=10, noise=0.1, random_state=42)


def get_dataset(dataset_name):
    """
    Загружает датасет по названию.
    
    Args:
        dataset_name (str): Название датасета
        
    Returns:
        tuple: (X, y, task_type) где task_type - 'classification' или 'regression'
    """
    datasets = {
        'adult': (load_adult_dataset, 'classification'),
        'breast_cancer': (load_breast_cancer_dataset, 'classification'),
        'wine': (load_wine_dataset, 'classification'),
        'california_housing': (load_california_housing_dataset, 'regression'),
        'bike_sharing': (load_bike_sharing_dataset, 'regression')
    }
    
    if dataset_name not in datasets:
        raise ValueError(f"Неизвестный датасет: {dataset_name}")
    
    loader_func, task_type = datasets[dataset_name]
    X, y = loader_func()
    
    return X, y, task_type


def get_baseline_models(task_type):
    """
    Возвращает базовые модели для сравнения.
    
    Args:
        task_type (str): Тип задачи
        
    Returns:
        dict: Словарь с базовыми моделями
    """
    if task_type == 'classification':
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        
        return {
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
            'RandomForest': RandomForestClassifier(random_state=42, n_estimators=100)
        }
    else:
        from sklearn.linear_model import LinearRegression
        from sklearn.ensemble import RandomForestRegressor
        
        return {
            'LinearRegression': LinearRegression(),
            'RandomForest': RandomForestRegressor(random_state=42, n_estimators=100)
        }


def evaluate_baseline_models(X_train, X_test, y_train, y_test, task_type):
    """
    Оценивает базовые модели.
    
    Returns:
        dict: Результаты оценки базовых моделей
    """
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, mean_squared_error, r2_score
    
    baseline_models = get_baseline_models(task_type)
    results = {}
    
    for name, model in baseline_models.items():
        # Обучение
        model.fit(X_train, y_train)
        
        # Предсказания
        y_pred = model.predict(X_test)
        
        # Метрики
        if task_type == 'classification':
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'f1_macro': f1_score(y_test, y_pred, average='macro')
            }
            
            # ROC-AUC для вероятностей
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_test)
                try:
                    if len(np.unique(y_test)) == 2:
                        metrics['roc_auc'] = roc_auc_score(y_test, y_proba[:, 1])
                    else:
                        metrics['roc_auc'] = roc_auc_score(y_test, y_proba, multi_class='ovr')
                except:
                    metrics['roc_auc'] = np.nan
            else:
                metrics['roc_auc'] = np.nan
        else:
            metrics = {
                'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
                'r2': r2_score(y_test, y_pred)
            }
        
        results[name] = metrics
        print(f"{name} результаты: {metrics}")
    
    return results