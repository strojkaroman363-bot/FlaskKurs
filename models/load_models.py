import os
import tensorflow as tf
from typing import Optional, Dict
from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib

# Импортируйте кастомные функции
from models.losses import rul_custom_loss, score_function

class ModelManager:
    """
    Менеджер для загрузки и управления моделями машинного обучения.
    Загружает все модели при инициализации и предоставляет к ним доступ.
    """
    
    def __init__(self, models_dir: str = None):
        """
        Инициализация менеджера моделей.
        
        Args:
            models_dir: Путь к директории с моделями. 
                    По умолчанию './models/final_models'
        """
        if models_dir is None:
            # Определяем путь относительно расположения этого файла
            current_dir = os.path.dirname(os.path.abspath(__file__))
            models_dir = os.path.join(current_dir, '..', 'models', 'final_models')
        
        self.models_dir = os.path.abspath(models_dir)
        self.models: Dict[str, tf.keras.Model] = {}
        self.scaler: Optional[StandardScaler] = None
        self.models_info: Dict[str, Dict[str, str]] = {}
        
        self.load_models()
        self.load_scaler()

    def load_models(self):
        """Загрузка всех моделей"""
        print(f"Загрузка моделей из: {self.models_dir}")
        
        # Определяем файлы моделей
        model_files = {
            'simple': 'simple_rul_model.keras',
            'medium': 'medium_rul_model.keras', 
            'complex': 'complex_rul_model.keras'
        }
        
        # Загружаем каждую модель
        for name, filename in model_files.items():
            model_path = os.path.join(self.models_dir, filename)
            
            if os.path.exists(model_path):
                try:
                    # Передайте custom_objects при загрузке
                    self.models[name] = tf.keras.models.load_model(model_path, custom_objects={
                        'rul_custom_loss': rul_custom_loss,
                        'score_function': score_function
                    })
                    print(f"✓ Модель '{name}' успешно загружена")
                except Exception as e:
                    print(f"✗ Ошибка загрузки модели '{name}': {e}")
                    self.models[name] = None
            else:
                print(f"✗ Файл модели '{name}' не найден: {model_path}")
                self.models[name] = None
    
    def get_model(self, model_name: str) -> Optional[tf.keras.Model]:
        """
        Получение модели по имени.
        
        Args:
            model_name: Имя модели ('simple', 'medium', 'complex')
        
        Returns:
            Загруженная модель или None если не найдена
        """
        model = self.models.get(model_name)
        
        if model is None and model_name in self.models:
            print(f"Модель '{model_name}' не была загружена")
        
        return model
    
    def load_scaler(self):
        """Загрузка scaler"""
        scaler_path = os.path.join(self.models_dir, 'scaler.pkl')  # Предполагаю, что scaler сохранен отдельно
        if os.path.exists(scaler_path):
            try:
                self.scaler = joblib.load(scaler_path)
                print("✓ Scaler успешно загружен")
            except Exception as e:
                print(f"✗ Ошибка загрузки scaler: {e}")
        else:
            print(f"✗ Файл scaler не найден: {scaler_path}")
    
    def get_scaler(self) -> Optional[StandardScaler]:
        """Получение загруженного scaler"""
        return self.scaler
    
    def get_available_models(self) -> Dict[str, Dict[str, str]]:
        """
        Получение информации о доступных моделях.
        
        Returns:
            Словарь с информацией о моделях
        """
        models_info = {
            'simple': {
                'name': 'Простая MLP',
                'description': 'Нейронная сеть с 2 скрытыми слоями',
                'recommended_for': 'Быстрые предсказания при ограниченных ресурсах',
                'speed': 'Быстрая',
                'accuracy': 'Средняя',
                'complexity': 'Низкая'
            },
            'medium': {
                'name': 'Средняя MLP', 
                'description': 'Нейронная сеть с 4 скрытыми слоями и Dropout',
                'recommended_for': 'Оптимальное соотношение точности и скорости',
                'speed': 'Средняя',
                'accuracy': 'Высокая', 
                'complexity': 'Средняя'
            },
            'complex': {
                'name': 'Сложная модель',
                'description': 'Глубокая сеть с механизмами внимания',
                'recommended_for': 'Максимальная точность прогнозирования',
                'speed': 'Медленная',
                'accuracy': 'Очень высокая',
                'complexity': 'Высокая'
            }
        }
        
        # Фильтруем только загруженные модели
        available_models = {}
        for key, info in models_info.items():
            if key in self.models and self.models[key] is not None:
                available_models[key] = info
        
        return available_models
    
    def predict(self, model_name: str, features: np.ndarray) -> np.ndarray:
        """
        Выполнение предсказания с помощью указанной модели.
        
        Args:
            model_name: Имя модели
            features: Входные признаки
            
        Returns:
            Предсказания модели
        """
        model = self.get_model(model_name)
        
        if model is None:
            raise ValueError(f"Модель '{model_name}' не найдена")
        
        # Проверяем размерность признаков
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        # Выполняем предсказание
        predictions = model.predict(features, verbose=0)
        
        return predictions.flatten()
    
    def get_model_summary(self, model_name: str) -> str:
        """
        Получение текстового описания архитектуры модели.
        
        Args:
            model_name: Имя модели
            
        Returns:
            Строка с описанием модели
        """
        model = self.get_model(model_name)
        
        if model is None:
            return f"Модель '{model_name}' не найдена"
        
        # Собираем информацию о модели
        summary_lines = []
        model.summary(print_fn=lambda x: summary_lines.append(x))
        
        return '\n'.join(summary_lines)