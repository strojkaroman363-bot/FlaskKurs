from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import numpy as np
import pandas as pd
import joblib
import os
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SensorPredictor:
    def __init__(self, algorithm='random_forest', cache_dir='models/final_models'):
        """
        Инициализация предсказателя сенсоров
        
        Args:
            algorithm: 'random_forest' или 'neural_network'
            cache_dir: директория для кеширования моделей
        """
        self.algorithm = algorithm
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        
    def _get_model_path(self, unit, sensor_name):
        """Получение пути к файлу модели"""
        return os.path.join(self.cache_dir, f'sensor_{unit}_{sensor_name}_{self.algorithm}.pkl')
    
    def _load_model(self, unit, sensor_name):
        """Загрузка модели из кеша"""
        path = self._get_model_path(unit, sensor_name)
        if os.path.exists(path):
            logging.info(f"Загрузка модели из кеша: {path}")
            return joblib.load(path)
        return None
    
    def _save_model(self, model, unit, sensor_name):
        """Сохранение модели в кеш"""
        path = self._get_model_path(unit, sensor_name)
        joblib.dump(model, path)
        logging.info(f"Модель сохранена в кеш: {path}")
    
    def predict_future_values(self, time_series, future_times, sensor_name, unit):
        """
        Предсказание будущих значений сенсора с кешированием
        
        Args:
            time_series: DataFrame с колонками 'time' и sensor_name
            future_times: список будущих временных точек
            sensor_name: имя колонки сенсора
            unit: номер агрегата
            
        Returns:
            список предсказанных значений
        """
        if len(time_series) < 2:
            return []
        
        # Попытка загрузки из кеша
        model = self._load_model(unit, sensor_name)
        
        if model is None:
            # Подготовка данных
            X = time_series['time'].values.reshape(-1, 1)
            y = time_series[sensor_name].values
            
            # Выбор алгоритма
            if self.algorithm == 'random_forest':
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            elif self.algorithm == 'neural_network':
                model = MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=500, random_state=42)
            else:
                raise ValueError("Неподдерживаемый алгоритм")
            
            # Обучение модели
            logging.info(f"Обучение модели {self.algorithm} для сенсора {sensor_name} агрегата {unit}...")
            model.fit(X, y)
            logging.info(f"Модель {self.algorithm} обучена для сенсора {sensor_name} агрегата {unit}")
            
            # Сохранение в кеш
            self._save_model(model, unit, sensor_name)
        
        # Предсказание
        future_X = np.array(future_times).reshape(-1, 1)
        predictions = model.predict(future_X)
        
        return predictions.tolist()