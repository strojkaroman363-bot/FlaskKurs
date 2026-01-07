import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    """
    Класс для обработки данных прогнозирования RUL.
    Обрабатывает загруженные файлы и подготавливает их для моделей.
    """
    
    def __init__(self):
        """Инициализация обработчика данных"""
        # Определяем названия столбцов согласно формату NASA C-MAPSS
        self.feature_columns = [
            'setting_1', 'setting_2', 'setting_3'
        ] + [f'sensor_{i}' for i in range(1, 22)]
        
        self.all_columns = ['unit_number', 'time'] + self.feature_columns
    
    def preview_data(self, filepath: str, n_rows: int = 20) -> pd.DataFrame:
        """
        Предпросмотр данных файла для отображения пользователю.
        
        Args:
            filepath: Путь к файлу
            n_rows: Количество строк для предпросмотра
            
        Returns:
            DataFrame с данными для предпросмотра
            
        Raises:
            Exception: Если файл невозможно прочитать или обработать
        """
        try:
            # Читаем файл
            df = pd.read_csv(filepath, sep=' ', header=None)
            
            # Удаляем пустые столбцы (последние два столбца в NASA данных часто пустые)
            df = df.loc[:, (df != 0).any(axis=0)]
            
            # Проверяем количество столбцов
            if df.shape[1] == 26:
                # Стандартный формат NASA
                df.columns = self.all_columns
            elif df.shape[1] == 24:
                # Без unit_number и time (только признаки)
                df.columns = self.feature_columns
                # Добавляем заглушки для unit_number и time
                df['unit_number'] = 1
                df['time'] = range(1, len(df) + 1)
            else:
                # Пытаемся угадать формат
                if df.shape[1] > 24:
                    # Предполагаем, что первые 2 столбца - unit_number и time
                    df.columns = self.all_columns[:df.shape[1]]
                else:
                    raise ValueError(
                        f"Неподдерживаемый формат данных: {df.shape[1]} столбцов. "
                        f"Ожидается 26 или 24 столбца."
                    )
            
            return df.head(n_rows)
            
        except Exception as e:
            raise Exception(f"Ошибка при чтении файла: {str(e)}")
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Загрузка полных данных для обработки.
        
        Args:
            filepath: Путь к файлу
            
        Returns:
            Полный DataFrame с данными
        """
        df = pd.read_csv(filepath, sep=' ', header=None)
        df = df.loc[:, (df != 0).any(axis=0)]
        
        if df.shape[1] == 26:
            df.columns = self.all_columns
        elif df.shape[1] == 24:
            df.columns = self.feature_columns
            df['unit_number'] = 1
            df['time'] = range(1, len(df) + 1)
        else:
            # Пытаемся адаптироваться
            if df.shape[1] > 24:
                df.columns = self.all_columns[:df.shape[1]]
            else:
                # Если столбцов меньше, чем нужно, добавляем нули
                current_cols = df.shape[1]
                missing_cols = 26 - current_cols
                for i in range(missing_cols):
                    df[current_cols + i] = 0
                df.columns = self.all_columns
        
        return df
    
    def process_for_prediction(self, df: pd.DataFrame, scaler: StandardScaler = None) -> np.ndarray:
        """
        Обработка данных для предсказания.
        
        Args:
            df: DataFrame с данными
            scaler: Предварительно обученный scaler
            
        Returns:
            Масштабированные признаки для предсказания
        """
        # Извлекаем признаки
        X = df[self.feature_columns].values
        
        # Если scaler не предоставлен, создаем новый
        if scaler is None:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
        else:
            X_scaled = scaler.transform(X)
        
        return X_scaled
    
    def aggregate_results(self, df: pd.DataFrame, predictions: np.ndarray, 
                        method: str = 'last') -> pd.DataFrame:
        """
        Агрегация результатов по агрегатам.
        
        Args:
            df: Исходный DataFrame с данными
            predictions: Предсказания модели
            method: Метод агрегации ('last', 'mean', 'min', 'max')
            
        Returns:
            DataFrame с агрегированными результатами
        """
        # Создаем DataFrame с результатами
        results = pd.DataFrame({
            'unit_number': df['unit_number'].values,
            'time': df['time'].values,
            'predicted_rul': predictions
        })
        
        # Агрегируем в зависимости от метода
        if method == 'last':
            # Берем последнее значение для каждого агрегата
            aggregated = results.groupby('unit_number').last().reset_index()
        elif method == 'mean':
            # Среднее значение
            aggregated = results.groupby('unit_number').mean().reset_index()
            aggregated['time'] = results.groupby('unit_number')['time'].last().values
        elif method == 'min':
            # Минимальное значение (консервативный подход)
            aggregated = results.groupby('unit_number').min().reset_index()
            aggregated['time'] = results.groupby('unit_number')['time'].last().values
        elif method == 'max':
            # Максимальное значение
            aggregated = results.groupby('unit_number').max().reset_index()
            aggregated['time'] = results.groupby('unit_number')['time'].last().values
        else:
            # По умолчанию - последнее значение
            aggregated = results.groupby('unit_number').last().reset_index()
        
        # Сортируем по unit_number
        aggregated = aggregated.sort_values('unit_number')
        
        # Добавляем статус на основе предсказанного RUL
        aggregated['status'] = aggregated['predicted_rul'].apply(self._get_status_label)
        
        return aggregated
    
    def _get_status_label(self, rul: float) -> str:
        """Определение статуса на основе RUL"""
        if rul < 10:
            return 'Критический'
        elif rul < 30:
            return 'Требует внимания'
        elif rul < 100:
            return 'Нормальный'
        else:
            return 'Отличный'
    
    def validate_data_format(self, filepath: str) -> tuple:
        """
        Валидация формата данных.
        
        Args:
            filepath: Путь к файлу
            
        Returns:
            Кортеж (is_valid, message, columns_count)
        """
        try:
            df = pd.read_csv(filepath, sep=' ', header=None)
            df = df.loc[:, (df != 0).any(axis=0)]
            
            columns_count = df.shape[1]
            
            if columns_count == 26:
                return True, "Формат данных соответствует NASA C-MAPSS (26 столбцов)", columns_count
            elif columns_count == 24:
                return True, "Формат данных: 24 столбца (только признаки)", columns_count
            else:
                return False, f"Неподдерживаемый формат: {columns_count} столбцов", columns_count
                
        except Exception as e:
            return False, f"Ошибка чтения файла: {str(e)}", 0
    
    def save_processed_data(self, df: pd.DataFrame, output_path: str):
        """
        Сохранение обработанных данных.
        
        Args:
            df: DataFrame для сохранения
            output_path: Путь для сохранения
        """
        df.to_csv(output_path, index=False)