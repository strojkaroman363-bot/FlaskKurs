import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
import os

class SensorDataVisualizer:
    """Класс для визуализации данных датчиков NASA C-MAPSS"""
    
    def __init__(self, data_dir='.'):
        self.data_dir = data_dir
        self.train_data = None
        self.test_data = None
        self.rul_data = None
        
        # Загрузка данных
        self._load_data()
        
        # Списки датчиков и настроек
        self.sensor_columns = [f'sensor_{i}' for i in range(1, 22)]
        self.setting_columns = ['setting_1', 'setting_2', 'setting_3']
        
    def _load_data(self):
        """Загрузка данных из файлов"""
        try:
            # Обучающие данные
            train_path = os.path.join(self.data_dir, 'train_FD001.txt')
            if os.path.exists(train_path):
                self.train_data = pd.read_csv(train_path, sep=' ', header=None)
                # Удаление пустых столбцов
                self.train_data = self.train_data.loc[:, (self.train_data != 0).any(axis=0)]
                if self.train_data.shape[1] == 26:
                    columns = ['unit_number', 'time'] + self.setting_columns + self.sensor_columns
                    self.train_data.columns = columns
                print(f"Обучающие данные загружены: {self.train_data.shape}")
            
            # Тестовые данные
            test_path = os.path.join(self.data_dir, 'test_FD001.txt')
            if os.path.exists(test_path):
                self.test_data = pd.read_csv(test_path, sep=' ', header=None)
                self.test_data = self.test_data.loc[:, (self.test_data != 0).any(axis=0)]
                if self.test_data.shape[1] == 26:
                    columns = ['unit_number', 'time'] + self.setting_columns + self.sensor_columns
                    self.test_data.columns = columns
                print(f"Тестовые данные загружены: {self.test_data.shape}")
            
            # RUL данные
            rul_path = os.path.join(self.data_dir, 'RUL_FD001.txt')
            if os.path.exists(rul_path):
                self.rul_data = pd.read_csv(rul_path, sep=' ', header=None)
                self.rul_data = self.rul_data.iloc[:, [0]]
                self.rul_data.columns = ['RUL']
                print(f"RUL данные загружены: {self.rul_data.shape}")
                
        except Exception as e:
            print(f"Ошибка загрузки данных: {e}")
    
    def get_unit_data(self, dataset='train', unit_number=1):
        """Получение данных конкретного агрегата"""
        if dataset == 'train' and self.train_data is not None:
            return self.train_data[self.train_data['unit_number'] == unit_number].copy()
        elif dataset == 'test' and self.test_data is not None:
            return self.test_data[self.test_data['unit_number'] == unit_number].copy()
        return None
    
    def get_sensor_plot(self, dataset='train', unit_number=1, sensors=None, 
                       plot_type='line', include_settings=False):
        """
        Создание графика показаний датчиков
        
        Args:
            dataset: 'train' или 'test'
            unit_number: номер агрегата
            sensors: список датчиков для отображения
            plot_type: тип графика ('line', 'scatter', 'bar', 'box')
            include_settings: включать ли графики настроек
            
        Returns:
            Plotly figure в формате JSON
        """
        if sensors is None:
            sensors = ['sensor_1', 'sensor_2', 'sensor_3']
        
        # Получаем данные агрегата
        unit_data = self.get_unit_data(dataset, unit_number)
        if unit_data is None or unit_data.empty:
            return None
        
        # Создаем подграфики
        if include_settings:
            # Датчики + настройки
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Показания датчиков', 'Настройки работы'),
                vertical_spacing=0.1,
                row_heights=[0.7, 0.3]
            )
        else:
            # Только датчики
            fig = make_subplots(
                rows=1, cols=1,
                subplot_titles=(f'Показания датчиков - Агрегат {unit_number}',)
            )
        
        # Цвета для графиков
        colors = px.colors.qualitative.Plotly
        
        # Добавляем трассы датчиков
        for i, sensor in enumerate(sensors):
            if sensor in unit_data.columns:
                if plot_type == 'line':
                    trace = go.Scatter(
                        x=unit_data['time'],
                        y=unit_data[sensor],
                        mode='lines',
                        name=sensor,
                        line=dict(color=colors[i % len(colors)], width=2),
                        hovertemplate=f'<b>{sensor}:</b> %{{y:.2f}}<br><b>Время:</b> %{{x}}<extra></extra>'
                    )
                elif plot_type == 'scatter':
                    trace = go.Scatter(
                        x=unit_data['time'],
                        y=unit_data[sensor],
                        mode='markers',
                        name=sensor,
                        marker=dict(color=colors[i % len(colors)], size=6),
                        hovertemplate=f'<b>{sensor}:</b> %{{y:.2f}}<br><b>Время:</b> %{{x}}<extra></extra>'
                    )
                elif plot_type == 'bar':
                    trace = go.Bar(
                        x=unit_data['time'],
                        y=unit_data[sensor],
                        name=sensor,
                        marker_color=colors[i % len(colors)],
                        hovertemplate=f'<b>{sensor}:</b> %{{y:.2f}}<br><b>Время:</b> %{{x}}<extra></extra>'
                    )
                else:  # line по умолчанию
                    trace = go.Scatter(
                        x=unit_data['time'],
                        y=unit_data[sensor],
                        mode='lines',
                        name=sensor,
                        line=dict(color=colors[i % len(colors)], width=2),
                        hovertemplate=f'<b>{sensor}:</b> %{{y:.2f}}<br><b>Время:</b> %{{x}}<extra></extra>'
                    )
                
                if include_settings:
                    fig.add_trace(trace, row=1, col=1)
                else:
                    fig.add_trace(trace)
        
        # Добавляем настройки если нужно
        if include_settings:
            for i, setting in enumerate(self.setting_columns):
                if setting in unit_data.columns:
                    trace = go.Scatter(
                        x=unit_data['time'],
                        y=unit_data[setting],
                        mode='lines',
                        name=setting,
                        line=dict(color=colors[(i + len(sensors)) % len(colors)], width=2,
                                 dash='dot'),
                        hovertemplate=f'<b>{setting}:</b> %{{y:.3f}}<br><b>Время:</b> %{{x}}<extra></extra>'
                    )
                    fig.add_trace(trace, row=2, col=1)
        
        # Настройки layout
        if include_settings:
            fig.update_xaxes(title_text="Время (циклы)", row=2, col=1)
            fig.update_yaxes(title_text="Значение датчика", row=1, col=1)
            fig.update_yaxes(title_text="Настройка", row=2, col=1)
        else:
            fig.update_xaxes(title_text="Время (циклы)")
            fig.update_yaxes(title_text="Значение датчика")
        
        fig.update_layout(
            height=600 if include_settings else 500,
            title_text=f"Агрегат {unit_number} - {dataset.upper()}",
            hovermode='x unified',
            showlegend=True,
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        
        return fig
    
    def get_sensor_statistics(self, dataset='train', unit_number=1):
        """Получение статистики по датчикам"""
        unit_data = self.get_unit_data(dataset, unit_number)
        if unit_data is None:
            return {}
        
        statistics = {}
        for sensor in self.sensor_columns:
            if sensor in unit_data.columns:
                sensor_data = unit_data[sensor]
                statistics[sensor] = {
                    'mean': float(sensor_data.mean()),
                    'std': float(sensor_data.std()),
                    'min': float(sensor_data.min()),
                    'max': float(sensor_data.max()),
                    'median': float(sensor_data.median()),
                    'q1': float(sensor_data.quantile(0.25)),
                    'q3': float(sensor_data.quantile(0.75)),
                    'range': float(sensor_data.max() - sensor_data.min()),
                    'variance': float(sensor_data.var()),
                    'count': int(sensor_data.count())
                }
        
        return statistics
    
    def get_units_list(self, dataset='train'):
        """Получение списка доступных агрегатов"""
        if dataset == 'train' and self.train_data is not None:
            units = sorted(self.train_data['unit_number'].unique().tolist())
        elif dataset == 'test' and self.test_data is not None:
            units = sorted(self.test_data['unit_number'].unique().tolist())
        else:
            units = []
        
        return units
    
    def get_sensor_correlation(self, dataset='train', unit_number=1):
        """Получение корреляции между датчиками"""
        unit_data = self.get_unit_data(dataset, unit_number)
        if unit_data is None:
            return None
        
        # Вычисляем корреляцию
        sensor_data = unit_data[self.sensor_columns]
        correlation_matrix = sensor_data.corr()
        
        # Создаем heatmap
        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.index,
            colorscale='RdBu',
            zmid=0,
            colorbar=dict(title="Корреляция")
        ))
        
        fig.update_layout(
            title=f"Корреляция датчиков - Агрегат {unit_number}",
            xaxis_title="Датчики",
            yaxis_title="Датчики",
            height=600,
            width=800
        )
        
        return fig
    
    def export_to_csv(self, dataset='train', unit_number=1, output_path=None):
        """Экспорт данных агрегата в CSV"""
        unit_data = self.get_unit_data(dataset, unit_number)
        if unit_data is None:
            return False
        
        if output_path is None:
            output_path = f"unit_{unit_number}_{dataset}_data.csv"
        
        try:
            unit_data.to_csv(output_path, index=False, encoding='utf-8')
            return True
        except Exception as e:
            print(f"Ошибка экспорта: {e}")
            return False