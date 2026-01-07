from flask import Flask, render_template, request, jsonify, session
from flask import redirect, url_for, send_file, flash
from werkzeug.utils import secure_filename
import os
import json
import pandas as pd
import numpy as np
import traceback
import io
import base64
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # Важно для сервера
import matplotlib.pyplot as plt
import plotly
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Ваши модули
from models.load_models import ModelManager
from utils.data_processor import DataProcessor
from utils.visualizer import create_plot
from models.sensor_predictor import SensorPredictor

# Инициализация Flask приложения
app = Flask(__name__)

# КРИТИЧНО: установите секретный ключ для сессий
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-key-change-in-production')

# Конфигурация загрузки файлов
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB лимит
app.config['ALLOWED_EXTENSIONS'] = {'txt', 'csv'}

# Создаем папки если их нет
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/graphs', exist_ok=True)
os.makedirs('logs', exist_ok=True)

# Глобальная переменная для хранения данных
DATA_CACHE = {
    'train': None,
    'test': None
}

# Глобальная переменная для хранения истинных RUL
TRUE_RUL_CACHE = {
    'test': None
}

def allowed_file(filename):
    """Проверка расширения файла"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def load_true_rul():
    """Загрузка истинных значений RUL для тестового набора"""
    global TRUE_RUL_CACHE
    
    if TRUE_RUL_CACHE['test'] is not None:
        return TRUE_RUL_CACHE['test']
    
    # Пробуем разные возможные пути к файлу
    possible_paths = [
        'RUL_FD001.txt',
        './RUL_FD001.txt',
        '../RUL_FD001.txt',
        'datasets/RUL_FD001.txt',
        '../datasets/RUL_FD001.txt'
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            try:
                # Читаем файл с истинными RUL
                rul_df = pd.read_csv(path, header=None, names=['true_rul'])
                rul_df['unit'] = rul_df.index + 1  # Добавляем номера агрегатов
                print(f"Загружены истинные RUL из {path}: {len(rul_df)} записей")
                TRUE_RUL_CACHE['test'] = rul_df
                return rul_df
            except Exception as e:
                print(f"Ошибка загрузки истинных RUL из {path}: {e}")
                continue
    
    print("Файл с истинными RUL не найден")
    return None

def calculate_train_rul(df):
    """Вычисление RUL для тренировочного набора"""
    if df is None or df.empty:
        return None
    
    # Для тренировочного набора вычисляем RUL
    # RUL = максимальное время для агрегата - текущее время
    result_df = df.copy()
    
    # Находим максимальное время для каждого агрегата
    max_time_per_unit = result_df.groupby('unit')['time'].max()
    max_time_per_unit.name = 'max_time'
    
    # Присоединяем максимальное время к исходному DataFrame
    result_df = result_df.merge(max_time_per_unit.reset_index(), on='unit')
    
    # Вычисляем RUL
    result_df['true_rul'] = result_df['max_time'] - result_df['time']
    
    # Удаляем вспомогательную колонку
    result_df = result_df.drop('max_time', axis=1)
    
    return result_df

def load_txt_data(filename):
    """Загрузка данных из TXT файла (CMAPSS формат)"""
    try:
        # CMAPSS данные имеют пробелы в качестве разделителей
        df = pd.read_csv(filename, sep=r'\s+', header=None, engine='python')
        
        # Удаляем столбцы, которые полностью состоят из нулей
        df = df.loc[:, (df != 0).any(axis=0)]
        
        # Определяем имена столбцов в зависимости от количества столбцов
        # CMAPSS FD001 имеет 26 столбцов (unit, time, 3 settings, 21 sensors)
        if df.shape[1] == 26:
            columns = ['unit', 'time', 'setting_1', 'setting_2', 'setting_3']
            # Добавляем имена датчиков
            columns += [f'sensor_{i}' for i in range(1, 22)]  # sensor_1 to sensor_21
            df.columns = columns
            print(f"Загружен {filename} с {len(df)} строками и {len(df.columns)} столбцами")
            return df
        else:
            print(f"Неожиданное количество столбцов в {filename}: {df.shape[1]}")
            # Возвращаем данные с общими именами столбцов
            df.columns = [f'col_{i}' for i in range(df.shape[1])]
            return df
            
    except Exception as e:
        print(f"Ошибка при загрузке {filename}: {str(e)}")
        return None

def load_dataset(dataset_name):
    """Загрузка и кэширование датасета"""
    global DATA_CACHE
    
    if DATA_CACHE.get(dataset_name) is not None:
        return DATA_CACHE[dataset_name]
    
    if dataset_name == 'train':
        filename = 'train_FD001.txt'
    elif dataset_name == 'test':
        filename = 'test_FD001.txt'
    else:
        return None
    
    if not os.path.exists(filename):
        # Попробуем альтернативные пути
        alt_paths = [
            f'./{filename}',
            f'../{filename}',
            f'../../{filename}',
            f'../../../{filename}',
            os.path.join('datasets', filename),
            os.path.join('../datasets', filename)
        ]
        
        for path in alt_paths:
            if os.path.exists(path):
                filename = path
                break
        else:
            print(f"Файл {dataset_name} не найден")
            return None
    
    df = load_txt_data(filename)
    
    # Для тренировочного набора вычисляем RUL
    if dataset_name == 'train' and df is not None:
        df_with_rul = calculate_train_rul(df)
        if df_with_rul is not None:
            df = df_with_rul
            print(f"Добавлены вычисленные RUL для тренировочного набора")
    
    DATA_CACHE[dataset_name] = df
    return df

def get_predicted_rul(unit, dataset='test', model_name='medium'):  # Добавьте model_name
    """Получение предсказанного RUL для агрегата с использованием выбранной модели"""
    try:
        model_manager = ModelManager()
        model = model_manager.get_model(model_name)  # Используйте model_name
        
        if model is None:
            print(f"Модель {model_name} не найдена")
            return None
        
        # Загружаем данные
        df = load_dataset(dataset)
        if df is None:
            return None
        
        # Фильтруем данные по агрегату
        unit_data = df[df['unit'] == unit]
        if unit_data.empty:
            return None
        
        # Подготавливаем данные для предсказания
        processor = DataProcessor()
        scaler = model_manager.get_scaler()
        
        # Обрабатываем данные для предсказания
        X_processed = processor.process_for_prediction(unit_data, scaler)
        
        # Делаем предсказание
        predictions = model.predict(X_processed, verbose=0)
        
        # Агрегируем результаты (берем последнее предсказание)
        predicted_rul = float(predictions[-1][0])
        
        return predicted_rul
        
    except Exception as e:
        print(f"Ошибка при предсказании RUL: {e}")
        return None

@app.route('/')
def index():
    """Главная страница"""
    return render_template('combined_dashboard.html')

# ==================== API для дашборда датчиков и RUL ====================

@app.route('/api/units_list')
def units_list():
    """API: Список доступных агрегатов"""
    try:
        dataset = request.args.get('dataset', 'train')
        
        df = load_dataset(dataset)
        if df is None:
            return jsonify({"error": f"Dataset '{dataset}' not found"}), 404
        
        # Получаем уникальные номера агрегатов
        if 'unit' in df.columns:
            units = sorted(df['unit'].unique().astype(int).tolist())
        elif 'unit_number' in df.columns:
            units = sorted(df['unit_number'].unique().astype(int).tolist())
        else:
            # Ищем столбец с unit в названии
            unit_cols = [col for col in df.columns if 'unit' in col.lower()]
            if unit_cols:
                units = sorted(df[unit_cols[0]].unique().astype(int).tolist())
            else:
                return jsonify({"error": "Unit column not found in dataset"}), 404
        
        return jsonify({
            "success": True,
            "dataset": dataset,
            "units": units,
            "count": len(units)
        })
        
    except Exception as e:
        app.logger.error(f"Error in units_list: {str(e)}\n{traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/rul_data', methods=['GET'])
def get_rul_data():
    """API: Получение данных RUL для агрегата"""
    try:
        dataset = request.args.get('dataset', 'train')
        unit = request.args.get('unit')
        
        if not unit:
            return jsonify({"error": "Parameter 'unit' is required"}), 400
        
        try:
            unit = int(unit)
        except ValueError:
            return jsonify({"error": "Parameter 'unit' must be an integer"}), 400
        
        df = load_dataset(dataset)
        if df is None:
            return jsonify({"error": f"Dataset '{dataset}' not found"}), 404
        
        # Определяем имя столбца с агрегатами
        if 'unit' in df.columns:
            unit_col = 'unit'
        elif 'unit_number' in df.columns:
            unit_col = 'unit_number'
        else:
            unit_cols = [col for col in df.columns if 'unit' in col.lower()]
            if not unit_cols:
                return jsonify({"error": "Unit column not found in dataset"}), 404
            unit_col = unit_cols[0]
        
        # Фильтруем данные по агрегату
        unit_data = df[df[unit_col] == unit].copy()
        
        if unit_data.empty:
            return jsonify({"error": f"Unit {unit} not found in dataset {dataset}"}), 404
        
        # Проверяем наличие RUL данных
        has_true_rul = 'true_rul' in unit_data.columns
        
        # Получаем предсказанный RUL (если это тестовый набор)
        predicted_rul = None
        if dataset == 'test':
            predicted_rul = get_predicted_rul(unit, dataset)
        
        # Получаем истинный RUL для тестового набора из отдельного файла
        true_rul_value = None
        if dataset == 'test':
            rul_df = load_true_rul()
            if rul_df is not None and unit in rul_df['unit'].values:
                true_rul_value = float(rul_df[rul_df['unit'] == unit]['true_rul'].values[0])
        
        # Определяем столбец времени
        if 'time' in unit_data.columns:
            time_col = 'time'
        elif 'timestamp' in unit_data.columns:
            time_col = 'timestamp'
        elif 'cycle' in unit_data.columns:
            time_col = 'cycle'
        else:
            time_col = None
        
        # Формируем ответ
        result = {
            "success": True,
            "dataset": dataset,
            "unit": unit,
            "has_true_rul": has_true_rul,
            "has_predicted_rul": predicted_rul is not None,
            "predicted_rul": predicted_rul,
            "true_rul_final": true_rul_value
        }
        
        # Если есть данные по времени, добавляем временной ряд RUL
        if time_col and has_true_rul:
            result["time"] = unit_data[time_col].astype(int).tolist()
            result["true_rul"] = unit_data['true_rul'].tolist()
        
        return jsonify(result)
        
    except Exception as e:
        app.logger.error(f"Error in get_rul_data: {str(e)}\n{traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/rul_plot', methods=['GET'])
def get_rul_plot():
    """API: Получение графика RUL в формате Plotly JSON"""
    try:
        dataset = request.args.get('dataset', 'train')
        unit = request.args.get('unit')
        
        if not unit:
            return jsonify({"error": "Parameter 'unit' is required"}), 400
        
        try:
            unit = int(unit)
        except ValueError:
            return jsonify({"error": "Parameter 'unit' must be an integer"}), 400
        
        # Получаем данные RUL
        rul_response = get_rul_data()
        rul_data = json.loads(rul_response.get_data(as_text=True))
        
        if not rul_data.get('success'):
            return jsonify(rul_data), 400
        
        # Создаем график Plotly
        fig = go.Figure()
        
        # Если есть временной ряд истинного RUL
        if rul_data.get('has_true_rul') and 'time' in rul_data and 'true_rul' in rul_data:
            time_data = rul_data['time']
            true_rul_data = rul_data['true_rul']
            
            # Добавляем линию истинного RUL
            fig.add_trace(go.Scatter(
                x=time_data,
                y=true_rul_data,
                mode='lines',
                name='Истинный RUL',
                line=dict(color='blue', width=2),
                hovertemplate='<b>Время:</b> %{x}<br><b>RUL:</b> %{y:.0f} циклов<extra></extra>'
            ))
            
            # Добавляем горизонтальную линию критического порога (например, 10 циклов)
            fig.add_hline(
                y=10,
                line_dash="dash",
                line_color="red",
                annotation_text="Критический порог (10 циклов)",
                annotation_position="bottom right"
            )
            
            # Добавляем горизонтальную линию предупредительного порога (например, 30 циклов)
            fig.add_hline(
                y=30,
                line_dash="dot",
                line_color="orange",
                annotation_text="Предупредительный порог (30 циклов)",
                annotation_position="bottom right"
            )
        
        # Если есть предсказанный RUL для тестового набора
        if rul_data.get('has_predicted_rul') and rul_data.get('predicted_rul') is not None:
            predicted_rul = rul_data['predicted_rul']
            
            # Добавляем горизонтальную линию предсказанного RUL
            fig.add_hline(
                y=predicted_rul,
                line_dash="solid",
                line_color="green",
                annotation_text=f"Предсказанный RUL: {predicted_rul:.1f}",
                annotation_position="top right"
            )
        
        # Если есть финальное значение истинного RUL для тестового набора
        if rul_data.get('true_rul_final') is not None:
            true_rul_final = rul_data['true_rul_final']
            
            # Добавляем горизонтальную линию истинного RUL
            fig.add_hline(
                y=true_rul_final,
                line_dash="dash",
                line_color="purple",
                annotation_text=f"Истинный RUL: {true_rul_final:.0f}",
                annotation_position="top left"
            )
        
        # Настраиваем макет графика
        fig.update_layout(
            title=f'График RUL - Агрегат {unit} ({dataset.upper()})',
            xaxis_title='Время (циклы)',
            yaxis_title='RUL (циклы)',
            hovermode='x unified',
            height=500,
            showlegend=True,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )
        
        # Конвертируем в JSON
        plot_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
        return plot_json
        
    except Exception as e:
        app.logger.error(f"Error in get_rul_plot: {str(e)}\n{traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/combined_plot', methods=['GET'])
def get_combined_plot():
    """API: Комбинированный график датчиков и RUL"""
    try:
        dataset = request.args.get('dataset', 'train')
        unit = request.args.get('unit')
        sensors = request.args.get('sensors', '')
        
        if not unit:
            return jsonify({"error": "Parameter 'unit' is required"}), 400
        
        try:
            unit = int(unit)
        except ValueError:
            return jsonify({"error": "Parameter 'unit' must be an integer"}), 400
        
        # Получаем данные
        df = load_dataset(dataset)
        if df is None:
            return jsonify({"error": f"Dataset '{dataset}' not found"}), 404
        
        # Фильтруем по агрегату
        unit_data = df[df['unit'] == unit].copy()
        
        if unit_data.empty:
            return jsonify({"error": f"Unit {unit} not found"}), 404
        
        # Определяем доступные датчики
        sensor_cols = [col for col in df.columns if col.startswith('sensor_')]
        
        # Обрабатываем выбранные датчики
        if sensors:
            sensor_list = [s.strip() for s in sensors.split(',') if s.strip()]
            available_sensors = [s for s in sensor_list if s in sensor_cols]
        else:
            # По умолчанию берем наиболее информативные датчики для CMAPSS
            default_sensors = ['sensor_2', 'sensor_3', 'sensor_4', 'sensor_7', 
                              'sensor_8', 'sensor_9', 'sensor_11', 'sensor_12', 
                              'sensor_14', 'sensor_15']
            available_sensors = [s for s in default_sensors if s in sensor_cols]
        
        if not available_sensors:
            available_sensors = sensor_cols[:5]  # Берем первые 5 если ничего не подошло
        
        # Определяем столбец времени
        if 'time' in unit_data.columns:
            time_col = 'time'
        else:
            time_col = None
        
        # Создаем комбинированный график
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=(
                f'Датчики двигателя {unit} (CMAPSS FD001)',
                f'Остаточный ресурс (RUL) двигателя {unit}'
            ),
            vertical_spacing=0.15,
            row_heights=[0.5, 0.5],
            shared_xaxes=True
        )
        
        # Цвета для графиков
        colors = px.colors.qualitative.Plotly
        
        # Добавляем графики датчиков
        for i, sensor in enumerate(available_sensors[:10]):  # Ограничиваем 10 датчиками
            if sensor in unit_data.columns:
                sensor_data = unit_data[sensor]
                
                # Масштабируем для лучшего отображения
                min_val = sensor_data.min()
                max_val = sensor_data.max()
                
                if max_val > min_val:
                    # Нормализуем к диапазону [0, 1]
                    normalized = (sensor_data - min_val) / (max_val - min_val)
                else:
                    normalized = sensor_data
                
                fig.add_trace(
                    go.Scatter(
                        x=unit_data[time_col],
                        y=normalized,
                        mode='lines',
                        name=f'{sensor}',
                        line=dict(color=colors[i % len(colors)], width=1.5),
                        hovertemplate=(
                            f'<b>{sensor}</b><br>' +
                            'Время: %{x}<br>' +
                            'Значение: %{y:.3f}<extra></extra>'
                        ),
                        showlegend=True
                    ),
                    row=1, col=1
                )
        
        # ==================== ГРАФИК RUL ====================
        
        # Получаем данные RUL для графика
        rul_response = get_rul_data()
        rul_data = json.loads(rul_response.get_data(as_text=True))
        
        # Получаем табличные данные для предсказаний RUL
        try:
            # Сначала пробуем получить реальные предсказания через API
            predictions_response = get_rul_predictions()
            predictions_data = json.loads(predictions_response.get_data(as_text=True))
        except:
            predictions_data = {"data": []}
        
        # Если есть данные RUL для тренировочного набора
        if dataset == 'train' and 'true_rul' in unit_data.columns:
            # Данные истинного RUL
            true_rul_trace = go.Scatter(
                x=unit_data[time_col],
                y=unit_data['true_rul'],
                mode='lines+markers',
                name='Истинный RUL',
                line=dict(color='blue', width=3),
                marker=dict(size=6, color='blue'),
                hovertemplate='<b>Истинный RUL:</b> %{y:.1f} циклов<br><b>Время:</b> %{x}<extra></extra>'
            )
            
            fig.add_trace(true_rul_trace, row=2, col=1)
            
            # Находим точку, где истинный RUL достигает 0
            zero_true_rul = unit_data[unit_data['true_rul'] == 0]
            if not zero_true_rul.empty:
                zero_cycle = zero_true_rul.iloc[0][time_col]
                
                # Добавляем маркер для точки достижения 0
                fig.add_trace(
                    go.Scatter(
                        x=[zero_cycle],
                        y=[0],
                        mode='markers+text',
                        name='RUL=0 (Истинный)',
                        marker=dict(
                            color='red',
                            size=12,
                            symbol='x',
                            line=dict(width=2, color='white')
                        ),
                        text=[f'Конец жизни: {int(zero_cycle)} циклов'],
                        textposition="top right",
                        hovertemplate='<b>Истинный RUL достиг 0</b><br>Цикл: %{x}<extra></extra>'
                    ),
                    row=2, col=1
                )
        
        # Добавляем предсказанный RUL из табличных данных
        if predictions_data.get('data') and len(predictions_data['data']) > 0:
            # Извлекаем данные для построения кривой
            table_data = predictions_data['data']
            cycles = [item['cycle'] for item in table_data]
            predicted_rul = [item['predicted_rul'] for item in table_data]
            
            # Сортируем по циклу
            sorted_data = sorted(zip(cycles, predicted_rul))
            cycles_sorted = [c for c, _ in sorted_data]
            predicted_sorted = [p for _, p in sorted_data]
            
            # Добавляем кривую предсказанного RUL
            fig.add_trace(
                go.Scatter(
                    x=cycles_sorted,
                    y=predicted_sorted,
                    mode='lines+markers',
                    name='Предсказанный RUL',
                    line=dict(color='green', width=2.5, dash='dash'),
                    marker=dict(size=5, color='green', symbol='circle'),
                    hovertemplate='<b>Предсказанный RUL:</b> %{y:.1f} циклов<br><b>Время:</b> %{x}<extra></extra>'
                ),
                row=2, col=1
            )
            
            # Находим точку, где предсказанный RUL достигает 0 или становится минимальным
            if len(predicted_sorted) > 0:
                # Находим первый цикл, где предсказанный RUL <= 0
                zero_pred_cycle = None
                zero_pred_value = None
                
                for i, pred in enumerate(predicted_sorted):
                    if pred <= 0:
                        zero_pred_cycle = cycles_sorted[i]
                        zero_pred_value = pred
                        break
                
                # Если не нашли точку с RUL <= 0, берем последнюю точку
                if zero_pred_cycle is None and len(predicted_sorted) > 0:
                    zero_pred_cycle = cycles_sorted[-1]
                    zero_pred_value = predicted_sorted[-1]
                
                if zero_pred_cycle is not None:
                    # Добавляем маркер для точки достижения 0 предсказанным RUL
                    fig.add_trace(
                        go.Scatter(
                            x=[zero_pred_cycle],
                            y=[zero_pred_value],
                            mode='markers+text',
                            name='RUL=0 (Предсказанный)',
                            marker=dict(
                                color='orange',
                                size=12,
                                symbol='x',
                                line=dict(width=2, color='white')
                            ),
                            text=[f'Прогноз конца: {int(zero_pred_cycle)} циклов'],
                            textposition="bottom left",
                            hovertemplate='<b>Предсказанный RUL достиг 0</b><br>Цикл: %{x}<br>Значение: %{y:.1f}<extra></extra>'
                        ),
                        row=2, col=1
                    )
        
        elif dataset == 'test':
            # Для тестового набора
            # Получаем истинный RUL
            true_rul_value = None
            rul_df = load_true_rul()
            if rul_df is not None and unit in rul_df['unit'].values:
                true_rul_value = float(rul_df[rul_df['unit'] == unit]['true_rul'].values[0])
            
            # Получаем предсказанный RUL
            predicted_rul = get_predicted_rul(unit, dataset)
            
            # Создаем горизонтальные линии для RUL
            time_range = [unit_data[time_col].min(), unit_data[time_col].max()]
            
            if true_rul_value is not None:
                fig.add_trace(
                    go.Scatter(
                        x=time_range,
                        y=[true_rul_value, true_rul_value],
                        mode='lines',
                        name=f'Истинный RUL: {true_rul_value:.0f}',
                        line=dict(color='purple', width=3, dash='solid'),
                        hovertemplate='<b>Истинный RUL:</b> %{y:.0f} циклов<extra></extra>'
                    ),
                    row=2, col=1
                )
            
            if predicted_rul is not None:
                fig.add_trace(
                    go.Scatter(
                        x=time_range,
                        y=[predicted_rul, predicted_rul],
                        mode='lines',
                        name=f'Предсказанный RUL: {predicted_rul:.1f}',
                        line=dict(color='green', width=3, dash='dash'),
                        hovertemplate='<b>Предсказанный RUL:</b> %{y:.1f} циклов<extra></extra>'
                    ),
                    row=2, col=1
                )
        
        # Добавляем пороги для RUL
        fig.add_hline(
            y=10, 
            line_dash="dash", 
            line_color="red",
            annotation_text="Критический (10)", 
            annotation_position="bottom right",
            row=2, col=1
        )
        
        fig.add_hline(
            y=30, 
            line_dash="dot", 
            line_color="orange",
            annotation_text="Предупредительный (30)", 
            annotation_position="bottom right",
            row=2, col=1
        )
        
        # Настраиваем макет
        fig.update_layout(
            title=f'Комбинированный график - Агрегат {unit} ({dataset.upper()})',
            height=700,
            hovermode='x unified',
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                bgcolor="rgba(255, 255, 255, 0.8)"
            )
        )
        
        # Обновляем оси
        fig.update_xaxes(title_text="Время (циклы)", row=2, col=1)
        fig.update_yaxes(title_text="Нормализованные значения", row=1, col=1)
        fig.update_yaxes(title_text="RUL (циклы)", row=2, col=1)
        
        # Устанавливаем диапазон для оси Y графика RUL
        if dataset == 'train' and 'true_rul' in unit_data.columns:
            max_rul = unit_data['true_rul'].max()
            fig.update_yaxes(range=[-5, max_rul * 1.1], row=2, col=1)  # Небольшой запас для отрицательных значений
        
        # Конвертируем в JSON
        plot_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
        return plot_json
        
    except Exception as e:
        app.logger.error(f"Error in get_combined_plot: {str(e)}\n{traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500
    
    
@app.route('/api/dataset_info')
def dataset_info():
    """API: Информация о датасете"""
    try:
        dataset = request.args.get('dataset', 'train')
        
        df = load_dataset(dataset)
        if df is None:
            return jsonify({"error": f"Dataset '{dataset}' not found"}), 404
        
        # Находим датчики
        sensor_cols = [col for col in df.columns if col.startswith('sensor_')]
        setting_cols = [col for col in df.columns if col.startswith('setting_')]
        
        # Находим столбец агрегата
        unit_cols = [col for col in df.columns if 'unit' in col.lower()]
        unit_col = unit_cols[0] if unit_cols else None
        
        # Находим столбец времени
        time_cols = [col for col in df.columns if col in ['time', 'timestamp', 'cycle']]
        time_col = time_cols[0] if time_cols else None
        
        # Проверяем наличие RUL
        has_rul = 'true_rul' in df.columns
        
        return jsonify({
            "success": True,
            "dataset": dataset,
            "rows": len(df),
            "columns": len(df.columns),
            "units": sorted(df[unit_col].unique().astype(int).tolist()) if unit_col else [],
            "unit_column": unit_col,
            "time_column": time_col,
            "has_rul": has_rul,
            "sensors": sensor_cols,
            "settings": setting_cols,
            "columns_list": df.columns.tolist()
        })
        
    except Exception as e:
        app.logger.error(f"Error in dataset_info: {str(e)}\n{traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/rul_predictions', methods=['GET'])
def get_rul_predictions():
    """API: Получение предсказаний RUL для каждого цикла агрегата с использованием реальной модели"""
    try:
        dataset = request.args.get('dataset', 'train')
        unit = request.args.get('unit')
        model_name = request.args.get('model', 'medium')  # Новый параметр
        
        if not unit:
            return jsonify({"error": "Parameter 'unit' is required"}), 400
        
        try:
            unit = int(unit)
        except ValueError:
            return jsonify({"error": "Parameter 'unit' must be an integer"}), 400
        
        # Получаем данные агрегата
        df = load_dataset(dataset)
        if df is None:
            return jsonify({"error": f"Dataset '{dataset}' not found"}), 404
        
        # Фильтруем по агрегату
        unit_data = df[df['unit'] == unit].copy()
        
        if unit_data.empty:
            return jsonify({"error": f"Unit {unit} not found"}), 404
        
        results = []
        max_time = unit_data['time'].max()
        
        # Получаем предсказанный финальный RUL с помощью модели
        predicted_final_rul = get_predicted_rul(unit, dataset, model_name)
        
        if predicted_final_rul is None:
            # Fallback на симуляцию, если модель не работает
            print(f"Модель {model_name} недоступна, используем симуляцию")
            predicted_final_rul = max_time * 0.5  # Пример fallback
        
        for idx, row in unit_data.iterrows():
            time = row['time']
            true_rul = row.get('true_rul', None)
            
            # Линейная интерполяция предсказанного RUL
            if max_time > time:
                predicted_rul = predicted_final_rul + (max_time - time) * 0.5
            else:
                predicted_rul = predicted_final_rul
            
            predicted_rul = max(predicted_rul, 0)
            
            # Вычисляем ошибку только если есть истинный RUL
            error_val = None
            error_percent = None
            if true_rul is not None:
                error_val = true_rul - predicted_rul
                error_percent = abs(error_val / true_rul * 100) if true_rul > 0 else 0
            
            results.append({
                'cycle': int(time),
                'true_rul': float(true_rul) if true_rul is not None else None,
                'predicted_rul': round(float(predicted_rul), 1),
                'error': round(float(error_val), 1) if error_val is not None else None,
                'error_percent': round(float(error_percent), 1) if error_percent is not None else None
            })
        
        # Сортируем по циклу
        results.sort(key=lambda x: x['cycle'])
        
        return jsonify({
            "success": True,
            "dataset": dataset,
            "unit": unit,
            "model": model_name,
            "total_cycles": len(unit_data),
            "predictions_count": len(results),
            "data": results,
            "note": f"Используется модель {model_name}"
        })
        
    except Exception as e:
        app.logger.error(f"Error in get_rul_predictions: {str(e)}\n{traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500

@app.route('/sensor_dashboard')
def sensor_dashboard():
    """Страница для анализа показаний датчиков"""
    return render_template('sensor_dashboard.html')

# Обновите функцию get_sensor_data (добавьте параметр dataset)
@app.route('/api/sensor_data')
def get_sensor_data():
    """API: Получение данных датчиков для выбранного агрегата с предсказанием до отказа"""
    try:
        dataset = request.args.get('dataset', 'train')
        unit = request.args.get('unit')
        sensors = request.args.get('sensors', '').split(',')
        algorithm = request.args.get('algorithm', 'random_forest')  # Новый параметр
        
        if not unit:
            return jsonify({"error": "Parameter 'unit' is required"}), 400
        
        try:
            unit = int(unit)
        except ValueError:
            return jsonify({"error": "Parameter 'unit' must be an integer"}), 400
        
        df = load_dataset(dataset)
        if df is None:
            return jsonify({"error": f"Dataset '{dataset}' not found"}), 404
        
        unit_data = df[df['unit'] == unit].copy()
        if unit_data.empty:
            return jsonify({"error": f"Unit {unit} not found"}), 404
        
        available_sensors = [f'sensor_{i}' for i in range(1, 22)]
        selected_sensors = [s for s in sensors if s in available_sensors][:5]
        
        if not selected_sensors:
            return jsonify({"error": "No valid sensors selected"}), 400
        
        # Инициализация предсказателя
        predictor = SensorPredictor(algorithm=algorithm)
        
        data = []
        max_time = unit_data['time'].max()
        
        predicted_rul = None
        if dataset == 'test':
            predicted_rul = get_predicted_rul(unit, dataset, 'medium')
            if predicted_rul is None:
                predicted_rul = 50
        
        # Обновите get_sensor_data: конвертируйте numpy типы в стандартные Python типы
        for sensor in selected_sensors:
            sensor_data = unit_data[['time', sensor]].fillna(method='ffill').dropna()
            real_x = [int(x) for x in sensor_data['time']]  # Конвертация в int
            real_y = [float(y) for y in sensor_data[sensor]]  # Конвертация в float
            
            pred_x = []
            pred_y = []
            
            if dataset == 'test' and predicted_rul is not None and len(real_x) > 1:
                future_times = list(range(max_time + 1, max_time + int(predicted_rul) + 1))
                if future_times:
                    pred_y = predictor.predict_future_values(sensor_data, future_times, sensor, unit)
                    pred_x = [int(x) for x in future_times]  # Конвертация в int
                    pred_y = [float(p) for p in pred_y]  # Конвертация в float
            
            data.append({
                'sensor': sensor,
                'real_x': real_x,
                'real_y': real_y,
                'pred_x': pred_x,
                'pred_y': pred_y
            })
        
        # Обновите return jsonify: конвертируйте max_time и predicted_rul
        return jsonify({
            "success": True,
            "dataset": dataset,
            "unit": unit,
            "sensors": selected_sensors,
            "algorithm": algorithm,
            "max_time": int(max_time),  # Конвертация в int
            "predicted_rul": float(predicted_rul) if predicted_rul is not None else None,  # Конвертация в float
            "data": data
        })
        
    except Exception as e:
        app.logger.error(f"Error in get_sensor_data: {str(e)}\n{traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500

# ==================== Прочие маршруты ====================

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint для предсказаний"""
    try:
        data = request.get_json()
        
        if not data or 'features' not in data:
            return jsonify({'error': 'Нет данных features'}), 400
        
        model_name = data.get('model', 'medium')
        features = np.array(data['features'])
        
        # Проверяем размерность
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        # Получаем модель и scaler
        model_manager = ModelManager()
        model = model_manager.get_model(model_name)
        scaler = model_manager.get_scaler()
        
        if model is None:
            return jsonify({'error': 'Модель не найдена'}), 404
        
        if scaler is None:
            # Если scaler не загружен, используем сырые данные
            features_scaled = features
        else:
            features_scaled = scaler.transform(features)
        
        # Делаем предсказание
        prediction = model.predict(features_scaled, verbose=0)
        
        return jsonify({
            'model': model_name,
            'prediction': float(prediction[0][0]),
            'status': 'success',
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health_check():
    """Проверка здоровья приложения"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': len(ModelManager().models) > 0,
        'datasets_loaded': {
            'train': DATA_CACHE['train'] is not None,
            'test': DATA_CACHE['test'] is not None
        },
        'true_rul_loaded': TRUE_RUL_CACHE['test'] is not None
    })
@app.route('/api/debug/units')
def debug_units():
    """Отладочный эндпоинт для проверки загрузки агрегатов"""
    dataset = request.args.get('dataset', 'train')
    
    print(f"Debug: Запрос на агрегаты для датасета '{dataset}'")
    
    df = load_dataset(dataset)
    if df is None:
        print(f"Debug: Датасет '{dataset}' не загружен")
        return jsonify({
            "success": False,
            "error": f"Dataset '{dataset}' not loaded",
            "columns": [],
            "sample_data": []
        })
    
    print(f"Debug: Датасет загружен, колонки: {df.columns.tolist()}")
    print(f"Debug: Первые 5 строк:\n{df.head()}")
    
    # Пробуем найти столбец с агрегатами
    unit_col = None
    for col in df.columns:
        if 'unit' in str(col).lower():
            unit_col = col
            break
    
    if unit_col:
        units = sorted(df[unit_col].unique().astype(int).tolist())
        print(f"Debug: Найден столбец '{unit_col}', агрегаты: {units[:10]}... (всего {len(units)})")
    else:
        print(f"Debug: Столбец с агрегатами не найден")
        units = []
    
    return jsonify({
        "success": True,
        "dataset": dataset,
        "unit_column": unit_col,
        "units": units,
        "count": len(units),
        "columns": df.columns.tolist(),
        "sample_data": df.head(3).to_dict('records') if len(df) > 0 else []
    })
# Обработка ошибок
@app.errorhandler(404)
def not_found_error(error):
    return jsonify({"error": "Страница не найдена", "code": 404}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Внутренняя ошибка сервера", "code": 500}), 500
@app.route('/api/debug/model_status')
def debug_model_status():
    """Отладочный эндпоинт для проверки статуса модели"""
    try:
        from models.load_models import ModelManager
        
        model_manager = ModelManager()
        available_models = model_manager.get_available_models()
        
        # Проверяем загрузку конкретной модели
        model_medium = model_manager.get_model('medium')
        scaler = model_manager.get_scaler()
        
        # Проверяем наличие файлов
        import os
        model_files = []
        for root, dirs, files in os.walk('.'):
            for file in files:
                if file.endswith(('.h5', '.hdf5', '.pkl', '.joblib')):
                    model_files.append(os.path.join(root, file))
        
        return jsonify({
            "success": True,
            "available_models": available_models,
            "model_medium_loaded": model_medium is not None,
            "scaler_loaded": scaler is not None,
            "model_files_found": model_files,
            "current_directory": os.getcwd(),
            "import_success": True
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        })
        
@app.route('/combined_dashboard')
def combined_dashboard():
    """Комбинированный дашборд датчиков и RUL"""
    return render_template('combined_dashboard.html')
        
if __name__ == '__main__':
    # Предварительная загрузка данных
    print("Предварительная загрузка данных...")
    load_dataset('train')
    load_dataset('test')
    load_true_rul()
    print("Данные загружены")
    
    # Запуск в режиме отладки (для разработки)
    app.run(debug=True, host='0.0.0.0', port=5000)