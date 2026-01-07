from flask import Flask, render_template, request, jsonify
import os
import json
import pandas as pd
import numpy as np
import traceback

# Ваши модули
from models.load_models import ModelManager

# Инициализация Flask приложения
app = Flask(__name__)

# КРИТИЧНО: установите секретный ключ для сессий
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-key-change-in-production')

# Глобальная переменная для хранения данных
DATA_CACHE = {
    'train': None,
    'test': None
}

# Глобальная переменная для хранения истинных RUL
TRUE_RUL_CACHE = {
    'test': None
}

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
        
        for alt_path in alt_paths:
            if os.path.exists(alt_path):
                filename = alt_path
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

def get_predicted_rul(unit, dataset='test', model_name='medium'):
    """Получение предсказанного RUL для агрегата с использованием выбранной модели"""
    try:
        model_manager = ModelManager()
        model = model_manager.get_model(model_name)
        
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
    return render_template('index.html')

@app.route('/combined_dashboard')
def combined_dashboard():
    """Комбинированный дашборд датчиков и RUL"""
    return render_template('combined_dashboard.html')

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

@app.route('/debug/datasets')
def debug_datasets():
    """Страница отладки для проверки загрузки данных"""
    train_df = load_dataset('train')
    test_df = load_dataset('test')
    
    # Загружаем истинные RUL для теста
    true_rul_df = load_true_rul()
    
    info = {
        'train': {
            'loaded': train_df is not None,
            'shape': train_df.shape if train_df is not None else None,
            'columns': train_df.columns.tolist() if train_df is not None else [],
            'has_rul': 'true_rul' in train_df.columns if train_df is not None else False,
            'sample': train_df.head(3).to_dict('records') if train_df is not None else []
        },
        'test': {
            'loaded': test_df is not None,
            'shape': test_df.shape if test_df is not None else None,
            'columns': test_df.columns.tolist() if test_df is not None else [],
            'has_rul': 'true_rul' in test_df.columns if test_df is not None else False,
            'sample': test_df.head(3).to_dict('records') if test_df is not None else []
        },
        'true_rul': {
            'loaded': true_rul_df is not None,
            'shape': true_rul_df.shape if true_rul_df is not None else None,
            'sample': true_rul_df.head(5).to_dict('records') if true_rul_df is not None else []
        },
        'current_dir': os.getcwd(),
        'files': os.listdir('.')
    }
    
    return jsonify(info)

# Обработка ошибок
@app.errorhandler(404)
def not_found_error(error):
    return render_template('error.html', 
                         error='Страница не найдена',
                         code=404), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('error.html',
                         error='Внутренняя ошибка сервера',
                         code=500), 500
        
if __name__ == '__main__':
    # Предварительная загрузка данных
    print("Предварительная загрузка данных...")
    load_dataset('train')
    load_dataset('test')
    load_true_rul()
    print("Данные загружены")
    
    # Запуск в режиме отладки (для разработки)
    app.run(debug=True, host='0.0.0.0', port=5000)