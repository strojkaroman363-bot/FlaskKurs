#!/usr/bin/env python3
"""
Скрипт запуска Flask приложения RUL Predictor
"""

import os
import sys
from app import app

def check_dependencies():
    """Проверка необходимых зависимостей"""
    required_dirs = [
        'models',
        'models/final_models',
        'static',
        'static/css',
        'static/js',
        'static/images',
        'templates',
        'uploads',
        'utils'
    ]
    
    required_files = [
        'models/load_models.py',
        'utils/data_processor.py',
        'utils/visualizer.py',
        'templates/base.html',
        'templates/index.html',
        'templates/upload.html',
        'templates/results.html'
    ]
    
    print("Проверка структуры проекта...")
    
    for directory in required_dirs:
        if not os.path.exists(directory):
            print(f"  Создаю директорию: {directory}")
            os.makedirs(directory, exist_ok=True)
        else:
            print(f"  ✓ Директория существует: {directory}")
    
    for file in required_files:
        if not os.path.exists(file):
            print(f"  ⚠ Файл отсутствует: {file}")
        else:
            print(f"  ✓ Файл существует: {file}")
    
    # Проверка моделей
    model_files = [
        'models/final_models/simple_rul_model.keras',
        'models/final_models/medium_rul_model.keras',
        'models/final_models/complex_rul_model.keras',
        'models/final_models/scaler.pkl'
    ]
    
    print("\nПроверка моделей...")
    for model_file in model_files:
        if os.path.exists(model_file):
            print(f"  ✓ Модель найдена: {model_file}")
        else:
            print(f"  ⚠ Модель отсутствует: {model_file}")
            print(f"     Запустите обучение моделей из вашего исходного кода")
    
    return True

def setup_environment():
    """Настройка окружения"""
    # Установка переменных окружения
    os.environ['FLASK_ENV'] = 'development'
    os.environ['FLASK_APP'] = 'app.py'
    
    # Создание секретного ключа если его нет
    if not app.config['SECRET_KEY'] or app.config['SECRET_KEY'] == 'dev-key-change-in-production':
        import secrets
        app.config['SECRET_KEY'] = secrets.token_hex(32)
        print(f"\nСгенерирован новый секретный ключ: {app.config['SECRET_KEY'][:16]}...")

def main():
    """Основная функция запуска"""
    print("=" * 60)
    print("RUL Predictor - Система прогнозирования остаточного ресурса")
    print("=" * 60)
    
    # Проверка зависимостей
    if not check_dependencies():
        print("\n❌ Не все зависимости удовлетворены. Завершение.")
        sys.exit(1)
    
    # Настройка окружения
    setup_environment()
    
    # Запуск приложения
    print("\n" + "=" * 60)
    print("Запуск Flask приложения...")
    print(f"Сервер будет доступен по адресу: http://localhost:5000")
    print("Для остановки сервера нажмите Ctrl+C")
    print("=" * 60 + "\n")
    
    try:
        app.run(
            host='0.0.0.0',
            port=5000,
            debug=True,
            threaded=True
        )
    except KeyboardInterrupt:
        print("\n\nСервер остановлен пользователем")
    except Exception as e:
        print(f"\n❌ Ошибка при запуске сервера: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()