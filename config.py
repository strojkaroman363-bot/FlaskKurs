import os
from datetime import timedelta

class Config:
    """Базовая конфигурация"""
    # Безопасность
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-key-change-in-production'
    
    # Сессии
    SESSION_TYPE = 'filesystem'
    PERMANENT_SESSION_LIFETIME = timedelta(hours=1)
    
    # Загрузка файлов
    UPLOAD_FOLDER = 'uploads'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB
    ALLOWED_EXTENSIONS = {'txt', 'csv'}
    
    # Модели
    MODELS_DIR = 'models/final_models'
    
    # Визуализация
    PLOT_TYPE = 'comprehensive'  # simple, distribution, pie, comprehensive
    
    # API
    API_RATE_LIMIT = '100 per day'
    API_VERSION = '1.0'

class DevelopmentConfig(Config):
    """Конфигурация для разработки"""
    DEBUG = True
    TESTING = False

class ProductionConfig(Config):
    """Конфигурация для продакшена"""
    DEBUG = False
    TESTING = False
    
    # В продакшене используем переменные окружения
    SECRET_KEY = os.environ.get('SECRET_KEY')
    
    # Более строгие настройки
    SESSION_COOKIE_SECURE = True
    SESSION_COOKIE_HTTPONLY = True
    REMEMBER_COOKIE_SECURE = True

class TestingConfig(Config):
    """Конфигурация для тестирования"""
    TESTING = True
    DEBUG = True
    
    # Используем временную папку для загрузок
    UPLOAD_FOLDER = 'test_uploads'

# Словарь конфигураций
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}