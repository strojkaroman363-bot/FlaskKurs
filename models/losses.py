# filepath: f:\YaDisk\Yandex.Disk\Учеба\4Курс\1Сем\Гусев\FlaskKurs\models\losses.py
import tensorflow as tf
import keras

@keras.saving.register_keras_serializable()
def rul_custom_loss(y_true, y_pred):
    """Кастомная функция потерь для RUL с учетом жизненного цикла и асимметричным штрафом"""
    abs_error = tf.abs(y_true - y_pred)
    lifecycle_weight = tf.exp(-0.1 * y_true)
    asymmetry_factor = tf.where(y_pred < y_true, 1.5, 1.0)
    weighted_loss = abs_error * lifecycle_weight * asymmetry_factor
    return tf.reduce_mean(weighted_loss)

@keras.saving.register_keras_serializable()
def score_function(y_true, y_pred):
    """Метрика оценки предсказаний RUL (асимметричная)"""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    error = y_pred - y_true
    score = tf.where(
        error < 0,  # Поздний прогноз (опасно)
        tf.exp(-error / 13.0) - 1.0,  # Экспоненциальный штраф
        tf.exp(error / 10.0) - 1.0   # Меньший штраф для ранних прогнозов
    )
    return tf.reduce_mean(score)