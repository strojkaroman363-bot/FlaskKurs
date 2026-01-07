import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import io
import base64
from matplotlib import rcParams

# Настройки для русских шрифтов
rcParams['font.family'] = 'DejaVu Sans'
rcParams['axes.unicode_minus'] = False

class Visualizer:
    """Класс для создания визуализаций результатов RUL"""
    
    @staticmethod
    def create_rul_plot(results_df, model_name):
        """
        Создание графика прогнозируемого RUL
        
        Args:
            results_df: DataFrame с результатами
            model_name: Название модели
            
        Returns:
            Base64 encoded image string
        """
        try:
            plt.figure(figsize=(12, 6))
            
            # Сортируем по unit_number для красивого графика
            results_df = results_df.sort_values('unit_number')
            
            # Создаем цветовую схему на основе статуса
            colors = []
            for status in results_df['status']:
                if status == 'Критический':
                    colors.append('#dc3545')  # красный
                elif status == 'Требует внимания':
                    colors.append('#ffc107')  # желтый
                elif status == 'Нормальный':
                    colors.append('#198754')  # зеленый
                else:
                    colors.append('#0d6efd')  # синий
            
            # График RUL
            bars = plt.bar(
                results_df['unit_number'].astype(str),
                results_df['predicted_rul'],
                color=colors,
                edgecolor='white',
                linewidth=1
            )
            
            # Добавляем значения на столбцы
            for bar in bars:
                height = bar.get_height()
                plt.text(
                    bar.get_x() + bar.get_width() / 2.,
                    height + max(results_df['predicted_rul']) * 0.01,
                    f'{height:.1f}',
                    ha='center',
                    va='bottom',
                    fontsize=9
                )
            
            plt.title(f'Прогнозируемый RUL по агрегатам\nМодель: {model_name}', fontsize=14, fontweight='bold')
            plt.xlabel('Номер агрегата', fontsize=12)
            plt.ylabel('RUL (циклы)', fontsize=12)
            plt.xticks(rotation=45)
            plt.grid(axis='y', alpha=0.3)
            
            # Добавляем легенду
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='#dc3545', label='Критический (<10 циклов)'),
                Patch(facecolor='#ffc107', label='Требует внимания (10-30 циклов)'),
                Patch(facecolor='#198754', label='Нормальный (30-100 циклов)'),
                Patch(facecolor='#0d6efd', label='Отличный (>100 циклов)')
            ]
            plt.legend(handles=legend_elements, loc='upper right')
            
            plt.tight_layout()
            
            # Сохраняем график в base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            plt.close()
            
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            return image_base64
            
        except Exception as e:
            print(f"Ошибка при создании графика: {e}")
            return None
    
    @staticmethod
    def create_distribution_plot(results_df):
        """
        Создание графика распределения RUL
        
        Args:
            results_df: DataFrame с результатами
            
        Returns:
            Base64 encoded image string
        """
        try:
            plt.figure(figsize=(10, 6))
            
            # Гистограмма распределения RUL
            plt.subplot(1, 2, 1)
            plt.hist(results_df['predicted_rul'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            plt.title('Распределение RUL', fontsize=12)
            plt.xlabel('RUL (циклы)', fontsize=10)
            plt.ylabel('Частота', fontsize=10)
            plt.grid(alpha=0.3)
            
            # Box plot
            plt.subplot(1, 2, 2)
            plt.boxplot(results_df['predicted_rul'], vert=False)
            plt.title('Box plot RUL', fontsize=12)
            plt.xlabel('RUL (циклы)', fontsize=10)
            plt.grid(alpha=0.3)
            
            plt.tight_layout()
            
            # Сохраняем график в base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            plt.close()
            
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            return image_base64
            
        except Exception as e:
            print(f"Ошибка при создании графика распределения: {e}")
            return None
    
    @staticmethod
    def create_status_pie_chart(results_df):
        """
        Создание круговой диаграммы статусов
        
        Args:
            results_df: DataFrame с результатами
            
        Returns:
            Base64 encoded image string
        """
        try:
            plt.figure(figsize=(8, 8))
            
            # Считаем количество каждого статуса
            status_counts = results_df['status'].value_counts()
            
            # Цвета для диаграммы
            colors = ['#dc3545', '#ffc107', '#198754', '#0d6efd']
            
            # Круговая диаграмма
            wedges, texts, autotexts = plt.pie(
                status_counts.values,
                labels=status_counts.index,
                colors=colors[:len(status_counts)],
                autopct='%1.1f%%',
                startangle=90,
                explode=[0.05] * len(status_counts)
            )
            
            # Настройка текста
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
            
            plt.title('Распределение статусов оборудования', fontsize=14, fontweight='bold')
            plt.axis('equal')
            
            plt.tight_layout()
            
            # Сохраняем график в base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            plt.close()
            
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            return image_base64
            
        except Exception as e:
            print(f"Ошибка при создании круговой диаграммы: {e}")
            return None
    
    @staticmethod
    def create_comprehensive_plot(results_df, model_name):
        """
        Создание комплексного графика с несколькими визуализациями
        
        Args:
            results_df: DataFrame с результатами
            model_name: Название модели
            
        Returns:
            Base64 encoded image string
        """
        try:
            fig = plt.figure(figsize=(15, 10))
            
            # 1. График RUL по агрегатам (верхний левый)
            ax1 = plt.subplot(2, 2, 1)
            results_sorted = results_df.sort_values('unit_number')
            
            colors = []
            for status in results_sorted['status']:
                if status == 'Критический':
                    colors.append('#dc3545')
                elif status == 'Требует внимания':
                    colors.append('#ffc107')
                elif status == 'Нормальный':
                    colors.append('#198754')
                else:
                    colors.append('#0d6efd')
            
            bars = ax1.bar(
                results_sorted['unit_number'].astype(str),
                results_sorted['predicted_rul'],
                color=colors,
                edgecolor='white',
                linewidth=1
            )
            
            ax1.set_title(f'RUL по агрегатам ({model_name})', fontsize=12, fontweight='bold')
            ax1.set_xlabel('Номер агрегата', fontsize=10)
            ax1.set_ylabel('RUL (циклы)', fontsize=10)
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(axis='y', alpha=0.3)
            
            # 2. Круговая диаграмма статусов (верхний правый)
            ax2 = plt.subplot(2, 2, 2)
            status_counts = results_df['status'].value_counts()
            colors_pie = ['#dc3545', '#ffc107', '#198754', '#0d6efd'][:len(status_counts)]
            
            wedges, texts, autotexts = ax2.pie(
                status_counts.values,
                labels=status_counts.index,
                colors=colors_pie,
                autopct='%1.1f%%',
                startangle=90
            )
            
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
            
            ax2.set_title('Распределение статусов', fontsize=12, fontweight='bold')
            
            # 3. Гистограмма распределения (нижний левый)
            ax3 = plt.subplot(2, 2, 3)
            ax3.hist(results_df['predicted_rul'], bins=15, alpha=0.7, 
                    color='skyblue', edgecolor='black', density=True)
            
            # Добавляем кривую плотности
            from scipy import stats
            kde = stats.gaussian_kde(results_df['predicted_rul'])
            x_range = np.linspace(results_df['predicted_rul'].min(), 
                                 results_df['predicted_rul'].max(), 100)
            ax3.plot(x_range, kde(x_range), 'r-', linewidth=2)
            
            ax3.set_title('Распределение RUL', fontsize=12, fontweight='bold')
            ax3.set_xlabel('RUL (циклы)', fontsize=10)
            ax3.set_ylabel('Плотность', fontsize=10)
            ax3.grid(alpha=0.3)
            
            # 4. Box plot (нижний правый)
            ax4 = plt.subplot(2, 2, 4)
            box_data = [results_df['predicted_rul'].values]
            box = ax4.boxplot(box_data, vert=False, patch_artist=True)
            
            # Раскрашиваем box plot
            box['boxes'][0].set_facecolor('lightgreen')
            box['boxes'][0].set_alpha(0.7)
            
            # Добавляем статистику
            stats_text = f"""
            Среднее: {results_df['predicted_rul'].mean():.1f}
            Медиана: {results_df['predicted_rul'].median():.1f}
            Стандартное отклонение: {results_df['predicted_rul'].std():.1f}
            Минимум: {results_df['predicted_rul'].min():.1f}
            Максимум: {results_df['predicted_rul'].max():.1f}
            """
            
            ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes,
                    fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            ax4.set_title('Статистика RUL', fontsize=12, fontweight='bold')
            ax4.set_xlabel('RUL (циклы)', fontsize=10)
            ax4.grid(alpha=0.3)
            
            plt.suptitle(f'Комплексный анализ прогнозирования RUL\nМодель: {model_name}', 
                        fontsize=16, fontweight='bold')
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            
            # Сохраняем график в base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=120, bbox_inches='tight')
            buffer.seek(0)
            plt.close()
            
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            return image_base64
            
        except Exception as e:
            print(f"Ошибка при создании комплексного графика: {e}")
            # Пробуем создать простой график как fallback
            return Visualizer.create_rul_plot(results_df, model_name)

def create_plot(results_df, model_name, plot_type='comprehensive'):
    """
    Функция для создания графиков (интерфейс для использования в приложении)
    
    Args:
        results_df: DataFrame с результатами
        model_name: Название модели
        plot_type: Тип графика ('simple', 'distribution', 'pie', 'comprehensive')
        
    Returns:
        Base64 encoded image string
    """
    visualizer = Visualizer()
    
    if plot_type == 'simple':
        return visualizer.create_rul_plot(results_df, model_name)
    elif plot_type == 'distribution':
        return visualizer.create_distribution_plot(results_df)
    elif plot_type == 'pie':
        return visualizer.create_status_pie_chart(results_df)
    else:  # comprehensive по умолчанию
        return visualizer.create_comprehensive_plot(results_df, model_name)