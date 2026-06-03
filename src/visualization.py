"""
Визуализация данных для нейроаффективного анализа хоррор-контента
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
import os

def create_comprehensive_visualization(data):
    """
    Создание комплексной визуализации данных
    """
    # Создание директории для результатов
    os.makedirs('results/figures', exist_ok=True)
    
    # Настройка стиля графиков
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # 1. Визуализация распределения признаков по типам событий
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Распределение ключевых признаков по типам событий', fontsize=16)
    
    features = ['fear', 'heart_rate', 'mouse_speed', 'fixation_duration', 
                'saccade_frequency', 'pupil_diameter']
    event_types = data['event_type'].unique()
    
    for i, feature in enumerate(features):
        row = i // 3
        col = i % 3
        
        for event in event_types:
            subset = data[data['event_type'] == event][feature]
            axes[row, col].hist(subset, alpha=0.7, label=event, bins=15)
        
        axes[row, col].set_xlabel(feature)
        axes[row, col].set_ylabel('Частота')
        axes[row, col].set_title(f'Распределение {feature}')
        axes[row, col].legend()
    
    plt.tight_layout()
    plt.savefig('results/figures/feature_distributions.png')
    plt.close()
    
    # 2. Визуализация взаимосвязей между ключевыми признаками
    plt.figure(figsize=(12, 10))
    
    # Создаем матрицу парных диаграмм
    key_features = ['fear', 'heart_rate', 'mouse_speed', 'fixation_duration', 
                   'saccade_frequency', 'pupil_diameter']
    
    # Создаем корреляционную матрицу
    corr_matrix = data[key_features].corr()
    
    # Визуализация корреляционной матрицы
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": .8})
    plt.title('Корреляционная матрица ключевых признаков')
    plt.tight_layout()
    plt.savefig('results/figures/key_features_correlation.png')
    plt.close()
    
    # 3. Визуализация средних значений по типам событий
    plt.figure(figsize=(15, 10))
    
    # Подготовка данных для графика
    event_means = data.groupby('event_type')[key_features].mean()
    
    # Создание столбчатой диаграммы
    x = np.arange(len(event_means.index))
    width = 0.8 / len(key_features)
    
    for i, feature in enumerate(key_features):
        plt.bar(x + i*width, event_means[feature], width, label=feature)
    
    plt.xlabel('Типы событий')
    plt.ylabel('Средние значения')
    plt.title('Средние значения ключевых признаков по типам событий')
    plt.xticks(x + width*(len(key_features)-1)/2, event_means.index, rotation=45)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('results/figures/event_means_comparison.png')
    plt.close()
    
    # 4. Визуализация временных рядов для одного участника
    participant_data = data[data['participant_id'] == 1]
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    fig.suptitle('Временные ряды для участника 1', fontsize=16)
    
    # Частота сердечных сокращений
    axes[0].plot(participant_data['event_type'], participant_data['heart_rate'], marker='o')
    axes[0].set_ylabel('Частота сердечных сокращений')
    axes[0].set_title('Изменение ЧСС по типам событий')
    axes[0].tick_params(axis='x', rotation=45)
    
    # Уровень страха
    axes[1].plot(participant_data['event_type'], participant_data['fear'], marker='s')
    axes[1].set_ylabel('Уровень страха')
    axes[1].set_title('Изменение уровня страха по типам событий')
    axes[1].tick_params(axis='x', rotation=45)
    
    # Скорость мыши
    axes[2].plot(participant_data['event_type'], participant_data['mouse_speed'], marker='^')
    axes[2].set_ylabel('Скорость мыши')
    axes[2].set_title('Изменение скорости мыши по типам событий')
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('results/figures/participant_time_series.png')
    plt.close()

def create_interactive_summary(data):
    """
    Создание сводного аналитического отчета
    """
    summary_stats = {
        'Общая информация': {
            'Количество участников': data['participant_id'].nunique(),
            'Количество событий': len(data),
            'Типы событий': ', '.join(data['event_type'].unique())
        },
        'Статистики по признакам': {
            'Средний уровень страха': round(data['fear'].mean(), 3),
            'Средняя ЧСС': round(data['heart_rate'].mean(), 1),
            'Средняя скорость мыши': round(data['mouse_speed'].mean(), 1),
            'Средняя продолжительность фиксации': round(data['fixation_duration'].mean(), 2)
        },
        'Максимальные значения': {
            'Максимальный уровень страха': round(data['fear'].max(), 3),
            'Максимальная ЧСС': round(data['heart_rate'].max(), 1),
            'Максимальная скорость мыши': round(data['mouse_speed'].max(), 1)
        }
    }
    
    # Сохранение сводки
    with open('results/data_summary.txt', 'w') as f:
        f.write("Сводный анализ данных нейроаффективного анализа хоррор-контента\n")
        f.write("=" * 60 + "\n\n")
        
        for category, stats in summary_stats.items():
            f.write(f"{category}:\n")
            for key, value in stats.items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")
    
    return summary_stats

if __name__ == "__main__":
    # Загрузка данных
    data = pd.read_csv('data/processed/processed_data.csv')
    
    # Создание визуализаций
    create_comprehensive_visualization(data)
    
    # Создание сводного отчета
    summary = create_interactive_summary(data)
    
    print("Визуализации созданы и сохранены в results/figures/")
    print("Сводный отчет сохранен в results/data_summary.txt")
    
    # Вывод сводки
    print("\nСводка по данным:")
    for category, stats in summary.items():
        print(f"\n{category}:")
        for key, value in stats.items():
            print(f"  {key}: {value}")