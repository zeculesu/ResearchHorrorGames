"""
Анализ данных для нейроаффективного анализа хоррор-контента
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import warnings
import os

warnings.filterwarnings('ignore')

def analyze_emotional_patterns(data):
    """
    Анализ эмоциональных паттернов по различным типам стимулов
    """
    # Группировка по типам событий
    event_analysis = data.groupby('event_type').agg({
        'fear': ['mean', 'std'],
        'surprise': ['mean', 'std'],
        'disgust': ['mean', 'std'],
        'heart_rate': ['mean', 'std'],
        'hrv_rmssd': ['mean', 'std'],
        'mouse_speed': ['mean', 'std']
    }).round(3)
    
    return event_analysis

def correlation_analysis(data):
    """
    Анализ корреляций между различными признаками
    """
    # Выбор числовых признаков для анализа корреляций
    numeric_features = ['fear', 'surprise', 'disgust', 'heart_rate', 
                        'hrv_rmssd', 'mouse_speed', 'fixation_duration', 
                        'saccade_frequency', 'pupil_diameter']
    
    correlation_matrix = data[numeric_features].corr()
    
    return correlation_matrix

def build_emotion_classifier(X, y):
    """
    Построение классификатора эмоций
    """
    # Преобразование меток в числовые значения
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Разделение данных
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Обучение модели
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Предсказания
    y_pred = model.predict(X_test)
    
    # Оценка модели
    report = classification_report(y_test, y_pred, 
                                 target_names=label_encoder.classes_)
    cm = confusion_matrix(y_test, y_pred)
    
    return model, report, cm, label_encoder

def visualize_results(data, correlation_matrix, model, cm, label_encoder):
    """
    Визуализация результатов анализа
    """
    # Создание директории для результатов
    os.makedirs('results/figures', exist_ok=True)
    
    # 1. Визуализация корреляций
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Корреляционная матрица признаков')
    plt.tight_layout()
    plt.savefig('results/figures/correlation_matrix.png')
    plt.close()
    
    # 2. Визуализация эмоциональных паттернов
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Fear по типам событий
    fear_by_event = data.groupby('event_type')['fear'].mean()
    axes[0,0].bar(range(len(fear_by_event)), fear_by_event.values)
    axes[0,0].set_xticks(range(len(fear_by_event)))
    axes[0,0].set_xticklabels(fear_by_event.index, rotation=45)
    axes[0,0].set_title('Уровень страха по типам событий')
    axes[0,0].set_ylabel('Средний уровень страха')
    
    # Heart rate по типам событий
    hr_by_event = data.groupby('event_type')['heart_rate'].mean()
    axes[0,1].bar(range(len(hr_by_event)), hr_by_event.values)
    axes[0,1].set_xticks(range(len(hr_by_event)))
    axes[0,1].set_xticklabels(hr_by_event.index, rotation=45)
    axes[0,1].set_title('Частота сердечных сокращений по типам событий')
    axes[0,1].set_ylabel('Средняя ЧСС')
    
    # Mouse speed по типам событий
    ms_by_event = data.groupby('event_type')['mouse_speed'].mean()
    axes[1,0].bar(range(len(ms_by_event)), ms_by_event.values)
    axes[1,0].set_xticks(range(len(ms_by_event)))
    axes[1,0].set_xticklabels(ms_by_event.index, rotation=45)
    axes[1,0].set_title('Скорость мыши по типам событий')
    axes[1,0].set_ylabel('Средняя скорость мыши')
    
    # Confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[1,1], 
                xticklabels=label_encoder.classes_, 
                yticklabels=label_encoder.classes_)
    axes[1,1].set_title('Матрица ошибок классификации')
    axes[1,1].set_ylabel('Истинные значения')
    axes[1,1].set_xlabel('Предсказанные значения')
    
    plt.tight_layout()
    plt.savefig('results/figures/emotional_patterns.png')
    plt.close()

if __name__ == "__main__":
    # Загрузка данных
    data = pd.read_csv('data/processed/processed_data.csv')
    
    # Анализ эмоциональных паттернов
    event_analysis = analyze_emotional_patterns(data)
    print("Анализ эмоциональных паттернов:")
    print(event_analysis)
    
    # Корреляционный анализ
    corr_matrix = correlation_analysis(data)
    print("\nКорреляционная матрица:")
    print(corr_matrix)
    
    # Подготовка данных для классификации
    feature_cols = ['fear', 'surprise', 'disgust', 'heart_rate', 
                    'hrv_rmssd', 'mouse_speed', 'fixation_duration', 
                    'saccade_frequency', 'pupil_diameter']
    
    X = data[feature_cols]
    y = data['event_type']
    
    # Построение классификатора
    model, report, cm, label_encoder = build_emotion_classifier(X, y)
    
    print("\nОтчет классификации:")
    print(report)
    
    # Визуализация результатов
    visualize_results(data, corr_matrix, model, cm, label_encoder)
    
    print("\nАнализ завершен. Результаты сохранены в results/figures/")