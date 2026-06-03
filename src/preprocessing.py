"""
Предобработка данных для нейроаффективного анализа хоррор-контента
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

def load_and_preprocess_data():
    """
    Загрузка и предобработка данных из всех источников
    """
    # Загрузка данных
    eye_data = pd.read_csv('data/raw/eye_tracking_data.csv')
    facial_data = pd.read_csv('data/raw/facial_expression_data.csv')
    mouse_data = pd.read_csv('data/raw/mouse_behavior_data.csv')
    pulse_data = pd.read_csv('data/raw/pulse_data.csv')
    
    # Объединение данных по participant_id и event_type
    # Удаляем дублирующуюся колонку game_title перед объединением
    eye_data_clean = eye_data.drop(columns=['game_title'])
    merged_data = eye_data_clean.merge(facial_data, on=['participant_id', 'event_type'], how='outer')
    merged_data = merged_data.merge(mouse_data, on=['participant_id', 'event_type'], how='outer')
    merged_data = merged_data.merge(pulse_data, on=['participant_id', 'event_type'], how='outer')
    
    # Обработка пропущенных значений
    merged_data = merged_data.fillna(method='ffill').fillna(method='bfill')
    
    # Нормализация числовых признаков
    numeric_columns = ['fixation_duration', 'fixation_count', 'first_gaze_latency',
                       'saccade_frequency', 'pupil_diameter', 'anger', 'fear', 'surprise',
                       'disgust', 'happiness', 'sadness', 'neutral', 'confidence_score',
                       'mouse_speed', 'mouse_acceleration', 'click_frequency', 'hover_time',
                       'trajectory_complexity', 'button_presses', 'heart_rate', 'hrv_rmssd',
                       'hrv_sdnn', 'skin_conductance', 'temperature']
    
    scaler = StandardScaler()
    merged_data[numeric_columns] = scaler.fit_transform(merged_data[numeric_columns])
    
    return merged_data, scaler

def create_feature_matrix(data):
    """
    Создание матрицы признаков для анализа
    """
    # Выбор ключевых признаков для анализа
    feature_columns = [
        'fixation_duration', 'fixation_count', 'first_gaze_latency', 
        'saccade_frequency', 'pupil_diameter', 'fear', 'surprise', 'disgust',
        'mouse_speed', 'mouse_acceleration', 'click_frequency', 'hover_time',
        'trajectory_complexity', 'heart_rate', 'hrv_rmssd', 'hrv_sdnn'
    ]
    
    X = data[feature_columns]
    y = data['event_type']
    
    return X, y

if __name__ == "__main__":
    # Загрузка и предобработка данных
    processed_data, scaler = load_and_preprocess_data()
    
    # Сохранение предобработанных данных
    processed_data.to_csv('data/processed/processed_data.csv', index=False)
    
    print("Данные успешно предобработаны и сохранены")
    print(f"Размер обработанного датасета: {processed_data.shape}")