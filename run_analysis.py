#!/usr/bin/env python3
"""
Запуск анализа нейроаффективного анализа восприятия хоррор-контента
"""

import pandas as pd
import numpy as np
from src.preprocessing import load_and_preprocess_data, create_feature_matrix
from src.analysis import analyze_emotional_patterns, correlation_analysis, build_emotion_classifier, visualize_results
from src.visualization import create_comprehensive_visualization, create_interactive_summary
import os

def main():
    """
    Основная функция запуска анализа
    """
    print("=== Нейроаффективный анализ восприятия хоррор-контента ===\n")
    
    # 1. Загрузка и предобработка данных
    print("1. Загрузка и предобработка данных...")
    processed_data, scaler = load_and_preprocess_data()
    print(f"   Данные загружены. Размер: {processed_data.shape}")
    
    # 2. Сохранение предобработанных данных
    processed_data.to_csv('data/processed/processed_data.csv', index=False)
    print("   Предобработанные данные сохранены")
    
    # 3. Анализ эмоциональных паттернов
    print("\n2. Анализ эмоциональных паттернов...")
    event_analysis = analyze_emotional_patterns(processed_data)
    print("   Анализ завершен")
    print(event_analysis.head())
    
    # 4. Корреляционный анализ
    print("\n3. Корреляционный анализ...")
    corr_matrix = correlation_analysis(processed_data)
    print("   Корреляционный анализ завершен")
    print(corr_matrix.round(3))
    
    # 5. Подготовка данных для классификации
    print("\n4. Подготовка данных для классификации...")
    X, y = create_feature_matrix(processed_data)
    print(f"   Подготовлено {len(X)} образцов для классификации")
    
    # 6. Построение классификатора
    print("\n5. Построение классификатора эмоций...")
    model, report, cm, label_encoder = build_emotion_classifier(X, y)
    print("   Классификатор построен")
    print("   Отчет классификации:")
    print(report)
    
    # 7. Визуализация результатов
    print("\n6. Визуализация результатов...")
    create_comprehensive_visualization(processed_data)
    visualize_results(processed_data, corr_matrix, model, cm, label_encoder)
    print("   Визуализации созданы")
    
    # 8. Создание сводного отчета
    print("\n7. Создание сводного отчета...")
    summary = create_interactive_summary(processed_data)
    print("   Сводный отчет создан")
    
    # 9. Вывод основных результатов
    print("\n=== ОСНОВНЫЕ РЕЗУЛЬТАТЫ ===")
    print(f"Количество участников: {processed_data['participant_id'].nunique()}")
    print(f"Количество событий: {len(processed_data)}")
    print(f"Типы событий: {', '.join(processed_data['event_type'].unique())}")
    print(f"Игры: {', '.join(processed_data['game_title'].unique())}")
    
    print("\n=== СВОДКА ПО ДАННЫМ ===")
    for category, stats in summary.items():
        print(f"\n{category}:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
    
    print("\n=== АНАЛИЗ ЗАВЕРШЕН ===")
    print("Результаты сохранены в:")
    print("- data/processed/processed_data.csv")
    print("- results/figures/")
    print("- results/data_summary.txt")

if __name__ == "__main__":
    main()