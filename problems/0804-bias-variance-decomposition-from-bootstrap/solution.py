import numpy as np


def bias_variance_decomp(predictions, y_true):

    # 1. Преобразуем входные данные в массивы NumPy
    predictions = np.array(predictions, dtype=float)
    y_true = np.array(y_true, dtype=float)

    # 2. Среднее предсказание всех моделей
    # для каждой тестовой точки
    mean_predictions = np.mean(predictions, axis=0)

    # 3. Вычисляем квадрат смещения (Bias²)
    # Разница между средним предсказанием и реальным значением
    bias_squared = np.mean((mean_predictions - y_true) ** 2)

    # 4. Вычисляем дисперсию (Variance)
    # Отклонение предсказаний моделей от среднего предсказания
    variance = np.mean((predictions - mean_predictions) ** 2)

    # 5. Вычисляем среднеквадратичную ошибку (MSE)
    # Отклонение предсказаний от реальных значений
    mse = np.mean((predictions - y_true) ** 2)

    # 6. Возвращаем результаты в виде словаря
    return {
        "bias_squared": float(bias_squared),
        "variance": float(variance),
        "mse": float(mse)
    }