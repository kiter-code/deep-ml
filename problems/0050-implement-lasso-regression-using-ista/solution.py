import numpy as np


def soft_threshold(w: np.ndarray,
                   threshold: float) -> np.ndarray:

    # Сохраняем знак веса, уменьшаем его модуль
    # Если модуль меньше порога — обнуляем вес
    return np.sign(w) * np.maximum(np.abs(w) - threshold, 0)


def l1_regularization_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4
) -> tuple:

    # 1. Получаем количество объектов и признаков
    n_samples, n_features = X.shape

    # 2. Инициализируем веса и смещение нулями
    weights = np.zeros(n_features)
    bias = 0.0

    # 3. Запускаем процесс обучения
    for _ in range(max_iter):

        # 4. Вычисляем предсказания модели
        y_pred = X @ weights + bias

        # 5. Вычисляем ошибки предсказаний
        error = y_pred - y

        # 6. Вычисляем градиенты функции потерь
        dw = (X.T @ error) / n_samples
        db = np.mean(error)

        # 7. Выполняем обычный градиентный спуск
        w_temp = weights - learning_rate * dw

        # 8. Применяем L1-регуляризацию
        new_weights = soft_threshold(
            w_temp, learning_rate * alpha
        )

        # 9. Обновляем смещение без регуляризации
        bias -= learning_rate * db

        # 10. Вычисляем величину изменения весов
        change = np.linalg.norm(new_weights - weights)

        # 11. Сохраняем новые веса
        weights = new_weights

        # 12. Если веса почти не меняются,
        # останавливаем обучение досрочно
        if change < tol:
            break

    # 13. Возвращаем обученные параметры
    return weights, float(bias)