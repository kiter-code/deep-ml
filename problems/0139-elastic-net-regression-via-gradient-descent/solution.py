import numpy as np


def elastic_net_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha1: float = 0.1,
    alpha2: float = 0.1,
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

        # 6. Вычисляем градиент обычной функции потерь
        grad_mse = (X.T @ error) / n_samples

        # 7. Вычисляем градиент L1-регуляризации (Lasso)
        grad_l1 = alpha1 * np.sign(weights)

        # 8. Вычисляем градиент L2-регуляризации (Ridge)
        grad_l2 = 2 * alpha2 * weights

        # 9. Объединяем все три градиента
        dw = grad_mse + grad_l1 + grad_l2

        # 10. Вычисляем градиент смещения
        # Регуляризация к bias не применяется
        db = np.mean(error)

        # 11. Обновляем веса и смещение
        weights -= learning_rate * dw
        bias -= learning_rate * db

        # 12. Проверяем условие остановки
        if np.linalg.norm(dw) < tol:
            break

    # 13. Возвращаем обученные параметры
    return weights, float(bias)