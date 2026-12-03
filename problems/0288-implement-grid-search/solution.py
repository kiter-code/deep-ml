import numpy as np
from itertools import product


def grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    param_grid: dict,
    model_fn: callable,
    scoring_fn: callable
) -> tuple:

    # 1. Инициализируем лучшие параметры и метрику
    best_params = None
    best_score = float("-inf")

    # 2. Получаем названия гиперпараметров
    param_names = list(param_grid.keys())

    # 3. Получаем возможные значения гиперпараметров
    param_values = list(param_grid.values())

    # 4. Перебираем все возможные комбинации
    for combination in product(*param_values):

        # 5. Создаём словарь текущих гиперпараметров
        params = dict(zip(param_names, combination))

        # 6. Обучаем модель и получаем предсказания
        y_pred = model_fn(
            X_train,
            y_train,
            X_val,
            **params
        )

        # 7. Вычисляем метрику качества модели
        score = scoring_fn(y_val, y_pred)

        # 8. Проверяем, улучшилась ли метрика
        if score > best_score:

            # Сохраняем лучшую метрику
            best_score = score

            # Сохраняем лучшие гиперпараметры
            best_params = params

    # 9. Возвращаем лучшие параметры и метрику
    return best_params, round(best_score, 4)