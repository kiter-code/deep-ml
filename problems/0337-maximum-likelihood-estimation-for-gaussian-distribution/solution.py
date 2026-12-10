import torch


def gaussian_mle(data: torch.Tensor) -> tuple:

    # 1. Находим количество наблюдений
    n = data.numel()

    # 2. Вычисляем среднее значение
    mean_mle = torch.mean(data)

    # 3. Вычисляем отклонения от среднего
    deviations = data - mean_mle

    # 4. Возводим отклонения в квадрат
    squared_deviations = deviations ** 2

    # 5. Вычисляем дисперсию
    variance_mle = torch.var(data, correction=0)

    # 6. Возвращаем результат
    return (mean_mle, variance_mle)