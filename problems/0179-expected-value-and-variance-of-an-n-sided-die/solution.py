def dice_statistics(n: int) -> tuple[float, float]:

    # 1. Вычисли математическое ожидание
    expected_value = sum(x for x in range(1, n + 1)) / n

    # 2. Вычисли дисперсию
    variance = sum((x - expected_value)**2 for x in range(1, n + 1)) / n

    # 3. Верни кортеж из двух значений
    return expected_value, variance
    