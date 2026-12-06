def wobble_of_average(spread, n):

    # 1. Вычисли квадратный корень из n
    root = n ** 0.5

    # 2. Вычисли стандартную ошибку среднего
    result = spread / root

    # 3. Верни результат
    return result