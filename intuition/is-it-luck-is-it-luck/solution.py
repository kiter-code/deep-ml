import math


def surprise(heads, flips):

    # 1. Вычисляем ожидаемое количество орлов
    expected = flips / 2

    # 2. Вычисляем абсолютное отклонение
    deviation = abs(heads - expected)

    # 3. Инициализируем суммарную вероятность
    probability = 0.0

    # 4. Перебираем все возможные результаты
    for k in range(flips + 1):

        # 5. Вычисляем отклонение текущего результата
        current_deviation = abs(k - expected)

        # 6. Проверяем, является ли результат
        # настолько же или более необычным
        if current_deviation >= deviation:

            # 7. Вычисляем вероятность результата
            p = math.comb(flips, k) / (2 ** flips)

            # 8. Прибавляем вероятность к общей сумме
            probability += p

    # 9. Возвращаем результат
    return probability