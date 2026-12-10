import math

def most_likely_coin(flips, coins):

    # 1. Подсчитываем количество орлов
    heads = flips.count(1)

    # 2. Подсчитываем количество решек
    tails = flips.count(0)

    # 3. Создаём переменные для хранения
    # лучшей вероятности и индекса
    best_likelihood = float('-inf')
    best_index = 0

    # 4. Перебираем все монеты
    for index, p in enumerate(coins):

        # 5. Рассчитываем правдоподобие
        likelihood = heads * math.log(p) + tails * math.log(1 - p)

        # 6. Сравниваем с лучшим результатом
        if likelihood > best_likelihood :
            best_likelihood = likelihood
            best_index = index

    # 7. Возвращаем индекс лучшей монеты
    return best_index