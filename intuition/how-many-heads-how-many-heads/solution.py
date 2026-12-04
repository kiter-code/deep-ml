def chance_of_heads(flips, heads, p):

    # 1. Проверяем, возможно ли такое количество орлов
    if heads < 0 or heads > flips:
        return 0.0

    # 2. Функция для вычисления факториала
    def factorial(n):
        result = 1

        for i in range(1, n + 1):
            result *= i

        return result

    # 3. Вычисляем количество решек
    kolvo_resh = flips - heads

    # 4. Вычисляем количество возможных сочетаний
    kolvo_vozm_comb = factorial(flips) / (
        factorial(heads) * factorial(kolvo_resh)
    )

    # 5. Вычисляем вероятность орлов
    prob_heads = p ** heads

    # 6. Вычисляем вероятность решек
    prob_tails = (1 - p) ** kolvo_resh

    # 7. Возвращаем итоговую вероятность
    return kolvo_vozm_comb * prob_heads * prob_tails