from typing import Tuple


def early_stopping(
    val_losses: list[float],
    patience: int,
    min_delta: float
) -> Tuple[int, int]:

    # 1. Инициализируем переменные
    best_loss = val_losses[0]
    best_epoch = 0
    counter = 0

    # 2. Перебираем эпохи, начиная со второй
    for i in range(1, len(val_losses)):

        current_loss = val_losses[i]

        # 3. Проверяем, значительно ли уменьшилась ошибка
        if best_loss - current_loss > min_delta:

            # Обновляем лучшую ошибку
            best_loss = current_loss

            # Запоминаем лучшую эпоху
            best_epoch = i

            # Обнуляем счётчик
            counter = 0

        else:

            # Увеличиваем счётчик эпох без улучшения
            counter += 1

        # 4. Проверяем условие остановки
        if counter >= patience:
            return i, best_epoch

    # 5. Если досрочной остановки не произошло
    return len(val_losses) - 1, best_epoch