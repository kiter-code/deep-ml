def fair_price(payouts, chances):
    total = 0
    for i in range(len(payouts)):
        total += payouts[i] * chances[i]

    return total

    
