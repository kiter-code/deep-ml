def careful_slope(xs, ys, caution):
    chisl = 0
    znam = 0

    for i in range(len(xs)):
        chisl += xs[i]*ys[i]
        znam += (xs[i])**2
    
    if znam == 0:
        return 0

    if znam + caution == 0:
        return 0

    slope = chisl / (znam + caution)

    return slope