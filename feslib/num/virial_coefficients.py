"""
Эмпирический метод Тсонополюса вычисления второго вириального коэффициента

acentric_factor - ацентрический фактор Питцера
Pc - критическое давление
Tc - критическая температура
"""

def BVirial_tsonopoulus(T, acentric_factor, Pc, Tc):
    R_tsonopoulus = 8.3143
    Tr = T / Tc
    b0 = 0.1445 - 0.330 / Tr - 0.1385 / Tr**2 - 0.0121 / Tr**3 - 0.000607 / Tr**8
    b1 = 0.0637 + 0.331 / Tr**2 - 0.423 / Tr**3 - 0.008 / Tr**8
    B = (R_tsonopoulus * Tc / Pc) * (b0 + acentric_factor * b1)
    return B


