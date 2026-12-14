"""Вириальное уравнение состояния

Пример для кубического уравнения по плотности

    gas = VOS(2)
    mu = gas.to_mu()
    volume = mu.diff(gas.p)
    entropy = -mu.diff(gas.T)

B[k] соответствует степени ρ^k в p/(RTρ)

mu.removeO() -> выражение без O-большого
"""

import sympy as sp


class VOS:
    """p = RTρ (1 + B1(T)ρ + ... + Bn(T)ρ^n). При n = 0 газ идеальный."""

    def __init__(self, n: int):
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError("Число коэффициентов должно быть целым")
        if n < 0:
            raise ValueError("Число коэффициентов должно быть неотрицательным")
        self.n = n
        self.p, self.T, self.R = sp.symbols("p T R", positive=True)
        self.B = {k: sp.Function(f"B_{k}")(self.T) for k in range(1, n + 1)}
        self.C0 = sp.Function("C_0")(self.T)


    def to_mu(self) -> sp.Expr:
        """Химический потенциал до p^n включительно с остатком O(p^(n+1))."""
        RT = self.R * self.T
        x = self.p / RT
        ideal = self.C0 + RT * (1 + sp.log(x))
        z = self._z_coefficients()
        correction = sum(
            z[k] * self.p**k / (k * RT**(k - 1)) for k in range(1, self.n + 1)
        )
        return ideal + correction + sp.O(self.p**(self.n + 1), self.p)


    def _inverse_coefficient(self, k):
        """Коэффициент при x^(k+1) в ρ(x), где x = p/(RT)."""
        g = [sp.S.One]
        for m in range(1, k + 1):
            total = sum((m + k * j) * self.B[j] * g[m - j] for j in range(1, m + 1))
            g.append(sp.expand(-total / m))
        return g[k] / (k + 1)

    def _z_coefficients(self):
        """Коэффициенты Z = x/ρ(x)"""
        a = [self._inverse_coefficient(k) for k in range(self.n + 1)]
        z = [sp.S.One]
        for k in range(1, self.n + 1):
            z.append(-sp.expand(sum(a[j] * z[k - j] for j in range(1, k + 1))))
        return z
