"""Blackjack: 6 barajas, el crupier se planta con 17 blando (S17), se puede doblar con
2 cartas y tras separar (DAS), sin rendición. Incluye estrategia básica y contador Hi-Lo."""
from cartas import rango_y_palo


def _puntos(clase):
    """Valor de una carta: figuras 10, As 1 (el 11 se decide en valor())."""
    rango = rango_y_palo(clase)[0]
    if rango == "A":
        return 1
    return 10 if rango in ("J", "Q", "K") else int(rango)


def valor(mano):
    """Devuelve (total, blanda). blanda=True si algún As cuenta 11."""
    total = sum(_puntos(c) for c in mano)
    if any(rango_y_palo(c)[0] == "A" for c in mano) and total + 10 <= 21:
        return total + 10, True
    return total, False


def es_blackjack(mano):
    """Blackjack natural: exactamente 2 cartas que suman 21 (As + 10/J/Q/K)."""
    return len(mano) == 2 and valor(mano)[0] == 21


def crupier_debe_pedir(cartas):
    """S17: el crupier pide con menos de 17 y se planta con 17 o más (también con 17 blando)."""
    return valor(cartas)[0] < 17


def resolver(mano, crupier, separada=False):
    """Resuelve la mano contra las cartas del crupier: (resultado, explicación).

    resultado: "gana" | "pierde" | "empate" | "crupier_pide" (la mano aún no ha terminado).
    separada=True: tras separar, A + 10 cuenta como 21 normal y no como blackjack.
    """
    # shortcut: se suman todas las cartas del crupier sin comprobar que cada una se pidió de forma legal
    # (no sabemos el orden); para validarlo habría que conocer el orden en que salieron
    tj, tc = valor(mano)[0], valor(crupier)[0]
    if tj > 21:  # el jugador pierde antes de que el crupier juegue, aunque el crupier también se pase
        return "pierde", f"te pasas con {tj}"
    bj_j, bj_c = es_blackjack(mano) and not separada, es_blackjack(crupier)
    if bj_j and bj_c:
        return "empate", "blackjack de los dos"
    if bj_j:
        return "gana", "blackjack natural: se paga 3 a 2"
    if bj_c:
        return "pierde", f"el crupier tiene blackjack y tú {tj}"
    if tc > 21:
        return "gana", f"{tj} contra {tc}: el crupier se pasa"
    if crupier_debe_pedir(crupier):
        return "crupier_pide", f"el crupier tiene {tc}: debe pedir otra carta"
    if tj > tc:
        return "gana", f"{tj} contra {tc}"
    if tj < tc:
        return "pierde", f"{tj} contra {tc}"
    return "empate", f"{tj} contra {tc}"


def prob_pasarse(mano):
    """Probabilidad de pasarse de 21 si se pide una carta más."""
    # shortcut: baraja infinita (cada rango 1/13); con 6 barajas el error es pequeño,
    # para afinarlo habría que quitar las cartas ya vistas
    total, blanda = valor(mano)
    if blanda:
        return 0.0  # con un As a 11 siempre se puede bajar a 1
    # Rangos: A=1, 2-9 valen su número, 10/J/Q/K valen 10 (4 de 13)
    return sum(1 for v in [1, *range(2, 10), 10, 10, 10, 10] if total + v > 21) / 13


# Parejas que se separan: valor de la pareja -> cartas del crupier (2-11, As=11) contra las que se separa.
# Las no listadas (5-5, 10-10) se tratan como duras; si no se separa también se sigue con duras.
SEPARAR = {
    1: range(2, 12), 8: range(2, 12),   # A-A y 8-8 siempre
    9: (2, 3, 4, 5, 6, 8, 9), 7: range(2, 8), 6: range(2, 7),
    4: (5, 6), 3: range(2, 8), 2: range(2, 8),
}
# Blandas: total -> cartas del crupier contra las que se dobla
DOBLAR_BLANDA = {18: range(3, 7), 17: range(3, 7), 16: range(4, 7), 15: range(4, 7),
                 14: range(5, 7), 13: range(5, 7)}
# Duras: total -> cartas del crupier contra las que se dobla
DOBLAR_DURA = {11: range(2, 11), 10: range(2, 10), 9: range(3, 7)}


def estrategia(mano, carta_crupier):
    """Mejor jugada: "pedir", "plantarse", "doblar" o "separar". carta_crupier: 2-11 (As=11)."""
    total, blanda = valor(mano)
    if total > 21:
        raise ValueError("La mano ya se ha pasado de 21")
    dos = len(mano) == 2

    # Parejas (10, J, Q, K cuentan igual entre sí)
    if dos and _puntos(mano[0]) == _puntos(mano[1]) and carta_crupier in SEPARAR.get(_puntos(mano[0]), ()):
        return "separar"

    if blanda:
        if total >= 19:
            return "plantarse"
        if carta_crupier in DOBLAR_BLANDA.get(total, ()):
            return "doblar" if dos else ("plantarse" if total == 18 else "pedir")
        if total == 18:
            return "plantarse" if carta_crupier in (2, 7, 8) else "pedir"
        return "pedir"

    if total >= 17:
        return "plantarse"
    if carta_crupier in DOBLAR_DURA.get(total, ()):
        return "doblar" if dos else "pedir"
    if total >= 13:
        return "plantarse" if carta_crupier <= 6 else "pedir"
    if total == 12:
        return "plantarse" if 4 <= carta_crupier <= 6 else "pedir"
    return "pedir"


class ContadorHiLo:
    """Cuenta Hi-Lo: 2-6 suman 1, 7-9 valen 0, 10/J/Q/K/A restan 1."""

    def __init__(self, barajas=6):
        self.barajas = barajas
        self.nuevo_mazo()

    def nuevo_mazo(self):
        """Reinicia la cuenta (se ha barajado)."""
        self.corriente = 0
        self.vistas = 0

    def registrar(self, cartas):
        """Suma a la cuenta las cartas que acaban de salir."""
        for c in cartas:
            rango = rango_y_palo(c)[0]
            if rango in ("2", "3", "4", "5", "6"):
                self.corriente += 1
            elif rango in ("10", "J", "Q", "K", "A"):
                self.corriente -= 1
            self.vistas += 1

    @property
    def real(self):
        """Cuenta real = corriente / barajas que quedan."""
        # Mínimo 0.5 barajas para no dividir por casi cero al final del zapato
        restantes = max(self.barajas - self.vistas / 52, 0.5)
        return self.corriente / restantes
