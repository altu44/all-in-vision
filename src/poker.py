"""Texas Hold'em con una baraja: evaluar manos, probabilidad de ganar y recomendación."""
import math
import random
from itertools import combinations

from cartas import RANGOS, PALOS, rango_y_palo

NOMBRES = ["carta alta", "pareja", "doble pareja", "trío", "escalera",
           "color", "full", "póker", "escalera de color"]  # índice = categoría
FASES = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
BARAJA = [r + p for r in RANGOS for p in PALOS]
VENTAJA = 1.5  # veces el reparto justo a partir de las cuales hay "ventaja clara"


def _valor(clase):
    """Valor numérico del rango: 2..10, J=11, Q=12, K=13, A=14."""
    return RANGOS.index(rango_y_palo(clase)[0]) + 2


def _evaluar5(cartas):
    """Tupla comparable de 5 cartas: (categoría, desempates...)."""
    valores = [_valor(c) for c in cartas]
    # Rangos ordenados por (veces repetido, valor): así el par/trío va primero y luego los kickers
    orden = sorted(set(valores), key=lambda v: (valores.count(v), v), reverse=True)
    repes = [valores.count(v) for v in orden]
    color = len({rango_y_palo(c)[1] for c in cartas}) == 1
    escalera = len(orden) == 5 and orden[0] - orden[4] == 4
    if orden == [14, 5, 4, 3, 2]:  # A-2-3-4-5: el As hace de 1, la escalera vale 5
        escalera, orden = True, [5, 4, 3, 2, 1]

    if escalera and color: cat = 8
    elif repes == [4, 1]: cat = 7
    elif repes == [3, 2]: cat = 6
    elif color: cat = 5
    elif escalera: cat = 4
    elif repes == [3, 1, 1]: cat = 3
    elif repes == [2, 2, 1]: cat = 2
    elif repes == [2, 1, 1, 1]: cat = 1
    else: cat = 0
    return (cat, *orden)


def evaluar(cartas):
    """Mejor mano de 5 entre 5-7 cartas. Tuplas mayores = manos mejores.

    La escalera real es simplemente la escalera de color al As.
    """
    if not 5 <= len(cartas) <= 7:
        raise ValueError("Hacen falta entre 5 y 7 cartas")
    return max(_evaluar5(c) for c in combinations(cartas, 5))


def fase(mesa):
    """Fase de la partida según las cartas comunes en mesa."""
    if len(mesa) not in FASES:
        raise ValueError(f"Número de cartas en mesa no válido: {len(mesa)}")
    return FASES[len(mesa)]


def probabilidad_ganar(mano, mesa, rivales=1, simulaciones=5000, semilla=None):
    """Monte Carlo: reparte el resto al azar y cuenta victorias (empate entre k = 1/k)."""
    if len(mano) != 2:
        raise ValueError("La mano debe tener 2 cartas")
    fase(mesa)  # valida 0/3/4/5
    conocidas = list(mano) + list(mesa)
    if len(set(conocidas)) != len(conocidas):
        raise ValueError("Hay cartas repetidas")
    for c in conocidas:
        rango_y_palo(c)
    if rivales < 1:
        raise ValueError("Tiene que haber al menos 1 rival")

    rng = random.Random(semilla)
    mazo = [c for c in BARAJA if c not in conocidas]
    faltan = 5 - len(mesa)
    puntos = 0.0
    for _ in range(simulaciones):
        reparto = rng.sample(mazo, faltan + 2 * rivales)
        mesa_final = list(mesa) + reparto[:faltan]
        mia = evaluar(list(mano) + mesa_final)
        # Mano de cada rival: sus 2 cartas del reparto + la mesa completa
        rivales_ev = [evaluar(reparto[faltan + 2 * i: faltan + 2 * i + 2] + mesa_final)
                      for i in range(rivales)]
        mejor = max(rivales_ev)
        if mia > mejor:
            puntos += 1
        elif mia == mejor:
            puntos += 1 / (1 + rivales_ev.count(mejor))
    return puntos / simulaciones


def prob_jugadas(mano, mesa, simulaciones=2000, semilla=0):
    """Probabilidad de cada categoría de NOMBRES en la mano final (2 + 5 comunes al river).

    Exacta si faltan <= 2 cartas de mesa (se enumeran todas); en preflop, Monte Carlo.
    """
    if len(mano) != 2:
        raise ValueError("La mano debe tener 2 cartas")
    fase(mesa)  # valida 0/3/4/5
    conocidas = list(mano) + list(mesa)
    if len(set(conocidas)) != len(conocidas):
        raise ValueError("Hay cartas repetidas")
    for c in conocidas:
        rango_y_palo(c)

    mazo = [c for c in BARAJA if c not in conocidas]
    faltan = 5 - len(mesa)
    if faltan <= 2:
        repartos = combinations(mazo, faltan)
        total = math.comb(len(mazo), faltan)
    else:
        rng = random.Random(semilla)
        repartos = (rng.sample(mazo, faltan) for _ in range(simulaciones))
        total = simulaciones
    cuenta = [0] * len(NOMBRES)
    for extra in repartos:
        cuenta[evaluar(conocidas + list(extra))[0]] += 1
    return [n / total for n in cuenta]


def recomendar(prob, rivales, bote=0, a_pagar=0):
    """Devuelve (accion, motivo) comparando la probabilidad con el reparto justo y los pot odds."""
    # shortcut: regla simple de pot odds y reparto justo, no teoría de juegos; mejorar con rangos de rivales si hiciera falta
    justo = 1 / (rivales + 1)
    texto = f"probabilidad {prob:.0%}, reparto justo {justo:.0%}"
    if a_pagar == 0:
        if prob >= VENTAJA * justo:
            return "subir", f"{texto}: ventaja clara"
        return "pasar", f"{texto}: sin ventaja clara y no cuesta nada ver la siguiente carta"
    pot_odds = a_pagar / (bote + a_pagar)
    texto += f", pot odds {pot_odds:.0%}"
    if prob < pot_odds:
        return "retirarse", f"{texto}: la probabilidad no compensa lo que hay que pagar"
    if prob >= VENTAJA * justo:
        return "subir", f"{texto}: ventaja clara"
    return "igualar", f"{texto}: compensa pagar pero sin ventaja clara"


def _categoria_mesa(cartas):
    """Categoría de las cartas comunes solas (4 o 5): lo que la mesa da a todos."""
    if len(cartas) == 5:
        return _evaluar5(cartas)[0]
    # Con 4 cartas no hay escalera ni color: basta con contar repeticiones
    repes = [_valor(c) for c in cartas]
    veces = sorted((repes.count(v) for v in set(repes)), reverse=True)
    return {4: 7, 3: 3}.get(veces[0]) or (2 if veces[:2] == [2, 2] else 1 if veces[0] == 2 else 0)


def outs(mano, mesa):
    """Cartas que suben la categoría de TU mano en la siguiente carta (flop o turn).

    Se excluyen las mejoras que la mesa da a todos por igual (p. ej. emparejar la mesa).
    """
    # shortcut: cuenta subir de categoría, no si eso te hace ganar; mejorar con Monte Carlo por carta si hiciera falta
    if len(mesa) not in (3, 4):
        return {}
    vistas = list(mano) + list(mesa)
    actual = evaluar(vistas)[0]
    res = {}
    for c in BARAJA:
        if c in vistas:
            continue
        nueva = evaluar(vistas + [c])[0]
        if nueva > max(actual, _categoria_mesa(list(mesa) + [c])):
            res[c] = nueva
    return res


def prob_ligar(n_outs, mesa):
    """Probabilidad exacta de sacar al menos un out hasta el river (flop: 2 cartas; turn: 1)."""
    u = 52 - 2 - len(mesa)
    if len(mesa) == 3:
        return 1 - math.comb(u - n_outs, 2) / math.comb(u, 2)
    return n_outs / u
