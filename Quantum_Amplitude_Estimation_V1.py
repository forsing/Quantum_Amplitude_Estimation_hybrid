# Quantum_Amplitude_Estimation V1
# QAE - Quantum Amplitude Estimation 



# =====================================================================
# Quantum_Amplitude_Estimation_V1.py
# =====================================================================
#
# QUANTUM AMPLITUDE ESTIMATION
#
# HYBRID V1
#
# Conditional Historical Distribution
# Quantum Amplitude Estimation
# Controlled Grover Powers
# Inverse Quantum Fourier Transform
# Conditional Overlap Distribution
# Exact Global MAP
#
# LOTO 7/39
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro 16 GB RAM
#
# =====================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import math
import random
import itertools
import hashlib
import re

from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import QFT
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)


# =====================================================================
# CSV FAJLOVI
# =====================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# =====================================================================
# KONFIGURACIJA
# =====================================================================

N = 39
K = 7

MAX_RUN = 4

PHASE_QUBITS = 6

STRENGTHS = (
    32.0,
    96.0,
    256.0,
    512.0
)

DETAILS = False
RUN_INTERNAL_CHECKS = True

EPS = 1.0e-12

LINE = "=" * 66


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def resolve_files():

    if all(p.is_file() for p in FILES):
        return FILES

    if all(p.is_file() for p in ALTERNATIVE_FILES):
        return ALTERNATIVE_FILES

    raise FileNotFoundError(
        "Nije pronadjena kompletna grupa CSV fajlova."
    )


def load_csv(path):

    rows = []

    with path.open("r", encoding="utf-8-sig") as f:

        for line_number, line in enumerate(f, 1):

            line = line.strip().replace('"', "")

            if not line:
                continue

            parts = [
                x for x in re.split(r"[,;\s|]+", line)
                if x
            ]

            if len(parts) != K:
                raise ValueError(
                    f"{path.name}, red {line_number}: ocekujem 7 brojeva."
                )

            row = tuple(sorted(map(int, parts)))

            if len(set(row)) != K or min(row) < 1 or max(row) > N:
                raise ValueError(
                    f"{path.name}, red {line_number}: neispravna kombinacija."
                )

            rows.append(row)

    require(
        len(rows) >= 150,
        "Nedovoljno istorijskih kola."
    )

    draws = np.asarray(rows, dtype=np.int64)

    encoded = np.zeros(
        (len(draws), N),
        dtype=np.uint8
    )

    encoded[np.arange(len(draws))[:, None], draws - 1] = 1

    return encoded


def maximum_run(combination):

    longest = 0
    current = 0
    previous = -2

    for value in sorted(combination):

        current = current + 1 if value == previous + 1 else 1

        longest = max(longest, current)

        previous = value

    return longest


# =====================================================================
# QUANTUM AMPLITUDE ESTIMATION
# =====================================================================
#
# Ulazno stanje:
#
# |psi> = suma_j sqrt(w_j) |j>
#         (
#           sqrt(1-p_j)|0> + sqrt(p_j)|1>
#         )
#
# Poslednji kubit je indikator uspesnog dogadjaja.
#
# Groverov operator:
#
# Q = (2|psi><psi| - I) S_good
#
# S_good menja znak uspesnih komponenti.
#
# Fazni registar:
#
#     H
#     kontrolisani Q^(2^j)
#     inverzna QFT
#
# Procena:
#
#     suma_y P(y) sin^2(pi*y/M)
#
# Koristimo celu raspodelu faznog registra.
# Nema slucajnog uzorkovanja.
#
# =====================================================================

class QuantumAmplitudeEstimation:

    def __init__(self, phase_qubits):

        self.m = phase_qubits

        self.M = 1 << phase_qubits

        self.grid = np.sin(
            np.pi * np.arange(self.M) / self.M
        ) ** 2

        self.inverse_qft = QFT(
            self.m,
            inverse=True,
            do_swaps=True
        ).to_gate()

    def estimate_state(self, psi):

        psi = np.asarray(
            psi,
            dtype=np.complex128
        )

        dimension = len(psi)

        system_qubits = int(
            round(math.log2(dimension))
        )

        require(
            dimension == 1 << system_qubits,
            "Dimenzija stanja nije stepen dvojke."
        )

        norm = float(np.linalg.norm(psi))

        require(
            abs(norm - 1.0) < 1.0e-9,
            "Ulazno QAE stanje nije normalizovano."
        )

        psi = psi / norm

        reflection = (
            2.0 * np.outer(psi, psi.conj())
            - np.eye(dimension)
        )

        # Najvisi sistemski kubit je indikator uspeha.

        oracle = np.ones(dimension)

        oracle[dimension // 2:] = -1.0

        grover = reflection * oracle[None, :]

        require(
            np.allclose(
                grover.conj().T @ grover,
                np.eye(dimension),
                atol=1.0e-10,
                rtol=0.0
            ),
            "Groverov operator nije unitaran."
        )

        total_qubits = self.m + system_qubits

        circuit = QuantumCircuit(total_qubits)

        phase_register = list(range(self.m))

        system_register = list(
            range(self.m, total_qubits)
        )

        circuit.initialize(
            psi,
            system_register
        )

        for qubit in phase_register:
            circuit.h(qubit)

        p0 = np.array(
            [[1, 0], [0, 0]],
            dtype=np.complex128
        )

        p1 = np.array(
            [[0, 0], [0, 1]],
            dtype=np.complex128
        )

        power = grover.copy()

        for qubit in phase_register:

            controlled = (
                np.kron(np.eye(dimension), p0)
                + np.kron(power, p1)
            )

            circuit.unitary(
                controlled,
                [qubit] + system_register
            )

            power = power @ power

        circuit.append(
            self.inverse_qft,
            phase_register
        )

        state = Statevector.from_instruction(
            circuit
        )

        probabilities = np.abs(
            np.asarray(state.data).reshape(
                dimension,
                self.M
            )
        ) ** 2

        phase_probability = probabilities.sum(
            axis=0
        )

        require(
            abs(phase_probability.sum() - 1.0) < 1.0e-8,
            "Fazni registar nije normalizovan."
        )

        estimate = float(
            phase_probability @ self.grid
        )

        require(
            -1.0e-10 <= estimate <= 1.0 + 1.0e-10,
            "QAE procena izvan granica."
        )

        return float(
            np.clip(estimate, 0.0, 1.0)
        )

    def estimate_mixture(self, weights, probabilities):

        weights = np.asarray(
            weights,
            dtype=np.float64
        )

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64
        )

        require(
            weights.shape == probabilities.shape,
            "Neuskladjene dimenzije QAE ulaza."
        )

        require(
            np.all(weights >= 0.0)
            and weights.sum() > 0.0,
            "Neispravne mase konteksta."
        )

        require(
            np.all(probabilities >= 0.0)
            and np.all(probabilities <= 1.0),
            "Neispravne uslovne verovatnoce."
        )

        weights = weights / weights.sum()

        amplitudes = np.concatenate((
            np.sqrt(weights * (1.0 - probabilities)),
            np.sqrt(weights * probabilities)
        ))

        return self.estimate_state(amplitudes)


# =====================================================================
# ISTORIJSKI KONTEKST
# =====================================================================

def prepare_history(encoded):

    n = len(encoded)

    older = np.empty_like(encoded)

    oldest = np.empty_like(encoded)

    older[0] = encoded[0]

    older[1:] = encoded[:-1]

    oldest[:2] = encoded[0]

    oldest[2:] = encoded[:-2]

    context = (
        2 * older.astype(np.int64)
        + oldest.astype(np.int64)
    )

    overlaps = np.zeros(
        n,
        dtype=np.int64
    )

    overlaps[1:] = np.sum(
        encoded[1:] * encoded[:-1],
        axis=1
    )

    overlap_context = np.minimum(
        overlaps,
        3
    )

    return context, overlap_context


# =====================================================================
# HYBRID UCENJE
# =====================================================================
#
# Za svaki broj uslovljavamo predikciju njegovim
# prisustvom u poslednjem poznatom kolu.
#
# Cetiri starija istorijska konteksta ulaze
# u amplitudno kodiranje.
#
# QAE marginalizuje ta cetiri konteksta.
#
# =====================================================================

def fit_model(encoded, stop, strength, qae):

    context, overlap_context = prepare_history(
        encoded
    )

    previous = encoded[:stop]

    target = encoded[1:stop + 1]

    historical = context[:stop]

    table = np.empty(
        (N, 2),
        dtype=np.float64
    )

    global_rate = float(
        target.mean()
    )

    for number in range(N):

        overall = (
            target[:, number].sum()
            + strength * global_rate
        ) / (
            stop + strength
        )

        for state in range(2):

            selected = (
                previous[:, number] == state
            )

            states = historical[
                selected,
                number
            ]

            outcomes = target[
                selected,
                number
            ]

            counts = np.bincount(
                states,
                minlength=4
            ).astype(np.float64)

            successes = np.bincount(
                states,
                weights=outcomes,
                minlength=4
            )

            conditional = (
                successes + strength * overall
            ) / (
                counts + strength
            )

            weights = counts.copy()

            if weights.sum() == 0.0:

                weights[0] = 1.0

            table[number, state] = qae.estimate_mixture(
                weights,
                conditional
            )

    # -------------------------------------------------------------
    # Posebna QAE procena dogadjaja:
    #
    # najmanje dva broja ponavljaju se iz prethodnog kola.
    # -------------------------------------------------------------

    repeated = np.sum(
        previous * target,
        axis=1
    )

    event = (
        repeated >= 2
    ).astype(np.float64)

    global_event = (
        event.sum() + 0.5
    ) / (
        len(event) + 1.0
    )

    overlap_table = np.empty(4)

    for state in range(4):

        selected = (
            overlap_context[:stop] == state
        )

        # Stariji kontekst je broj clanova
        # prethodnog-prethodnog preklopa.

        latent = np.zeros(
            stop,
            dtype=np.int64
        )

        latent[1:] = overlap_context[:stop - 1]

        latent = latent[selected]

        outcomes = event[selected]

        counts = np.bincount(
            latent,
            minlength=4
        ).astype(np.float64)

        successes = np.bincount(
            latent,
            weights=outcomes,
            minlength=4
        )

        conditional = (
            successes + strength * global_event
        ) / (
            counts + strength
        )

        if counts.sum() == 0.0:

            counts[0] = 1.0

        overlap_table[state] = qae.estimate_mixture(
            counts,
            conditional
        )

    return (
        np.clip(table, EPS, 1.0 - EPS),
        np.clip(overlap_table, EPS, 1.0 - EPS)
    )


# =====================================================================
# EGZAKTNA NORMALIZACIJA PREKLAPANJA
# =====================================================================
#
# Dve disjunktne klase kombinacija:
#
#     R = 0 ili 1 ponovljen broj
#     R >= 2 ponovljena broja
#
# Svaka klasa dobija zasebnu QAE masu.
#
# =====================================================================

def overlap_partition(odds, previous, cardinality=K):

    odds = np.atleast_2d(
        np.asarray(odds, dtype=np.float64)
    )

    previous = np.atleast_2d(
        np.asarray(previous, dtype=np.int64)
    )

    batch, width = odds.shape

    dp = np.zeros(
        (batch, cardinality + 1, 3),
        dtype=np.float64
    )

    dp[:, 0, 0] = 1.0

    for index in range(width):

        updated = dp.copy()

        weight = odds[:, index, None]

        repeated = previous[:, index, None]

        for count in range(3):

            source = dp[:, :-1, count] * weight

            updated[:, 1:, count] += (
                source * (1 - repeated)
            )

            updated[:, 1:, min(2, count + 1)] += (
                source * repeated
            )

        dp = updated

    result = np.column_stack((
        dp[:, cardinality, 0]
        + dp[:, cardinality, 1],
        dp[:, cardinality, 2]
    ))

    require(
        np.all(np.isfinite(result))
        and np.all(result > 0.0),
        "Neispravna normalizacija preklapanja."
    )

    return result


def materialize(model, previous, overlap_states):

    table, overlap_table = model

    p = table[
        np.arange(N)[None, :],
        previous.astype(np.int64)
    ]

    odds = p / (1.0 - p)

    event = overlap_table[
        overlap_states
    ]

    masses = np.column_stack((
        1.0 - event,
        event
    ))

    partition = overlap_partition(
        odds,
        previous
    )

    corrections = (
        np.log(masses)
        - np.log(partition)
    )

    return np.log(odds), corrections


def score_model(model, encoded, start, stop):

    _, overlap_context = prepare_history(
        encoded
    )

    previous = encoded[start:stop]

    target = encoded[start + 1:stop + 1]

    log_odds, corrections = materialize(
        model,
        previous,
        overlap_context[start:stop]
    )

    event = (
        np.sum(previous * target, axis=1) >= 2
    ).astype(np.int64)

    log_probability = (
        np.sum(target * log_odds, axis=1)
        + corrections[np.arange(len(target)), event]
    )

    require(
        np.all(np.isfinite(log_probability))
        and np.all(log_probability <= 1.0e-8),
        "Neispravna verovatnoca istorijske kombinacije."
    )

    return -float(log_probability.mean())


# =====================================================================
# EXACT GLOBAL MAP
# =====================================================================

def exact_map(log_odds, previous, corrections, cardinality=K):

    width = len(log_odds)

    states = {
        (0, 0, 0): (0.0, tuple())
    }

    for index in range(width):

        updated = {}

        remaining = width - index - 1

        for (count, repeat, run), (score, chosen) in states.items():

            for bit in (0, 1):

                new_count = count + bit

                if new_count > cardinality:
                    continue

                if new_count + remaining < cardinality:
                    continue

                new_run = run + 1 if bit else 0

                if new_run > MAX_RUN:
                    continue

                new_repeat = min(
                    2,
                    repeat + bit * int(previous[index])
                )

                new_score = (
                    score + bit * float(log_odds[index])
                )

                new_chosen = (
                    chosen + (index + 1,)
                    if bit else chosen
                )

                key = (
                    new_count,
                    new_repeat,
                    new_run
                )

                old = updated.get(key)

                if (
                    old is None
                    or new_score > old[0]
                    or (
                        new_score == old[0]
                        and new_chosen < old[1]
                    )
                ):

                    updated[key] = (
                        new_score,
                        new_chosen
                    )

        states = updated

    candidates = []

    for (count, repeat, run), (score, chosen) in states.items():

        if count != cardinality:
            continue

        event = int(repeat >= 2)

        candidates.append((
            score + float(corrections[event]),
            chosen
        ))

    require(
        bool(candidates),
        "Nema dozvoljenog MAP maksimuma."
    )

    return min(
        candidates,
        key=lambda item: (-item[0], item[1])
    )


# =====================================================================
# INTERNE PROVERE
# =====================================================================

def internal_checks(qae):

    for p in (0.0, 0.5, 1.0):

        psi = np.array([
            math.sqrt(1.0 - p),
            math.sqrt(p)
        ])

        result = qae.estimate_state(psi)

        require(
            abs(result - p) < 1.0e-9,
            "QAE granicni slucaj nije ispravan."
        )

    weights = np.array([
        0.1, 0.2, 0.3, 0.4
    ])

    p = np.array([
        0.13, 0.26, 0.48, 0.72
    ])

    result = qae.estimate_mixture(
        weights,
        p
    )

    require(
        abs(result - float(weights @ p)) < 0.04,
        "QAE procena previse odstupa."
    )

    odds = np.linspace(
        0.12,
        1.05,
        11
    )

    previous = np.array([
        1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0
    ])

    cardinality = 5

    partition = overlap_partition(
        odds,
        previous,
        cardinality
    )[0]

    brute_partition = np.zeros(2)

    event_probability = np.array([
        0.61,
        0.39
    ])

    correction = (
        np.log(event_probability)
        - np.log(partition)
    )

    brute_best = -math.inf

    total_probability = 0.0

    for combination in itertools.combinations(
        range(len(odds)),
        cardinality
    ):

        indices = np.asarray(combination)

        group = int(
            previous[indices].sum() >= 2
        )

        mass = float(
            np.prod(odds[indices])
        )

        brute_partition[group] += mass

        probability = (
            mass
            * event_probability[group]
            / partition[group]
        )

        total_probability += probability

        if maximum_run(combination) <= MAX_RUN:

            brute_best = max(
                brute_best,
                math.log(probability)
            )

    require(
        np.allclose(partition, brute_partition),
        "Normalizacija se ne slaze sa enumeracijom."
    )

    require(
        abs(total_probability - 1.0) < 1.0e-10,
        "Ukupna raspodela nije normalizovana."
    )

    score, _ = exact_map(
        np.log(odds),
        previous,
        correction,
        cardinality
    )

    require(
        abs(score - brute_best) < 1.0e-10,
        "MAP se ne slaze sa enumeracijom."
    )


# =====================================================================
# OBRADA JEDNOG CSV FAJLA
# =====================================================================

def process_dataset(path, qae):

    print()
    print(path.name, flush=True)

    encoded = load_csv(path)

    n = len(encoded) - 1

    train_end = int(n * 0.70)

    validation_end = int(n * 0.85)

    best_strength = None

    best_nll = math.inf

    # -------------------------------------------------------------
    # 1. VALIDACIJA
    # -------------------------------------------------------------

    for strength in STRENGTHS:

        model = fit_model(
            encoded,
            train_end,
            strength,
            qae
        )

        nll = score_model(
            model,
            encoded,
            train_end,
            validation_end
        )

        if nll < best_nll:

            best_nll = nll

            best_strength = strength

    require(
        best_strength is not None,
        "Validacija nije izabrala parametre."
    )

    print(
        f"VALIDACIJA | NLL {best_nll:.8f}",
        flush=True
    )

    # -------------------------------------------------------------
    # 2. NEZAVISNI TEST
    # -------------------------------------------------------------

    test_model = fit_model(
        encoded,
        validation_end,
        best_strength,
        qae
    )

    test_nll = score_model(
        test_model,
        encoded,
        validation_end,
        n
    )

    print(
        f"TEST       | NLL {test_nll:.8f}",
        flush=True
    )

    # -------------------------------------------------------------
    # 3. ZAVRSNO UCENJE
    # -------------------------------------------------------------

    final_model = fit_model(
        encoded,
        n,
        best_strength,
        qae
    )

    _, overlap_context = prepare_history(
        encoded
    )

    log_odds, corrections = materialize(
        final_model,
        encoded[-1:],
        overlap_context[-1:]
    )

    # -------------------------------------------------------------
    # 4. NEXT
    # -------------------------------------------------------------

    score, combination = exact_map(
        log_odds[0],
        encoded[-1],
        corrections[0]
    )

    require(
        len(combination) == K
        and len(set(combination)) == K
        and min(combination) >= 1
        and max(combination) <= N
        and maximum_run(combination) <= MAX_RUN,
        "Neispravan NEXT rezultat."
    )

    selected = np.asarray(combination) - 1

    repeat = int(
        encoded[-1, selected].sum()
    )

    direct = (
        log_odds[0, selected].sum()
        + corrections[0, int(repeat >= 2)]
    )

    require(
        abs(score - direct) < 1.0e-9
        and score <= 1.0e-9,
        "Neispravna NEXT verovatnoca."
    )

    print(
        "NEXT       | "
        + " ".join(f"{x:02d}" for x in combination),
        flush=True
    )

    if DETAILS:

        print(f"Istorijski prelazi: {n}")
        print(f"Strength: {best_strength}")
        print(f"Phase qubits: {qae.m}")
        print(f"Ponovljenih brojeva: {repeat}")
        print(f"NEXT P: {math.exp(score):.12e}")

    signature = hashlib.sha256(
        encoded.tobytes()
    ).hexdigest()

    distribution = np.concatenate((
        log_odds[0],
        corrections[0]
    ))

    return path, combination, signature, distribution


# =====================================================================
# PROVERA ISTIH REZULTATA
# =====================================================================

def verify_duplicates(results):

    for first, second in itertools.combinations(results, 2):

        if first[1] != second[1]:
            continue

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first[0].name)
        print(second[0].name)

        if first[2] == second[2]:

            print("Identicni ulazni podaci.")

        elif np.allclose(
            first[3],
            second[3],
            atol=1.0e-12,
            rtol=1.0e-10
        ):

            print("Upozorenje: skoro identicni QAE parametri.")

        else:

            print("Razliciti QAE modeli daju isti MAP maksimum.")


# =====================================================================
# MAIN
# =====================================================================

def main():

    print(LINE)
    print("Quantum Amplitude Estimation Hybrid V1")
    print("Conditional Distribution | Controlled Grover Powers")
    print("Inverse QFT | Overlap Distribution | Exact MAP")
    print(LINE, flush=True)

    files = resolve_files()

    qae = QuantumAmplitudeEstimation(
        PHASE_QUBITS
    )

    if RUN_INTERNAL_CHECKS:
        internal_checks(qae)

    results = []

    for path in files:

        results.append(
            process_dataset(path, qae)
        )

    verify_duplicates(results)

    print()
    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Amplitude Estimation Hybrid V1
Conditional Distribution | Controlled Grover Powers
Inverse QFT | Overlap Distribution | Exact MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.54829586
TEST       | NLL 16.54714015
NEXT       | 03 04 05 08 12 14 23

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.55348830
TEST       | NLL 16.55111643
NEXT       | 08 14 22 23 24 30 39

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.55215488
TEST       | NLL 16.56347236
NEXT       | 02 04 11 23 26 34 37

==================================================================
"""



"""
Quantum Amplitude Estimation (QAE).

Kvantna procena verovatnoće određenog događaja pomoću Groverovih operatora i procene faze.

Procena zajedničke verovatnoće istorijskih obrazaca i njihovih narednih ishoda.

Komponenta	                    V1 Hybrid	                    V2 Quantum
Priprema istorijskih stanja	    Klasično statističko učenje	    Kvantna memorija
Amplitude Estimation	        Qiskit	                        Qiskit
Groverov operator	            Da	                            Da
Inverzna QFT	                Da	                            Da
Klasični ML	                    Da	                            Ne

QAE ima teorijsku prednost u broju potrebnih upita u odnosu na klasično Monte Karlo uzorkovanje. 


U oba će Qiskit izvršavati kontrolisane Groverove operacije i inverznu QFT, a procena iz faznog registra ulaziće direktno u NEXT raspodelu.


V1 Hybrid koristi klasično učenje uslovnih istorijskih raspodela i Qiskit QAE za procenu verovatnoća.
- Četiri istorijska konteksta.
- Groverov operator.
- Kontrolisane potencije Groverovog operatora.
- Inverzna kvantna Fourierova transformacija.
- Posebna procena verovatnoće ponavljanja najmanje dva broja.
- Egzaktna normalizacija i globalni MAP.
"""
