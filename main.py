import numpy as np
import pandas as pd

# Definição da matriz de transição seguindo a ordem dos estados: 0: Verde (V), 1: Amarelo (A), 2: Vermelho (R)
# Simulação das probabilidades futuras multiplicando a matriz por si mesma (P^n)
# Calcula numericamente a distribuição estacionária (pi)

# Definição dos estados
estados = ["Verde", "Amarelo", "Vermelho"]

# Construção da Matriz de Transição (P)
P = np.array(
    [
        [11 / 12, 1 / 12, 0],  # De Verde para: V, A, R
        [0, 0, 1],  # De Amarelo para: V, A, R
        [1 / 11, 0, 10 / 11],  # De Vermelho para: V, A, R
    ]
)

# 1. Exibição da Matriz de Transição
print("\n Matriz de Transição Original (P) \n")
df_P = pd.DataFrame(P, index=estados, columns=estados)
print(df_P.head().round(4))
print("\n" + "=" * 50 + "\n")

# 2. Cálculo de probabilidades futuras (P^n)
# Exemplo: Estado após 3 intervalos de 5 segundos (15 segundos no total)
n_intervalos = 3
P_n = np.linalg.matrix_power(P, n_intervalos)

print(
    f" Probabilidades após {n_intervalos} intervalos ({n_intervalos * 5} segundos) \n"
)
df_Pn = pd.DataFrame(P_n, index=estados, columns=estados)
print(df_Pn.round(4))
print("\n" + "=" * 50 + "\n")

# 3. Cálculo da Distribuição Estacionária (Longo Prazo)
autovalores, autovetores = np.linalg.eig(P.T)

# Procuramos o autovetor correspondente ao autovalor próximo de 1
indice_um = np.argmin(np.abs(autovalores - 1.0))
vetor_estacionario = np.real(autovetores[:, indice_um])

# Normalizando para que a soma das probabilidades seja igual a 1
pi = vetor_estacionario / np.sum(vetor_estacionario)

print(" Distribuição Estacionária (Comportamento de Longo Prazo) \n")
df_pi = pd.DataFrame(pi, index=estados, columns=["PE"])  # Probabilidade Estacionária
print(df_pi.round(4))
print("\n" + "=" * 50 + "\n")

# 4. Comparação com os valores reais do ciclo do semáforo
print(" Valores Teóricos do Ciclo Real para Comparação \n")
df_teorico = pd.DataFrame(
    [60 / 120, 5 / 120, 55 / 120],
    index=estados,
    columns=["PCR"],  # Proporção do Ciclo Real
)
print(df_teorico.round(4) * 100)
