# =============================================================================
# 04 - PARÂMETROS NARMAX (SysIdentPy)
# =============================================================================

import os
from pathlib import Path
import numpy as np

# =============================================================================
# 1. DIRETÓRIOS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
dir_textos = BASE_DIR / 'results' / 'tables'
dir_textos.mkdir(parents=True, exist_ok=True)

# Parâmetros inerciais extraídos do script (03_PlotaDegrau.py)
ts_sistema = 2.4962      # Tempo de acomodação (s)
Ts_escolhido = 0.1042    # Tempo de amostragem definido (s)

# =============================================================================
# 2. LAGS PARA A BUSCA FROLS
# =============================================================================

numero_amostras_acomodacao = ts_sistema / Ts_escolhido

# Arredonda para o inteiro superior
lags_recomendados = int(np.ceil(numero_amostras_acomodacao))

print(f"Tempo de Acomodação do Sistema : {ts_sistema:.4f} s")
print(f"Tempo de Amostragem do Ensaio  : {Ts_escolhido:.4f} s")
print(f"Lags Recomendados (xlag, ylag) : {lags_recomendados} amostras")

# =============================================================================
# 3. SALVAMENTO DOS PARÂMETROS PARA A METODOLOGIA DA DISSERTAÇÃO
# =============================================================================

nome_texto = "04_ParamPRBS.txt"
caminho_texto = os.path.join(dir_textos, nome_texto)

with open(caminho_texto, 'w', encoding='utf-8') as f:
    f.write("=========================================\n")
    f.write("    PARAMETRIZAÇÃO FROLS SYSIDENTPY   \n")
    f.write("=========================================\n\n")
    
    f.write("--- 1. REFERÊNCIAS FÍSICAS DA PLANTA ---\n")
    f.write(f"Tempo de Acomodação (ts) : {ts_sistema:.4f} s\n")
    f.write(f"Tempo de Amostragem (Ts)   : {Ts_escolhido:.4f} s\n\n")
    
    f.write("--- 2. (LAGS) ---\n")
    f.write(f"Número Máximo de Atrasos Calculado: {numero_amostras_acomodacao:.2f}\n")
    f.write(f"Valor Inteiro Adotado para Busca  : {lags_recomendados}\n\n")
    
    f.write("--- 3. PARÂMETROS SYSIDENTPY) ---\n")
    f.write("modelo = FROLS(\n")
    f.write("    order_selection=False,\n")
    f.write("    n_terms=15,\n")
    f.write(f"    ylag={lags_recomendados},\n")
    f.write(f"    xlag={lags_recomendados},\n")
    f.write("    info_criteria='bic',\n")
    f.write("    estimator='least_squares',\n")
    f.write("    basis_function=Polynomial(degree=2)\n")