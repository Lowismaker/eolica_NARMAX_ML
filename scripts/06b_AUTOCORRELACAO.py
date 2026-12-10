# =============================================================================
# 06b - Análise de Autocorrelação Linear e Quadrática
# =============================================================================

import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Configurações de qualidade de imagem
plt.rcParams['pdf.fonttype'] = 42        
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['font.family'] = 'serif'   
plt.rcParams['legend.frameon'] = True   

# 1. Carrega os dados brutos da saída
BASE_DIR = Path(__file__).resolve().parent.parent
dir_dados = BASE_DIR / 'data' / 'raw'
arquivo_saida = os.path.join(dir_dados, "PRBSoutput.dat")

try:
    y = np.loadtxt(arquivo_saida).ravel() 
except FileNotFoundError:
    print("ERRO: ARQUIVO PRBS NÃO ENCONTRADO.")
    raise

# 2. Remoção da média dos sinais Linear e Não Linear
y_lin = y - np.mean(y)
y_sq = (y**2) - np.mean(y**2)

# 3. Cálculo da Autocorrelação
n = len(y)
fac_lin = np.correlate(y_lin, y_lin, mode='full') / np.sum(y_lin**2)
fac_lin = fac_lin[n-1:]

fac_sq = np.correlate(y_sq, y_sq, mode='full') / np.sum(y_sq**2)
fac_sq = fac_sq[n-1:]

# 4. Determinação do Lag
lags_busca = 200

def encontrar_lag_criterio(fac, max_lags):

    for i in range(1, max_lags):
        # Critério 1: Cruzou o zero (ou atingiu exatamente zero)
        if fac[i] <= 0:
            return i, "Cruzamento por Zero"
        
        # Critério 2: Atingiu um mínimo local positivo
        if i < max_lags - 1 and fac[i] < fac[i+1]:
            return i, "Mínimo Local Positivo"
            
    # Fallback caso a série não decaia na janela estabelecida
    idx_min = np.argmin(fac[:max_lags])
    return idx_min, "Mínimo Global na Janela"

# Aplica a função para a FAC linear e quadrática
min_lin_idx, mot_lin = encontrar_lag_criterio(fac_lin, lags_busca)
min_sq_idx, mot_sq = encontrar_lag_criterio(fac_sq, lags_busca)

# Seleciona o menor lag entre o linear e o quadrático
k_min = min(min_lin_idx, min_sq_idx)

# Calcula o fator de decimação (determinar janela, aguirre diz 5-25)
D_sugerido = int(np.round(k_min / 25))
if D_sugerido < 1: 
    D_sugerido = 1

print(f"FAC Linear (y)         : Lag {min_lin_idx} -> Critério: {mot_lin}") 
print(f"FAC Quadrática (y^2)   : Lag {min_sq_idx} -> Critério: {mot_sq}") 
print(f"Lag Mínimo Adotado (k) : Lag {k_min}") 
print(f"Fator de Decimação (D) : {D_sugerido}") 

# 5. Gráfico Comparativo
plt.figure(figsize=(10, 5))
lags_plot = np.arange(175)

plt.plot(lags_plot, fac_lin[:175], 'b-', linewidth=2, label='FAC Linear (y)')
plt.plot(lags_plot, fac_sq[:175], 'r--', linewidth=2, label='FAC Não Linear ($y^2$)')
plt.axhline(y=0, color='k', linestyle='-', linewidth=1)

# Marca os pontos de corte adotados com círculos
if min_lin_idx < 175:
    plt.plot(min_lin_idx, fac_lin[min_lin_idx], 'bo', markersize=8, 
             label=f'Corte Linear (Lag {min_lin_idx})')
if min_sq_idx < 175:
    plt.plot(min_sq_idx, fac_sq[min_sq_idx], 'ro', markersize=8,
             label=f'Corte Quadrático (Lag {min_sq_idx})')

plt.xlabel('Atrasos (Lags)', fontsize=12)
plt.ylabel('Autocorrelação', fontsize=12)
plt.title('Funções de Autocorrelação Linear e Quadrática', fontsize=12)
plt.legend(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

# =============================================================================
# 6. Salvamento da Imagem
# =============================================================================
# Define o diretório alvo
dir_figuras = BASE_DIR / 'results' / 'figures'

# Garante que a pasta de destino exista (não dá erro se já existir)
dir_figuras.mkdir(parents=True, exist_ok=True)

# Define o nome do arquivo acompanhando a numeração do script
nome_arquivo = '06b_Autocorrelacao.pdf'

# Salva a figura em PDF
plt.savefig(os.path.join(dir_figuras, nome_arquivo), format='pdf', bbox_inches='tight')

plt.show()