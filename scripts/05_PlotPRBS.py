# =============================================================================
# 05 - Leitura e Plotagem do PRBS
# =============================================================================

import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Configurações de qualidade de imagem
plt.rcParams['pdf.fonttype'] = 42       # Evita fontes Type 3
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['font.family'] = 'serif'   # Fonte serifada (LaTeX)
plt.rcParams['legend.frameon'] = True   # Borda na legenda

# =============================================================================
# 1. DIRETÓRIOS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent

# Dados coletados
dir_dados = BASE_DIR / 'data' / 'raw'

# Diretórios dos dados salvos
dir_graficos = BASE_DIR / 'results' / 'figures'
dir_textos = BASE_DIR / 'results' / 'tables'
dir_graficos.mkdir(parents=True, exist_ok=True)
dir_textos.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 2. LEITURA DOS DADOS
# =============================================================================


arquivo_tempo = os.path.join(dir_dados, "PRBStime.dat")
arquivo_entrada = os.path.join(dir_dados, "PRBSinput.dat")
arquivo_saida = os.path.join(dir_dados, "PRBSoutput.dat")

try:
    # Converte .dat em vetores
    tempo = np.loadtxt(arquivo_tempo)
    entrada = np.loadtxt(arquivo_entrada)
    saida = np.loadtxt(arquivo_saida)
    
    print("\n\nDADOS CARREGADOS FFT \n\n")
except FileNotFoundError:
    print("\n\nDADOS NÃO CARREGADOS FFT \n\n")
    raise
    

# =============================================================================
# 4. PLOTAGEM DO GRÁFICO
# =============================================================================
plt.close('all') # Limpa tela

# 1. Aumentamos a largura da figura (de 13x4 para 16x5 ou 18x5) 
# Isso "estica" o eixo X, desfazendo o aspecto embolado do PRBS
fig, ax = plt.subplots(figsize=(16, 5))

# 2. Definição da divisão de dados
idx_corte = 500 # 500 amostras
tempo_corte = tempo[idx_corte] # Tempo exato em segundos onde ocorre a divisão


ax.plot(tempo[:idx_corte], entrada[:idx_corte], 
        color='blue', linewidth=1.2, linestyle='-', label='PRBS (Modelagem)')
ax.plot(tempo[:idx_corte], saida[:idx_corte], 
        color='red', linewidth=1.2, linestyle='-', label='Saída (Modelagem)')


ax.plot(tempo[idx_corte-1:], entrada[idx_corte-1:], 
        color='blue', linewidth=1.2, linestyle='--', alpha=0.8, label='PRBS (Simulação)')
ax.plot(tempo[idx_corte-1:], saida[idx_corte-1:], 
        color='red', linewidth=1.2, linestyle='--', alpha=0.8, label='Saída (Simulação)')

# Configurações visuais dos eixos
ax.set_title('Resposta ao sinal PRBS', fontsize=14)
ax.set_xlabel('Tempo (s)', fontsize=11)
ax.set_ylabel('Amplitude (V)', fontsize=11)
ax.tick_params(axis='both', labelsize=10)
ax.grid(True, linestyle='--', alpha=0.5)

# Legenda dividida em 2 colunas para não poluir ou tampar os dados
ax.legend(fontsize=12, loc='upper left', ncol=1)

# Ajusta margens para não sobrepor títulos e eixos
plt.tight_layout()

# =============================================================================
# 5. SALVAMENTO
# =============================================================================

# Salva o gráfico
nome_grafico = "05_PlotPRBS.pdf"
caminho_grafico = os.path.join(dir_graficos, nome_grafico)
plt.savefig(caminho_grafico, format='pdf', bbox_inches='tight')

plt.show() # Exibe figura
