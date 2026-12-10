# =============================================================================
# 01 - Teste de código preliminar
# =============================================================================

import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Configurações de imagem
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['font.family'] = 'serif'
plt.rcParams['legend.frameon'] = True

# =============================================================================
# 1. DIRETÓRIOS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent

# Dados coletados
dir_dados = BASE_DIR / 'data' / 'raw'

# Dados salvos
dir_graficos = BASE_DIR / 'results' / 'figures'
dir_textos = BASE_DIR / 'results' / 'tables'
dir_graficos.mkdir(parents=True, exist_ok=True)
dir_textos.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 2. LEITURA DOS DADOS
# =============================================================================

arquivo_tempo = os.path.join(dir_dados, "freqMaxtime.dat")
arquivo_saida = os.path.join(dir_dados, "freqMaxoutput.dat")

try:
    # Converte .dat em vetores
    tempo = np.loadtxt(arquivo_tempo)
    saida = np.loadtxt(arquivo_saida)
    
    # Vetor de amostras
    amostras = np.arange(len(saida))
    
    print("DADOS CARREGADOS")
except FileNotFoundError:
    print("DADOS NÃO CARREGADOS")
    raise

# =============================================================================
# 3. PLOT DO GRÁFICO
# =============================================================================
plt.close('all') # Limpa tela

fig, ax = plt.subplots(2, 1, figsize=(6, 6))

# GRÁFICO SUPERIOR: Saída vs Tempo (s)
ax[0].plot(tempo, saida, color='blue', linewidth=1.5)
ax[0].set_title('Resposta por Tempo (s)', fontsize=12)
ax[0].set_xlabel('Tempo (s)', fontsize=10)
ax[0].set_ylabel('Amplitude (V)', fontsize=10)
ax[0].tick_params(axis='both', labelsize=9)
ax[0].grid(True, linestyle='--', alpha=0.5)
ax[0].legend(fontsize=9, loc='upper right')

# GRÁFICO INFERIOR: Saída vs Amostras (k)
ax[1].plot(amostras, saida, color='green', linewidth=1.5)
ax[1].set_title('Resposta por Amostras (k)', fontsize=12)
ax[1].set_xlabel('Amostras (k)', fontsize=10)
ax[1].set_ylabel('Amplitude (V)', fontsize=10)
ax[1].tick_params(axis='both', labelsize=9)
ax[1].grid(True, linestyle='--', alpha=0.5)
ax[1].legend(fontsize=9, loc='upper right')


plt.tight_layout()

# =============================================================================
# 4. SALVAR DADOS
# =============================================================================

# Salva o gráfico
nome_grafico = "01_DadosEnsaioPreliminar.pdf"
caminho_grafico = os.path.join(dir_graficos, nome_grafico)
plt.savefig(caminho_grafico, format='pdf', bbox_inches='tight')
print("GRÁFICO SALVO")

plt.show() # Exibe figura

# Salva o texto
nome_texto = "01_DadosEnsaioPreliminar.txt"
caminho_texto = os.path.join(dir_textos, nome_texto)

with open(caminho_texto, 'w', encoding='utf-8') as f:
    f.write("=========================================\n")
    f.write("      RESULTADOS DO ENSAIO PRELIMINAR      \n")
    f.write("=========================================\n\n")
    f.write(f"Número total de amostras : {len(tempo)}\n")
    f.write(f"Tempo total de ensaio    : {tempo[-1]:.4f} segundos\n")
    f.write(f"Amplitude Máxima atingida: {np.max(saida):.4f}\n")
    f.write(f"Amplitude Mínima atingida: {np.min(saida):.4f}\n")
    f.write(f"Média do sinal de saída  : {np.mean(saida):.4f}\n")