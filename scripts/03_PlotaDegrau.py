# =============================================================================
# 03 - Leitura e Plotagem da Resposta ao degrau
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

arquivo_tempo = os.path.join(dir_dados, "degrauTime.dat")
arquivo_entrada = os.path.join(dir_dados, "degrauInput.dat")
arquivo_saida = os.path.join(dir_dados, "degrauOutput.dat")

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
# 3. CÁLCULO DE PARÂMETROS
# =============================================================================

# 1. Encontra onde ocorre o degrau
idx_degrau = np.argmax(np.abs(np.diff(entrada)))
t_degrau = tempo[idx_degrau]

# 2. Médias da 50 amostras antes do degrau
u_inicial = np.mean(entrada[idx_degrau - 50 : idx_degrau])
y_inicial = np.mean(saida[idx_degrau - 50 : idx_degrau])

# 3. Médias da 50 amostras antes do degrau em regime permanente
u_final = np.mean(entrada[-50:])
y_final = np.mean(saida[-50:]) 

delta_u = u_final - u_inicial
delta_y = y_final - y_inicial

# Ganho Estático (K)
K_estatico = delta_y / delta_u if delta_u != 0 else 0

# Tau - 63.2%
y_63 = y_inicial + (0.632 * delta_y)
# Acha o primeiro índice após o degrau onde a saída ultrapassa 63.2%
idx_tau = np.where(saida[idx_degrau:] >= y_63)[0][0] + idx_degrau
t_63 = tempo[idx_tau]
tau = t_63 - t_degrau

# Tempo de Acomodação (ts - 2%)
y_98 = y_inicial + (0.98 * delta_y)
idx_ts = np.where(saida[idx_degrau:] >= y_98)[0][0] + idx_degrau
t_98 = tempo[idx_ts]
ts_2porcento = t_98 - t_degrau

# =============================================================================
# 4. PLOTAGEM DO GRÁFICO
# =============================================================================
plt.close('all') # Limpa tela

fig, ax = plt.subplots(figsize=(8, 4))

# Plota a Entrada
ax.plot(tempo, entrada, color='black', linewidth=1.5, label='Sinal de Entrada (u)')

# Plota a Saída
ax.plot(tempo, saida, color='blue', linewidth=2, label='Sinal de Saída (y)')

ax.axhline(y=y_inicial, color='gray', linestyle=':', linewidth=1.5, label=f'Regime Inicial ({y_inicial:.2f} V)')
ax.axhline(y=y_63, color='orange', linestyle='--', linewidth=1.5, label=f'63,2% da Saída ({y_63:.2f} V)')
ax.axhline(y=y_final, color='red', linestyle='-.', linewidth=1.5, label=f'Regime Permanente ({y_final:.2f} V)')

# Plota o ponto exato do cruzamento da constante de tempo (Tau)
ax.plot(t_63, y_63, marker='o', color='green', markersize=9, zorder=5)

ax.set_title('Resposta ao Degrau', fontsize=12)
ax.set_xlabel('Tempo (s)', fontsize=10)
ax.set_ylabel('Amplitude (V)', fontsize=10)
ax.tick_params(axis='both', labelsize=9)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=9, loc='lower right')

# Ajusta margens para não sobrepor títulos e eixos
plt.tight_layout()

# =============================================================================
# 5. SALVAMENTO
# =============================================================================

# Salva o gráfico
nome_grafico = "03_PlotaDegrau.pdf"
caminho_grafico = os.path.join(dir_graficos, nome_grafico)
plt.savefig(caminho_grafico, format='pdf', bbox_inches='tight')

plt.show() # Exibe figura

# Salva o texto
nome_texto = "03_PlotaDegrau.txt"
caminho_texto = os.path.join(dir_textos, nome_texto)

with open(caminho_texto, 'w', encoding='utf-8') as f:
    f.write("=========================================\n")
    f.write("      RESULTADOS DO ENSAIO AO DEGRAU      \n")
    f.write("=========================================\n\n")
    f.write(f"Número total de amostras   : {len(tempo)}\n")
    f.write(f"Tempo total de ensaio      : {tempo[-1]:.4f} s\n")
    f.write("-" * 40 + "\n")
    f.write(f"Tensão Inicial Entrada (u) : {u_inicial:.4f} V\n")
    f.write(f"Tensão Final Entrada (u)   : {u_final:.4f} V\n")
    f.write(f"Variação do Degrau (du)    : {delta_u:.4f} V\n")
    f.write("-" * 40 + "\n")
    f.write(f"Tensão Inicial Saída (y)   : {y_inicial:.4f} V\n")
    f.write(f"Tensão Final Saída (y_ss)  : {y_final:.4f} V\n")
    f.write(f"Variação da Saída (dy)     : {delta_y:.4f} V\n")
    f.write("-" * 40 + "\n")
    f.write("      INÉRCIA DO SISTEMA      \n")
    f.write("-" * 40 + "\n")
    f.write(f"Ganho Estático (K)         : {K_estatico:.4f} V/V\n")
    f.write(f"Instante do Degrau (t0)    : {t_degrau:.4f} s\n")
    f.write(f"Constante de Tempo (Tau)   : {tau:.4f} s\n")
    f.write(f"Tempo de Acomodação (2%)   : {ts_2porcento:.4f} s\n")