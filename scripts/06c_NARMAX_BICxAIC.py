# =============================================================================
# 09 - Comparação BIC vs AIC
# =============================================================================

import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Importa SysIdentPy
from sysidentpy.basis_function import Polynomial
from sysidentpy.model_structure_selection import FROLS
from sysidentpy.parameter_estimation.estimators import LeastSquares

# Configurações de qualidade de imagem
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

# Diretórios dos dados salvos
dir_graficos = BASE_DIR / 'results' / 'figures'
dir_textos = BASE_DIR / 'results' / 'tables'
dir_graficos.mkdir(parents=True, exist_ok=True)
dir_textos.mkdir(parents=True, exist_ok=True)

arquivo_entrada = os.path.join(dir_dados, 'PRBSinput.dat')
arquivo_saida = os.path.join(dir_dados, 'PRBSoutput.dat')

try:
  u = np.loadtxt(arquivo_entrada).reshape(-1, 1)
  y = np.loadtxt(arquivo_saida).reshape(-1, 1)
except FileNotFoundError:
  print('\nERRO: ARQUIVOS PRBS NÃO ENCONTRADOS \n')
  raise

# =============================================================================
# 2. SPLIT TREINAMENTO 55% VALIDAÇÃO 45%
# =============================================================================
D = 3  # Fator de decimação

# Aplica a decimação nos vetores brutos
u_decimado = u[::D]
y_decimado = y[::D]

corte = int(len(y_decimado) * 0.50)


u_treino, y_treino = u_decimado[:corte], y_decimado[:corte]
u_valida, y_valida = u_decimado[corte:], y_decimado[corte:]

# =============================================================================
# 3. PROJETO DOS MODELOS (BIC e AIC)
# =============================================================================
funcao_base = Polynomial(degree=3)
estimador_ls = LeastSquares(unbiased=False)
max_termos = 50

print('Treinando modelo para obter a curva do BIC...')
modelo_bic = FROLS(
    order_selection=True,
    n_info_values=max_termos,
    ylag=3,
    xlag=3,
    info_criteria='bic',
    estimator=estimador_ls,
    basis_function=funcao_base,
    model_type='NARMAX',
)
modelo_bic.fit(X=u_treino, y=y_treino)

print('Treinando modelo para obter a curva do AIC...')
modelo_aic = FROLS(
    order_selection=True,
    n_info_values=max_termos,
    ylag=3,
    xlag=3,
    info_criteria='aic',
    estimator=estimador_ls,
    basis_function=funcao_base,
    model_type='NARMAX',
)
modelo_aic.fit(X=u_treino, y=y_treino)

# Número de regressores selecionados pela regra interna do SysIdentPy
n_termos_bic = len(modelo_bic.final_model)
n_termos_aic = len(modelo_aic.final_model)

print(f'\nNº de regressores selecionados pelo BIC: {n_termos_bic}')
print(f'Nº de regressores selecionados pelo AIC: {n_termos_aic}')

# =============================================================================
# 4. PLOTAGEM BIC vs AIC
# =============================================================================
plt.close('all')

fig, ax = plt.subplots(figsize=(9, 5))

eixo_x = np.arange(1, len(modelo_bic.info_values) + 1)

# ---- Plota a Curva AIC ----
ax.plot(
    eixo_x, modelo_aic.info_values, color='tab:orange', linewidth=2, label='AIC'
)
idx_aic = n_termos_aic - 1
ax.plot(
    eixo_x[idx_aic],
    modelo_aic.info_values[idx_aic],
    'ro',
    markersize=7,
)

# Seta apontando para o ponto final do AIC
ax.annotate(
    f'AIC\n({n_termos_aic} termos)',
    xy=(eixo_x[idx_aic], modelo_aic.info_values[idx_aic]),
    xytext=(eixo_x[idx_aic] - 6, modelo_aic.info_values[idx_aic] - 250),
    arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6),
    fontsize=10,
    ha='center',
)

# ---- Plota a Curva BIC ----
ax.plot(
    eixo_x, modelo_bic.info_values, color='tab:blue', linewidth=2, label='BIC'
)
idx_bic = n_termos_bic - 1
ax.plot(
    eixo_x[idx_bic],
    modelo_bic.info_values[idx_bic],
    'ro',
    markersize=7,
)

# Seta apontando para os 16 termos reais do BIC
ax.annotate(
    f'BIC\n({n_termos_bic} termos)',
    xy=(eixo_x[idx_bic], modelo_bic.info_values[idx_bic]),
    xytext=(eixo_x[idx_bic] + 8, modelo_bic.info_values[idx_bic] + 250),
    arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6),
    fontsize=10,
    ha='center',
)

# Configurações do Gráfico
ax.set_title('BIC vs AIC', fontsize=12, fontweight='bold')
ax.set_xlabel('Número de Regressores', fontsize=11)
ax.set_ylabel('Valor do Critério de Informação', fontsize=11)
ax.tick_params(axis='both', labelsize=10)
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(fontsize=10, loc='upper right')

plt.tight_layout()

# =============================================================================
# 5. SALVAMENTO DOS RESULTADOS
# =============================================================================
nome_grafico = '09_BIC_vs_AIC.pdf'
caminho_grafico = os.path.join(dir_graficos, nome_grafico)
plt.savefig(caminho_grafico, format='pdf', bbox_inches='tight')

plt.show()