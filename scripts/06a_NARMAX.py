# =============================================================================
# 06 - Identificação NARMAX Otimizada (FROLS + ELS + BIC) - SysIdentPy
# =============================================================================

import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Importa SysIdentPy
from sysidentpy.model_structure_selection import FROLS
from sysidentpy.basis_function import Polynomial
from sysidentpy.metrics import root_mean_squared_error
from sysidentpy.parameter_estimation.estimators import LeastSquares
from sysidentpy.utils.display_results import results
from sysidentpy.metrics import root_relative_squared_error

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

arquivo_entrada = os.path.join(dir_dados, "PRBSinput.dat")
arquivo_saida = os.path.join(dir_dados, "PRBSoutput.dat")

try:
    u = np.loadtxt(arquivo_entrada).reshape(-1, 1)
    y = np.loadtxt(arquivo_saida).reshape(-1, 1)
except FileNotFoundError:
    print("\nERRO: ARQUIVOS PRBS NÃO ENCONTRADOS \n")
    raise

# =============================================================================
# 2. DECIMAÇÃO E SPLIT (TREINAMENTO 55% / VALIDAÇÃO 45%)
# =============================================================================
D = 3  # Fator de decimação

# Aplica a decimação nos vetores brutos
u_decimado = u[::D]
y_decimado = y[::D]

corte = int(len(y_decimado) * 0.50)

u_treino, y_treino = u_decimado[:corte], y_decimado[:corte]
u_valida, y_valida = u_decimado[corte:], y_decimado[corte:]


# =============================================================================
# 3. PROJETO DO MODELO
# =============================================================================

# grau de nao linearidade
funcao_base = Polynomial(degree=3)

# Estimador ELS (Mínimos Quadrados Estendidos)
estimador_els = LeastSquares(unbiased=False)

# Estruturação do Algoritmo FROLS
modelo = FROLS(
    order_selection=True,
    n_info_values=50,
    ylag=3,
    xlag=3,
    info_criteria='bic',
    estimator=estimador_els,
    basis_function=funcao_base,
    model_type='NARMAX'
)

# Treinamento
modelo.fit(X=u_treino, y=y_treino)

# Número de termos ideais
n_termos_escolhidos = len(modelo.final_model)
print(f"Nº de regressores BIC: {n_termos_escolhidos}")

# =============================================================================
# 4. SIMULAÇÃO LIVRE E MÉTRICAS
# =============================================================================

# Simulação Livre no SysIdentPy
y_predito = modelo.predict(X=u_valida, y=y_valida)

# RMSE e RRSE (Nativos do SysIdentPy)
rmse_val = root_mean_squared_error(y_valida, y_predito)
rrse_val = root_relative_squared_error(y_valida, y_predito)

# MAPE (Mean Absolute Percentage Error) - Via Numpy
mape_val = np.mean(np.abs((y_valida - y_predito) / y_valida)) * 100

# SMAPE (Symmetric Mean Absolute Percentage Error) - Via Numpy
numerador = np.abs(y_predito - y_valida)
denominador = (np.abs(y_valida) + np.abs(y_predito)) / 2.0
smape_val = np.mean(numerador / denominador) * 100

# R² (Coeficiente de Determinação) - Via Numpy
ss_res = np.sum((y_valida - y_predito) ** 2)
ss_tot = np.sum((y_valida - np.mean(y_valida)) ** 2)
r2_val = 1 - (ss_res / ss_tot)

print(f"R²    : {r2_val:.4f}")
print(f"RMSE  : {rmse_val:.4f} V")
print(f"RRSE  : {rrse_val:.4f}")
print(f"MAPE  : {mape_val:.4f} %")
print(f"SMAPE : {smape_val:.4f} %")

# =============================================================================
# 5. PLOT
# =============================================================================
plt.close('all') 

fig, ax = plt.subplots(figsize=(10, 4))

k_valida = np.arange(len(y_valida))

ax.plot(k_valida, y_valida, color='black', linewidth=1.5, label='Dados coletados')
ax.plot(k_valida, y_predito, color='red', linestyle='--', linewidth=1.5, label='Modelo NARMAX')

ax.set_title('Validação do Modelo NARMAX', fontsize=12)
ax.set_xlabel('Amostras (k) - Conjunto de Validação', fontsize=10)
ax.set_ylabel('Amplitude (V)', fontsize=10)
ax.tick_params(axis='both', labelsize=9)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=9, loc='upper right')

plt.tight_layout()

# =============================================================================
# 6. SALVAMENTO DOS RESULTADOS
# =============================================================================
nome_grafico = "06_NARMAX.pdf"
caminho_grafico = os.path.join(dir_graficos, nome_grafico)
plt.savefig(caminho_grafico, format='pdf', bbox_inches='tight')

# Salva a Equação e os Regressores
nome_texto = "06_NARMAX.txt"
caminho_texto = os.path.join(dir_textos, nome_texto)

with open(caminho_texto, 'w', encoding='utf-8') as f:
    f.write("=========================================\n")
    f.write("   MODELO NARMAX   \n")
    f.write("=========================================\n\n")
    f.write(f"R2 : {r2_val:.4f}\n")
    f.write(f"RMSE  : {rmse_val:.4f} V\n")
    f.write(f"RRSE  : {rrse_val:.4f}\n")
    f.write(f"MAPE  : {mape_val:.4f} %\n")
    f.write(f"SMAPE : {smape_val:.4f} %\n\n")
    f.write("-" * 41 + "\n")
    f.write(f"Total de Termos Selecionados: {n_termos_escolhidos} (via Critério BIC)\n\n")
    
    # Extrai a lista de resultados formatada pelo SysIdentPy
    tabela_resultados = results(
        modelo.final_model, 
        modelo.theta, 
        modelo.err, 
        n_termos_escolhidos
    )
    
    # Este 'for' TEM que estar recuado dentro do 'with open'
    for linha in tabela_resultados:
        f.write(f"{linha}\n")
