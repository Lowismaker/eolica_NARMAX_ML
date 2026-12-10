# =============================================================================
# 06c - Grid Search NARMAX Mestre (Treinamento, Exportação e Gráficos Analíticos)
# =============================================================================

import os
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sysidentpy.model_structure_selection import FROLS
from sysidentpy.basis_function import Polynomial
from sysidentpy.parameter_estimation.estimators import LeastSquares

# =============================================================================
# CONFIGURAÇÕES DE ESTÉTICA PARA LATEX (SBA / IEEE)
# =============================================================================
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['font.family'] = 'serif'
plt.rcParams['legend.frameon'] = True   
sns.set_theme(style="whitegrid", rc={"font.family": "serif"})

largura_cm = 16
altura_cm = 8
figsize_padrao = (largura_cm / 2.54, altura_cm / 2.54)

# =============================================================================
# 1. DIRETÓRIOS E CARREGAMENTO
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
dir_dados = BASE_DIR / 'data' / 'raw'
dir_textos = BASE_DIR / 'results' / 'tables'
dir_graficos = BASE_DIR / 'results' / 'figures'
dir_textos.mkdir(parents=True, exist_ok=True)
dir_graficos.mkdir(parents=True, exist_ok=True)

arquivo_entrada = os.path.join(dir_dados, "PRBSinput.dat")
arquivo_saida = os.path.join(dir_dados, "PRBSoutput.dat")

try:
    u = np.loadtxt(arquivo_entrada).reshape(-1, 1)
    y = np.loadtxt(arquivo_saida).reshape(-1, 1)
except FileNotFoundError:
    print("\nERRO: ARQUIVOS PRBS NÃO ENCONTRADOS \n")
    raise

# =============================================================================
# 2. DEFINIÇÃO DA GRADE DE PARÂMETROS
# =============================================================================
splits = [0.55, 0.60, 0.65, 0.70, 0.75]
decimacoes = [3]
graus = [2, 3]
lags_lista = [3]
unbiased_opcoes = [False, True]

resultados = []

# Cálculo automático do total de iterações
total_iteracoes = len(splits) * len(decimacoes) * len(graus) * len(lags_lista) * len(unbiased_opcoes)
iteracao_atual = 1

print("Iniciando varredura........\n")

# =============================================================================
# 3. LOOP DE TREINAMENTO E VALIDAÇÃO
# =============================================================================
for split, D, grau, lag, unb in itertools.product(splits, decimacoes, graus, lags_lista, unbiased_opcoes):
    
    # Decimação
    u_dec = u[::D]
    y_dec = y[::D]
    
    # Split
    corte = int(len(y_dec) * split)
    u_treino, y_treino = u_dec[:corte], y_dec[:corte]
    u_valida, y_valida = u_dec[corte:], y_dec[corte:]
    
    # Estruturação
    funcao_base = Polynomial(degree=grau)
    estimador_ls = LeastSquares(unbiased=unb)
    
    modelo = FROLS(
        order_selection=True,
        n_info_values=50,
        ylag=lag,
        xlag=lag,
        info_criteria='bic',
        estimator=estimador_ls,
        basis_function=funcao_base,
        model_type='NARMAX'
    )
    
    # Treinamento e Predição
    try:
        modelo.fit(X=u_treino, y=y_treino)
        y_predito = modelo.predict(X=u_valida, y=y_valida)
        
        ss_res = np.sum((y_valida - y_predito) ** 2)
        ss_tot = np.sum((y_valida - np.mean(y_valida)) ** 2)
        r2_val = 1 - (ss_res / ss_tot)
    except Exception:
        r2_val = np.nan
        
    resultados.append({
        "Split": f"{int(split*100)}/{(100-int(split*100))}",
        "Decimacao": D,
        "Grau": grau,
        "Lags": lag,
        "ELS": unb,
        "R2": round(r2_val, 4) if not np.isnan(r2_val) else "Divergiu"
    })
    
    # Print atualizado com o contador
    print(f"[{iteracao_atual}/{total_iteracoes}] Testado: Split {int(split*100)}%, D={D}, Grau={grau}, Lags={lag}, ELS={unb} | R² = {r2_val:.4f}")
    
    # Incrementa o contador para o próximo ciclo
    iteracao_atual += 1
# =============================================================================
# 4. EXPORTAÇÃO PARA EXCEL
# =============================================================================
df = pd.DataFrame(resultados)
caminho_planilha = os.path.join(dir_textos, 'GridSearch_Resultados_ELS.xlsx')

try:
    df.to_excel(caminho_planilha, index=False)
    print(f"\nPlanilha Excel gerada com sucesso em: {caminho_planilha}")
except ImportError:
    caminho_csv = os.path.join(dir_textos, 'GridSearch_Resultados_ELS.csv')
    df.to_csv(caminho_csv, index=False, sep=';', decimal=',')
    print(f"\nPlanilha CSV gerada com sucesso em: {caminho_csv}")

# =============================================================================
# 5. PLOTAGEM GRAFICO
# =============================================================================
print("\nGerando gráficos analíticos...")

# Preparação da base de dados para os gráficos
df['R2_Num'] = pd.to_numeric(df['R2'].replace('Divergiu', np.nan))
df['Status'] = np.where(df['R2_Num'].isna(), 'Divergente (NaN)', 'Convergente (Estável)')


# --- Mapa de Calor (Busca pelo Ótimo Global) ---
df_calor = df[(df['Grau'] == 2) & (df['ELS'] == False)].copy()
df_calor['D_Lag'] = 'D=' + df_calor['Decimacao'].astype(str) + ' | Lag=' + df_calor['Lags'].astype(str)
matriz_calor = df_calor.pivot(index='Split', columns='D_Lag', values='R2_Num')

plt.figure(figsize=(18/2.54, 8/2.54))
sns.heatmap(matriz_calor, annot=True, fmt=".2f", cmap="YlGnBu", cbar_kws={'label': '$R^2$'}, 
            linewidths=0.5, linecolor='gray', annot_kws={"size": 9})
plt.title('Ótimo Global', fontsize=11)
plt.xlabel('Decimação e Lags', fontsize=10)
plt.ylabel('Split de Dados', fontsize=10)
plt.tick_params(axis='both', labelsize=9)
plt.tight_layout()
plt.savefig(os.path.join(dir_graficos, '06c_Fig4_Heatmap_Otimo.pdf'), format='pdf', bbox_inches='tight')

print("Processo concluído!!!!!!!")