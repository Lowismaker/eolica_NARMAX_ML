# =============================================================================
# 07 - ML (Scikit-Learn): Regressão Regularizada (Lasso, Ridge, ElasticNet)
# Estratégia: Seleção de Estrutura via Lasso -> Estimação (Lasso, Ridge, E-Net)
# =============================================================================

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LassoCV, RidgeCV, ElasticNetCV
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import root_mean_squared_error, r2_score

# Configurações de estética
plt.rcParams['pdf.fonttype'] = 42       
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['font.family'] = 'serif'   
plt.rcParams['legend.frameon'] = True   

# =============================================================================
# 1. DIRETÓRIOS E CARREGAMENTO
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
dir_dados = BASE_DIR / 'data' / 'raw'
dir_figuras = BASE_DIR / 'results' / 'figures'
dir_textos = BASE_DIR / 'results' / 'tables'
dir_figuras.mkdir(parents=True, exist_ok=True)
dir_textos.mkdir(parents=True, exist_ok=True)

try:
    u = np.loadtxt(os.path.join(dir_dados, "PRBSinput.dat")).reshape(-1, 1)
    y = np.loadtxt(os.path.join(dir_dados, "PRBSoutput.dat")).reshape(-1, 1)
except FileNotFoundError:
    print("\nERRO: ARQUIVOS PRBS NÃO ENCONTRADOS \n")
    raise

# =============================================================================
# 2. PRÉ-PROCESSAMENTO: DECIMAÇÃO E SPLIT (50/50)
# =============================================================================
D = 3  # Fator de decimação definido (Reduz taxa de amostragem)
u_dec = u[::D]
y_dec = y[::D]

corte = int(len(y_dec) * 0.50)
u_treino, y_treino = u_dec[:corte], y_dec[:corte]
u_valida, y_valida = u_dec[corte:], y_dec[corte:]

# =============================================================================
# 3. VETORIZAÇÃO TEMPORAL (MATRIZ REGRESSORA PARA O SCIKIT-LEARN)
# =============================================================================
lags = 3
grau = 3

def criar_matriz_regressora(u_seq, y_seq, lags):
    n_amostras = len(y_seq)
    colunas = []
    nomes_colunas = []
    
    # Memórias de Saída y(k-1), y(k-2)...
    for i in range(1, lags + 1):
        colunas.append(y_seq[lags-i : n_amostras-i, 0])
        nomes_colunas.append(f'y(k-{i})')
        
    # Memórias de Entrada u(k-1), u(k-2)...
    for i in range(1, lags + 1):
        colunas.append(u_seq[lags-i : n_amostras-i, 0])
        nomes_colunas.append(f'u(k-{i})')
        
    X_matriz = np.column_stack(colunas)
    # Corta as primeiras amostras de 'y' que não têm passado suficiente
    y_target = y_seq[lags:, 0]
    
    return pd.DataFrame(X_matriz, columns=nomes_colunas), y_target

print(f"Montando matriz temporal com Lags={lags}...")
X_treino, y_treino_target = criar_matriz_regressora(u_treino, y_treino, lags)

# =============================================================================
# 4. CONSTRUÇÃO DOS PIPELINES (RIDGE APÓS LASSO)
# =============================================================================
# Bloco de expansão polinomial e normalização obrigatória para regularização
preprocessador = Pipeline([
    ('poly', PolynomialFeatures(degree=grau, include_bias=False)),
    ('scaler', StandardScaler())
])

# O Seletor L1 (A estratégia central da Aula do Prof. Samir)
# O Lasso aplica um "corte" implacável (threshold) nos termos polinomiais irrelevantes
seletor_lasso = SelectFromModel(
    LassoCV(cv=5, max_iter=20000, n_jobs=-1, tol=1e-3),
    threshold=1e-5
)

# Pipeline 1: Lasso Puro (Já atua como seletor natural)
pipe_lasso = Pipeline([
    ('preprocess', preprocessador),
    ('lasso', LassoCV(cv=5, max_iter=20000, n_jobs=-1))
])

# Pipeline 2: Ridge após Lasso (Encolhimento + Esparsidade)
pipe_ridge = Pipeline([
    ('preprocess', preprocessador),
    ('feature_selection', seletor_lasso),
    ('ridge', RidgeCV(cv=5))
])

# Pipeline 3: ElasticNet após Lasso
pipe_en = Pipeline([
    ('preprocess', preprocessador),
    ('feature_selection', seletor_lasso),
    ('elasticnet', ElasticNetCV(cv=5, l1_ratio=[0.1, 0.5, 0.9, 0.95], max_iter=20000, n_jobs=-1))
])

print("\nIniciando o treinamento dos pipelines (Cross-Validation em andamento)...")
pipe_lasso.fit(X_treino, y_treino_target)
pipe_ridge.fit(X_treino, y_treino_target)
pipe_en.fit(X_treino, y_treino_target)

# Verificando a ação do seletor
num_features_originais = pipe_lasso.named_steps['preprocess'].transform(X_treino[:2]).shape[1]
num_features_selecionadas = pipe_ridge.named_steps['feature_selection'].get_support().sum()
print(f"-> Expansão de Grau {grau}: Gerou {num_features_originais} termos candidatos.")
print(f"-> Seletor Lasso: Filtrou a matriz e manteve apenas {num_features_selecionadas} termos ativos!\n")

# =============================================================================
# 5. SIMULAÇÃO LIVRE (FREE-RUN)
# =============================================================================
def simular_free_run(modelo, u_val, y_hist_inicial, u_hist_inicial, lags=3):
    """
    Executa a predição Infinity-Step-Ahead: a saída projetada realimenta a matriz,
    fechando a malha cega e testando o modelo contra divergências numéricas.
    """
    buffer_y = list(y_hist_inicial)
    buffer_u = list(u_hist_inicial)
    y_pred = []
    
    for i in range(len(u_val)):
        # Pega as últimas 'lags' memórias e inverte para a ordem (k-1, k-2...)
        linha_y = buffer_y[-lags:][::-1]
        linha_u = buffer_u[-lags:][::-1]
        
        linha_k = linha_y + linha_u
        X_k = pd.DataFrame([linha_k], columns=X_treino.columns)
        
        y_hat = modelo.predict(X_k)[0]
        
        # Trava de Saturação Física (Clamping)
        # Respeita a saturação e impede 'Overflow' exponencial dos polinomiais
        y_hat_seguro = np.clip(y_hat, 0.0, 5.0) 
        
        y_pred.append(y_hat_seguro)
        
        # Atualiza o buffer
        buffer_y.append(y_hat_seguro)
        buffer_u.append(u_val[i]) # Adiciona a entrada atual para virar memória no próximo loop
        
    return np.array(y_pred)

print("Executando Simulação Livre nos conjuntos de validação...")
# Condições iniciais (As últimas amostras da base de treino)
y_hist = y_treino[-lags:, 0]
u_hist = u_treino[-lags:, 0]

y_pred_lasso = simular_free_run(pipe_lasso, u_valida, y_hist, u_hist, lags)
y_pred_ridge = simular_free_run(pipe_ridge, u_valida, y_hist, u_hist, lags)
y_pred_en = simular_free_run(pipe_en, u_valida, y_hist, u_hist, lags)

# Cortando as 'lags' iniciais se fossem usadas do próprio array de validação, 
# mas como usamos a transição exata do treino, o vetor de validação puro pode ser comparado
Y_valida_alvo = y_valida[:, 0]

# =============================================================================
# 6. CÁLCULO DE MÉTRICAS E RESULTADOS
# =============================================================================
def imprimir_metricas(nome, y_real, y_estimado):
    rmse = root_mean_squared_error(y_real, y_estimado)
    r2 = r2_score(y_real, y_estimado)
    mape = np.mean(np.abs((y_real - y_estimado) / y_real)) * 100
    print(f"[{nome:^10}] RMSE: {rmse:.4f} V | R²: {r2:7.4f} | MAPE: {mape:6.2f}%")

print("-" * 50)
print("RESULTADOS FINAIS - SIMULAÇÃO LIVRE")
print("-" * 50)
imprimir_metricas("LASSO", Y_valida_alvo, y_pred_lasso)
imprimir_metricas("RIDGE", Y_valida_alvo, y_pred_ridge)
imprimir_metricas("E-NET", Y_valida_alvo, y_pred_en)

# =============================================================================
# 7. PLOTAGEM COMPARATIVA
# =============================================================================
k = np.arange(len(Y_valida_alvo))

plt.figure(figsize=(10, 4))
plt.plot(k, Y_valida_alvo, 'k-', linewidth=1.5, label='Dados da Bancada')
plt.plot(k, y_pred_lasso, 'r--', linewidth=1.2, alpha=0.9, label='Lasso (Puro)')
plt.plot(k, y_pred_ridge, 'b-.', linewidth=1.2, alpha=0.9, label='Ridge (Após Lasso)')
plt.plot(k, y_pred_en, 'g:', linewidth=1.2, alpha=0.9, label='ElasticNet (Após Lasso)')

plt.title('Regressão Regularizada: Simulação Livre (Free-Run)', fontsize=12)
plt.xlabel('Amostras (k) - Validação', fontsize=10)
plt.ylabel('Amplitude (V)', fontsize=10)
plt.legend(fontsize=9, loc='upper left')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()


# =============================================================================
# 8. Salvamento da Imagem
# =============================================================================
# Define o nome do arquivo acompanhando a numeração do script
nome_arquivo = '07_Lasso_Ridge_Elasticnet.pdf'

# Salva a figura em PDF
plt.savefig(os.path.join(dir_figuras, nome_arquivo), format='pdf', bbox_inches='tight')

plt.show()

# =============================================================================
# 9. EXTRAÇÃO DAS EQUAÇÕES MATEMÁTICAS DOS PIPELINES
# =============================================================================

def extrair_equacao_lasso(pipeline, colunas_originais):
    """Extrai a equação do Lasso (Pipeline sem seletor explícito separado)"""
    # Acessa o gerador polinomial dentro do sub-pipeline 'preprocess'
    nomes_features = pipeline.named_steps['preprocess'].named_steps['poly'].get_feature_names_out(colunas_originais)
    coeficientes = pipeline.named_steps['lasso'].coef_
    intercepto = pipeline.named_steps['lasso'].intercept_
    
    equacao = [f"y(k) = {intercepto:.6f} (Constante)"]
    termos_ativos = 0
    
    termos = list(zip(nomes_features, coeficientes))
    termos.sort(key=lambda x: abs(x[1]), reverse=True)
    
    for nome, coef in termos:
        if abs(coef) > 1e-5:  # Filtra ruídos matemáticos e zeros
            equacao.append(f"{coef:+.6f} * [{nome}]")
            termos_ativos += 1
            
    return "\n".join(equacao), termos_ativos

def extrair_equacao_ridge_en(pipeline, nome_estimador, colunas_originais):
    """Extrai a equação do Ridge/ElasticNet cruzando com a máscara do Seletor Lasso"""
    nomes_features_todas = pipeline.named_steps['preprocess'].named_steps['poly'].get_feature_names_out(colunas_originais)
    
    # Resgata a máscara de verdadeiro/falso do seletor L1
    mascara_selecao = pipeline.named_steps['feature_selection'].get_support()
    nomes_features_filtradas = nomes_features_todas[mascara_selecao]
    
    coeficientes = pipeline.named_steps[nome_estimador].coef_
    intercepto = pipeline.named_steps[nome_estimador].intercept_
    
    equacao = [f"y(k) = {intercepto:.6f} (Constante)"]
    termos_ativos = 0
    
    termos = list(zip(nomes_features_filtradas, coeficientes))
    termos.sort(key=lambda x: abs(x[1]), reverse=True)
    
    for nome, coef in termos:
        if abs(coef) > 1e-5:
            equacao.append(f"{coef:+.6f} * [{nome}]")
            termos_ativos += 1
            
    return "\n".join(equacao), termos_ativos


print("\n" + "="*50)
print("EXTRAÇÃO DAS EQUAÇÕES MATEMÁTICAS (Z-SCORE)")
print("="*50)

# 1. Equação Lasso
eq_lasso, num_lasso = extrair_equacao_lasso(pipe_lasso, X_treino.columns)
print(f"\n---> EQUAÇÃO LASSO ({num_lasso} termos ativos):")
print(eq_lasso)

# 2. Equação Ridge (Após Seletor L1)
eq_ridge, num_ridge = extrair_equacao_ridge_en(pipe_ridge, 'ridge', X_treino.columns)
print(f"\n---> EQUAÇÃO RIDGE ({num_ridge} termos ativos):")
print(eq_ridge)

# 3. Equação ElasticNet (Após Seletor L1)
eq_en, num_en = extrair_equacao_ridge_en(pipe_en, 'elasticnet', X_treino.columns)
print(f"\n---> EQUAÇÃO ELASTICNET ({num_en} termos ativos):")
print(eq_en)

# =============================================================================
# Salvamento Automático do Relatório em Texto
# =============================================================================
caminho_txt = os.path.join(dir_textos, '07_Equacoes_ML.txt')
with open(caminho_txt, 'w', encoding='utf-8') as f:
    f.write("RELATÓRIO DE EQUAÇÕES - MACHINE LEARNING (REGRESSÃO REGULARIZADA)\n")
    f.write("Nota: Os coeficientes (Betas) referem-se aos dados normalizados via StandardScaler.\n")
    f.write("="*75 + "\n\n")
    
    f.write(f"1. LASSO PURO ({num_lasso} termos retidos):\n")
    f.write(f"{eq_lasso}\n\n")
    f.write("-" * 75 + "\n\n")
    
    f.write(f"2. RIDGE APÓS LASSO ({num_ridge} termos reestimados):\n")
    f.write(f"{eq_ridge}\n\n")
    f.write("-" * 75 + "\n\n")
    
    f.write(f"3. ELASTICNET APÓS LASSO ({num_en} termos reestimados):\n")
    f.write(f"{eq_en}\n")

print(f"\nAs equações foram salvas com sucesso no arquivo: {caminho_txt}")