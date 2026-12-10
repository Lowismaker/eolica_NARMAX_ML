# Identificação Não Linear de um Emulador Eólico Através de Estruturas NARMAX e Técnicas de Machine Learning

Repositório público com os dados experimentais, rotinas computacionais, resultados reproduzidos e texto final da dissertação de mestrado desenvolvida no Programa de Pós-Graduação em Engenharia Elétrica (**PPGEL — UFSJ / CEFET-MG**).

- **Autor:** Luiz Carlos de Oliveira Neto
- **Orientador:** Prof. Dr. Eduardo Moreira Vicente (UFSJ)
- **Coorientador:** Prof. Dr. Samir Angelo Milani Martins (UFSJ)
- **Dissertação completa (PDF):** [`docs/dissertacao_mestrado.pdf`](docs/dissertacao_mestrado.pdf)

---

## Resumo da Pesquisa

Este trabalho investiga a identificação empírica da dinâmica não linear de uma bancada emuladora eólica (grupo motor-gerador operando com microinversor *on-grid*), comparando duas abordagens de modelagem em validação cega (**Simulação Livre / *Free-Run***):

1. **Identificação de Sistemas Clássica (NARMAX Polinomial):** seleção de estrutura via algoritmo **FROLS** (*Forward Regression Orthogonal Least Squares*) com critério **BIC** (*Bayesian Information Criterion*) na biblioteca **SysIdentPy**.
2. **Aprendizado de Máquina Regularizado (Scikit-Learn):** regressões **Lasso ($L_1$)**, **Ridge ($L_2$)** e **ElasticNet ($L_1 + L_2$)** aplicadas sobre expansão polinomial de atrasos temporais, utilizando o estimador Lasso como filtro de seleção de atributos.

Os experimentos utilizaram excitação por sinal **PRBS** (*Pseudo-Random Binary Sequence*) projetado a partir da análise espectral (FFT/Nyquist) e da constante de tempo da planta obtida em ensaio ao degrau.

---

## Estrutura do Repositório

```text
eolica_NARMAX_ML/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── docs/
│   └── dissertacao_mestrado.pdf          # Texto final da dissertação
├── data/
│   └── raw/                              # 8 arquivos experimentais (.dat)
│       ├── freqMaxtime.dat               # Vetor de tempo do ensaio preliminar (FFT)
│       ├── freqMaxoutput.dat             # Tensão de saída do ensaio preliminar (V)
│       ├── degrauTime.dat                # Vetor de tempo do ensaio ao degrau (s)
│       ├── degrauInput.dat               # Sinal de entrada ao degrau (V)
│       ├── degrauOutput.dat              # Tensão de saída ao degrau (V)
│       ├── PRBStime.dat                  # Vetor de tempo do ensaio PRBS (s)
│       ├── PRBSinput.dat                 # Sinal de entrada PRBS (V)
│       └── PRBSoutput.dat                # Tensão de saída sob excitação PRBS (V)
├── scripts/
│   ├── 01_DadosEnsaioPreliminar.py       # Inspeção dos dados do ensaio preliminar
│   ├── 02_FFTNyquist.py                  # Análise espectral (FFT) e taxa de amostragem
│   ├── 03_PlotaDegrau.py                 # Resposta ao degrau, ganho K, tau e t_s
│   ├── 04_ParamPRBS.py                   # Cálculo preliminar de defasagens (lags)
│   ├── 05_PlotPRBS.py                    # Visualização do ensaio PRBS (modelagem/validação)
│   ├── 06a_NARMAX.py                     # Identificação NARMAX (FROLS + BIC) e simulação livre
│   ├── 06b_AUTOCORRELACAO.py             # FAC linear e quadrática (fator de decimação D)
│   ├── 06c_NARMAX_BICxAIC.py             # Comparação dos critérios BIC vs. AIC
│   ├── 06d_NARMAX_GridSearch.py          # Varredura de hiperparâmetros (Grid Search)
│   └── 07_Lasso_Ridge_Elasticnet.py      # Regressão regularizada (Lasso, Ridge, ElasticNet)
└── results/
    ├── figures/                          # Gráficos vetoriais (.pdf) gerados pelos scripts
    └── tables/                           # Relatórios numéricos (.txt) e tabela de Grid Search (.csv)
```

---

## Descrição dos Dados (`data/raw/`)

Todos os arquivos `.dat` estão em formato texto simples (uma amostra numérica por linha, separador decimal ponto `.`), adquiridos via placa **NI-DAQ** com a biblioteca **PYDAQ**:

| Ensaio | Arquivos | Amostras | Grandeza |
|---|---|---:|---|
| Preliminar (FFT) | `freqMaxtime.dat`, `freqMaxoutput.dat` | 151 | Tempo (s) e tensão de saída (V) |
| Degrau | `degrauTime.dat`, `degrauInput.dat`, `degrauOutput.dat` | 301 | Tempo (s), entrada (V) e saída (V) |
| PRBS | `PRBStime.dat`, `PRBSinput.dat`, `PRBSoutput.dat` | 1001 | Tempo (s), entrada PRBS (V) e saída (V) |

---

## Como Reproduzir os Resultados

### 1. Requisitos

- **Python 3.10** (validado em Python `3.10.20`)

### 2. Instalação das dependências

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Execução dos scripts

Todos os scripts resolvem seus caminhos automaticamente em relação à raiz do repositório e podem ser executados a partir de qualquer diretório:

```bash
python scripts/01_DadosEnsaioPreliminar.py
python scripts/02_FFTNyquist.py
python scripts/03_PlotaDegrau.py
python scripts/04_ParamPRBS.py
python scripts/05_PlotPRBS.py
python scripts/06b_AUTOCORRELACAO.py
python scripts/06a_NARMAX.py
python scripts/06c_NARMAX_BICxAIC.py
python scripts/06d_NARMAX_GridSearch.py
python scripts/07_Lasso_Ridge_Elasticnet.py
```

> **Dica:** Para execução sem abrir janelas gráficas (modo *headless*), defina a variável de ambiente `MPLBACKEND=Agg` antes de rodar os scripts. Os gráficos e relatórios serão salvos automaticamente em `results/figures/` e `results/tables/`.

---

## Principais Resultados (Validação em Simulação Livre)

Resultados obtidos no conjunto de validação (decimação $D = 3$, divisão 50% treinamento / 50% validação, grau polinomial 3, atrasos `lags = 3`):

| Abordagem | Algoritmo | Nº de Termos | RMSE (V) | $R^2$ | MAPE (%) |
|---|---|---:|---:|---:|---:|
| **Identificação de Sistemas** | **NARX Polinomial (SysIdentPy — FROLS/BIC)** | **8** | **0,4060** | **0,8897** | **12,25** |
| Machine Learning | ElasticNet (após filtro Lasso) | 27 | 0,4024 | 0,8917 | 11,35 |
| Machine Learning | Lasso Puro (filtro $L_1$) | 27 | 0,4089 | 0,8881 | 10,85 |
| Machine Learning | Ridge (após filtro Lasso) | 27 | 0,5786 | 0,7761 | 16,14 |

O modelo polinomial NARX identificado via FROLS/BIC atingiu desempenho estatisticamente comparável ao melhor modelo de *Machine Learning* (ElasticNet), porém com uma estrutura muito mais enxuta (**8 termos** vs. **27 termos**), favorecendo a interpretabilidade matemática e o embarque em controladores.

---

## Como Citar

```bibtex
@mastersthesis{oliveira_neto_2026_narmax_eolica,
  author  = {Luiz Carlos de Oliveira Neto},
  title   = {Identifica{\c{c}}{\~a}o N{\~a}o Linear de um Emulador E{\'o}lico Atrav{\'e}s de Estruturas NARMAX e T{\'e}cnicas de Machine Learning},
  school  = {Universidade Federal de S{\~a}o Jo{\~a}o del-Rei / Centro Federal de Educa{\c{c}}{\~a}o Tecnol{\'o}gica de Minas Gerais (PPGEL)},
  year    = {2026},
  address = {S{\~a}o Jo{\~a}o del-Rei, MG, Brasil}
}
```

---

## Licença

Este projeto é disponibilizado sob a licença **MIT**. Consulte o arquivo [`LICENSE`](LICENSE) para mais detalhes.
