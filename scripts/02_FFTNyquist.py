# =============================================================================
# 02 - FFT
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
    tempo = np.loadtxt(arquivo_tempo)
    saida = np.loadtxt(arquivo_saida)
    print("\n\nDADOS CARREGADOS FFT \n\n")
except FileNotFoundError:
    print("\n\nDADOS NÃO ENCONTRADOS \n\n")
    raise

# =============================================================================
# 3. APLICAÇÃO DA FFT
# =============================================================================

#Cria um vetor com a diferença de tempo entre cada amostra consecutiva (t_k - t_{k-1}).
#O np.mean() calcula a média de todos esses intervalos.
Ts_bruto = np.mean(np.diff(tempo))

#Define a Frequência de Amostragem em Hertz (Hz)
fs_bruto = 1.0 / Ts_bruto

#Armazena o número total de amostras do sinal no escalar N.
N = len(saida)

# Remove o nível DC (média)
saida_sem_dc = saida - np.mean(saida)

# Aplicação FTT
yf = np.fft.fft(saida_sem_dc)

#Descarta parte negativa.
xf = np.fft.fftfreq(N, Ts_bruto)[:N//2]


# Eixo Y. Usa a primeira metade do vetor complexo yf.
amplitude = 2.0 / N * np.abs(yf[0:N//2])
pico_amplitude = np.max(amplitude)

# Limiar de 5%
limiar_ruido = 0.05 * pico_amplitude

# Achar o ponto onde a amplitude é maior que o limiar de ruido
indices_relevantes = np.where(amplitude > limiar_ruido)[0]

# ÚLTIMA frequência do vetor antes do que considerei ruído
f_max = xf[indices_relevantes[-1]]

# Critério 10x
fs_ideal = 10 * f_max
Ts_ideal = 1.0 / fs_ideal

print("     Análise de Frequência (FFT)     ")
print(f"FREQUÊNCIA DE AMOSTRAGEM   : {fs_bruto:.2f} Hz")
print(f"TEMPO DE AMOSTRAGEM  : {Ts_bruto:.4f} s")
print("-" * 40)
print("     Critério de Amostragem (Nyquist)     ")
print(f"FREQUÊNCIA MÁXIMA (f_max)  : {f_max:.4f} Hz")
print(f"FREQUÊNCIA SUGERIDA (fs)   : {fs_ideal:.4f} Hz")
print(f"TEMPO DE AMOSTRAGEM (Ts)   : {Ts_ideal:.4f} s")


# =============================================================================
# 4. PLOTAGEM DO ESPECTRO DE FREQUÊNCIAS
# =============================================================================
plt.close('all') 

fig, ax = plt.subplots(figsize=(8, 4))

ax.plot(xf, amplitude, color='purple', linewidth=1.5, label='Espectro de Amplitude')

# Linha do limiar de "zero/ruído"
ax.axhline(y=limiar_ruido, color='gray', linestyle=':', label='Limiar de Ruído (5%)')

# Linha na f_max encontrada pelo código
ax.axvline(x=f_max, color='red', linestyle='--', linewidth=2, label=f'$f_{{max}}$ = {f_max:.2f} Hz')

ax.set_title('Análise no Domínio da Frequência', fontsize=12)
ax.set_xlabel('Frequência (Hz)', fontsize=10)
ax.set_ylabel('Amplitude', fontsize=10)

ax.set_xlim(0, max(2.5, f_max * 1.5)) # Ajusta limite do Eixo X dinamicamente
ax.tick_params(axis='both', labelsize=9)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=9, loc='upper right')

plt.tight_layout()

# =============================================================================
# 5. SALVAMENTO
# =============================================================================
nome_grafico = "02_FFTNyquist.pdf"
caminho_grafico = os.path.join(dir_graficos, nome_grafico)
plt.savefig(caminho_grafico, format='pdf', bbox_inches='tight')
#print("GRÁFICO SALVO")

plt.show()

# Salva o texto
nome_texto = "02_FFTNyquist.txt"
caminho_texto = os.path.join(dir_textos, nome_texto)

with open(caminho_texto, 'w', encoding='utf-8') as f:
    f.write("=========================================\n")
    f.write("      RESULTADOS DO ENSAIO FFT Nyquist      \n")
    f.write("=========================================\n\n")
    f.write("     Análise de Frequência (FFT)     \n")
    f.write(f"FREQUÊNCIA DE AMOSTRAGEM   : {fs_bruto:.2f} Hz\n")
    f.write(f"TEMPO DE AMOSTRAGEM  : {Ts_bruto:.4f} s\n")
    f.write("-" * 40)
    f.write("\n     Critério de Amostragem (Nyquist)     \n")
    f.write(f"FREQUÊNCIA MÁXIMA (f_max)  : {f_max:.4f} Hz\n")
    f.write(f"FREQUÊNCIA SUGERIDA (fs)   : {fs_ideal:.4f} Hz\n")
    f.write(f"TEMPO DE AMOSTRAGEM (Ts)   : {Ts_ideal:.4f} s")


#print("ARQUIVO DE TEXTO SALVO")