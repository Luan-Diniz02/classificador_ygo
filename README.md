# 🃏 Classificador de Cartas de Yu-Gi-Oh! com CNN

Projeto desenvolvido para a disciplina de **Aprendizado de Máquina** (8º período de Engenharia/Ciência da Computação), com o objetivo de treinar e avaliar uma **Rede Neural Convolucional (CNN)** em TensorFlow/Keras para classificar cartas do jogo Yu-Gi-Oh! em suas categorias fundamentais:

- 🟢 **Spell Card** (Cartas Mágicas)
- 🟣 **Trap Card** (Cartas Armadilha)
- 🟠 **Monster Card** (Monstros: Normais, Efeito, Fusão, etc.)

---

## 📌 Sumário
- [Visão Geral](#-visão-geral)
- [Diferencial: Análise em Duas Etapas](#-diferencial-análise-em-duas-etapas)
- [Arquitetura da Rede Neural](#-arquitetura-da-rede-neural)
- [Estrutura do Repositório](#-estrutura-do-repositório)
- [Pré-requisitos e Instalação](#-pré-requisitos-e-instalação)
- [Como Executar](#-como-executar)
  - [1. Organização dos Dados e Treinamento](#1-organização-dos-dados-e-treinamento)
  - [2. Avaliação de Desempenho](#2-avaliação-de-desempenho)
  - [3. Classificação Interativa](#3-classificação-interativa)
- [Resultados e Métricas](#-resultados-e-métricas)
- [Tecnologias Utilizadas](#-tecnologias-utilizadas)

---

## 📖 Visão Geral

O jogo de cartas colecionáveis Yu-Gi-Oh! possui uma rica variedade visual. Embora as cartas sigam padrões de cores em suas bordas externas (molduras), surgem ambiguidades que desafiam classificadores ingênuos. Este projeto combina:
1. **Engenharia de Recursos / Visão Computacional Prévia**: Pré-processamento heurístico para rotulação e segregação das classes a partir de imagens brutas.
2. **Deep Learning (CNN)**: Classificador baseado em redes neurais convolucionais com camadas de regularização e *Data Augmentation* para generalização robusta.

---

## 🔬 Diferencial: Análise em Duas Etapas

Um dos desafios clássicos do dataset de Yu-Gi-Oh! reside na diferenciação entre:
- **Monstros de Fusão** (borda roxa/violeta)
- **Cartas de Armadilha** (borda magenta/roxa)

Para solucionar essa sobreposição no espaço de cores RGB, o pipeline implementa uma análise de duas fases em `get_card_type_from_color`:

1. **Amostragem da Borda Esquerda**:
   - Detecta o verde predominante ($G > R$ e $G > B$) para identificar **Spell Cards**.
   - Identifica tons violeta/magenta ($R > G$ e $B > G$).
2. **Detecção de Estrelas de Nível/Rank**:
   - Se a carta estiver na faixa de roxo/magenta, é feita uma amostragem na região superior (`level_bar_sample`), onde são renderizadas as estrelas douradas/alaranjadas de nível dos monstros.
   - Presença de pixels com assinatura de estrela $\to$ **Monster Card (Fusão)**.
   - Ausência de estrelas $\to$ **Trap Card**.

---

## 🧠 Arquitetura da Rede Neural

O modelo convolucional foi projetado em **TensorFlow / Keras** com o seguinte fluxo:

1. **Camada de Data Augmentation**:
   - `RandomFlip("horizontal")`
   - `RandomRotation(0.1)`
   - `RandomZoom(0.1)`
2. **Pré-processamento**:
   - `Rescaling(1./255)` (normalização para $[0, 1]$ com entrada $128 \times 128 \times 3$)
3. **Blocos Convolucionais**:
   - Bloco 1: `Conv2D(32, 3x3, ReLU, padding='same')` + `MaxPooling2D(2x2)`
   - Bloco 2: `Conv2D(64, 3x3, ReLU, padding='same')` + `MaxPooling2D(2x2)`
   - Bloco 3: `Conv2D(128, 3x3, ReLU, padding='same')` + `MaxPooling2D(2x2)`
4. **Classificador Denso**:
   - `Flatten()`
   - `Dense(128, activation='relu')`
   - `Dense(num_classes=3, activation='softmax')`
5. **Otimizador & Perda**:
   - Otimizador: `Adam`
   - Função de Custo: `Sparse Categorical Crossentropy`

---

## 📂 Estrutura do Repositório

```plaintext
.
├── cartas para teste/               # Amostras avulsas de cartas para inferência rápida
│   ├── desirae.jpg
│   ├── engraver.jpg
│   ├── lacrima.jpg
│   ├── paradise.jpg
│   ├── rextremende.jpg
│   ├── sanct.jpg
│   └── tract.jpg
├── classificador_ygo.py             # Script principal (organização, treino, avaliação, predição)
├── modelo_ygo_cnn_tf.keras          # Modelo treinado salvo em formato Keras nativo
├── resultados_treinamento_cnn.png   # Gráficos de Acurácia e Curva de Erro (Loss)
├── requirements.txt                 # Dependências do projeto
├── .gitignore                       # Filtros de arquivos pesados, caches e datasets
└── README.md                        # Documentação do projeto
```

> **Nota:** A pasta `yugioh_organized_by_color/` (~5.4 GB contendo o dataset completo organizado) é gerada automaticamente pelo script na primeira execução a partir da pasta fonte de imagens brutas e é ignorada pelo Git.

---

## 🛠️ Pré-requisitos e Instalação

Recomenda-se a utilização de um ambiente virtual Python (versão 3.9 a 3.11):

```powershell
# Criação do ambiente virtual
python -m venv .venv

# Ativação no Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Instalação das dependências
pip install -r requirements.txt
```

---

## 🚀 Como Executar

Execute o script unificado com:

```powershell
python classificador_ygo.py
```

### 1. Organização dos Dados e Treinamento
- Caso a pasta `yugioh_organized_by_color/` não exista, o script processará o diretório bruto definido em `LOCAL_IMAGES_SOURCE_PATH` e separará as imagens em subpastas por classe.
- Se o arquivo `modelo_ygo_cnn_tf.keras` não estiver presente, o treinamento de 10 épocas será disparado e o modelo será salvo automaticamente.

### 2. Avaliação de Desempenho
- Se o modelo já estiver treinado, o script carrega os pesos salvos e calcula a acurácia, taxa de erro e perda no conjunto de validação (20% dos dados).

### 3. Classificação Interativa
Ao final do carregamento ou treino, um loop interativo no terminal permite testar imagens individuais:

```text
Digite o caminho para a imagem da carta (ou 'sair' para terminar): cartas para teste/engraver.jpg
```
O sistema exibirá a carta com o rótulo predito e a respectiva porcentagem de confiança da predição.

---

## 📊 Resultados e Métricas

Durante o treinamento, o modelo gera o gráfico comparativo entre o conjunto de treinamento e o conjunto de validação:

![Resultados do Treinamento](resultados_treinamento_cnn.png)

- **Acurácia**: Avaliação de precisão de acerto entre treino e validação ao longo das épocas.
- **Convergência**: Estabilidade do decaimento da função de perda (Loss) minimizando o sobreajuste (*overfitting*) graças às camadas de *Data Augmentation*.

---

## 💻 Tecnologias Utilizadas

- **Python 3**
- **TensorFlow / Keras**: Construção, treinamento e inferência da CNN.
- **Pillow (PIL)**: Amostragem e manipulação preliminar de pixels para heurística de cor.
- **NumPy**: Operações matriciais e cálculos de canais de cores.
- **Matplotlib**: Geração dos gráficos de métricas e visualização das predições.
- **tqdm**: Barra de progresso para tarefas intensivas de I/O de imagens.

---

## 👨‍💻 Autor

- **Luan Diniz**
- Projeto acadêmico para o 8º Período de Engenharia / Aprendizado de Máquina.
