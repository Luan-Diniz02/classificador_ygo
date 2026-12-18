# Classificador de Cartas de Yu-Gi-Oh!

Classificador de imagens baseado em Rede Neural Convolucional (CNN) que identifica automaticamente cartas de Yu-Gi-Oh! em três categorias: **Monster Card**, **Spell Card** e **Trap Card**. Desenvolvido para a disciplina de Aprendizado de Máquina, automatiza tanto a rotulação inicial de imagens brutas quanto o treinamento e a inferência interativa.

## Funcionalidades

- **Organização automática de dataset**: classifica e separa imagens brutas de cartas por categoria antes do treinamento.
- **Treinamento e reutilização de modelo**: treina a CNN automaticamente quando não há pesos salvos ou carrega o modelo pré-treinado (`modelo_ygo_cnn_tf.keras`) para avaliação direta.
- **Avaliação de desempenho**: calcula acurácia, taxa de erro e *loss* no conjunto de validação e gera gráficos comparativos de treino e validação.
- **Inferência interativa via terminal**: recebe o caminho de uma imagem e exibe a carta com a classe prevista e o nível de confiança.

## Resultados

![Resultados do Treinamento](resultados_treinamento_cnn.png)

## Arquitetura e Destaques Técnicos

**Stack principal:** Python, TensorFlow/Keras (CNN e pipeline de dados), Pillow e NumPy (heurística de cor), Matplotlib (métricas e visualização) e tqdm (progresso de I/O).

- **Desambiguação em duas etapas (Fusão vs. Armadilha)**: para rotular o dataset bruto sem confundir Monstros de Fusão (borda roxa) com Cartas de Armadilha (borda magenta), `get_card_type_from_color` primeiro analisa a média RGB da borda esquerda e, nos casos roxos/magenta, inspeciona a faixa superior da carta em busca de pixels dourados/alaranjados característicos das estrelas de Nível/Rank.
- **Arquitetura CNN enxuta**: entrada `128x128x3` normalizada (`1/255`), três blocos `Conv2D` (32, 64 e 128 filtros `3x3`, ReLU, `padding='same'`) intercalados com `MaxPooling2D`, seguidos de `Flatten`, `Dense(128, ReLU)` e saída `Dense(3, softmax)` com otimizador `Adam` e `sparse_categorical_crossentropy`.
- **Data Augmentation embarcado no grafo**: `RandomFlip("horizontal")`, `RandomRotation(0.1)` e `RandomZoom(0.1)` executam como camadas do próprio modelo durante o treino, reduzindo *overfitting* sem duplicar imagens em disco.
- **Pipeline de entrada otimizado**: carregamento com divisão 80/20 (treino/validação) via `tf.data` utilizando `.cache()`, `.shuffle(1000)` e `.prefetch(AUTOTUNE)` para minimizar gargalos de I/O.
- **Execução idempotente**: o script detecta automaticamente o diretório organizado (`yugioh_organized_by_color/`) e o modelo salvo (`modelo_ygo_cnn_tf.keras`), evitando reprocessamento e retreinamento desnecessários.

## Como Executar

**Pré-requisitos:** Python 3.9 a 3.11 e um diretório local com as imagens brutas das cartas.

1. Crie e ative o ambiente virtual e instale as dependências:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Em `classificador_ygo.py`, ajuste a constante `LOCAL_IMAGES_SOURCE_PATH` para o diretório local das imagens brutas.

3. Execute o pipeline:

```powershell
python classificador_ygo.py
```

4. No prompt interativo ao final da execução, informe o caminho de uma imagem (há amostras em `cartas para teste/`) ou digite `sair`:

```text
Digite o caminho para a imagem da carta (ou 'sair' para terminar): cartas para teste/engraver.jpg
```

## Autor

**Luan Diniz** — Projeto acadêmico de Aprendizado de Máquina (8º período).
