# -*- coding: utf-8 -*-
"""
Este script treina uma Rede Neural Convolucional (CNN) para classificar
imagens de cartas de Yu-Gi-Oh!.

Versão Aprimorada 3.0:
- Implementa uma análise em duas etapas para diferenciar Monstros de Fusão
  (roxos) de Cartas de Armadilha (roxas), verificando a presença de
  estrelas de Nível/Rank na imagem.
- Mantém o Data Augmentation para robustez do modelo.
"""

# --- BIBLIOTECAS ---
import os
import shutil
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import glob
from PIL import Image
import numpy as np
from tqdm import tqdm

# --- CONSTANTES DE CONFIGURAÇÃO ---
LOCAL_IMAGES_SOURCE_PATH = r"C:\Users\Luan Diniz\Downloads\archive\Yugi_images"
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

# --- CORREÇÃO: Criar um caminho absoluto para o modelo ---
# Pega o diretório onde o script está sendo executado
script_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(script_dir, "modelo_ygo_cnn_tf.keras")


# --- FUNÇÃO DE ANÁLISE DE COR (LÓGICA FINAL) ---
def get_card_type_from_color(image_path):
    """Analisa a cor da moldura e a presença de estrelas de nível para determinar o tipo da carta."""
    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize((100, 146))
        
        # Amostra da borda esquerda
        border_sample = img.crop((5, 25, 15, 120))
        avg_color = np.mean(np.array(border_sample), axis=(0, 1))
        r, g, b = avg_color

        # Para Magias (Spell), o verde (g) deve ser o canal dominante.
        if g > r and g > b and g > 90:
            return 'Spell Card'
            
        # Se a cor for roxa/magenta, precisamos verificar se há estrelas de nível.
        if r > g and b > g and (r + b) > (g * 2.5):
            # Amostra da região onde as estrelas de nível/rank aparecem
            level_bar_sample = img.crop((20, 20, 80, 30))
            level_bar_pixels = np.array(level_bar_sample)
            
            # Define a cor laranja/amarela das estrelas
            is_star_color = (level_bar_pixels[:, :, 0] > 180) & \
                            (level_bar_pixels[:, :, 1] > 100) & \
                            (level_bar_pixels[:, :, 1] < 200) & \
                            (level_bar_pixels[:, :, 2] < 80)
            
            # Conta quantos pixels correspondem à cor da estrela
            star_pixel_count = np.sum(is_star_color)
            
            # Se houver um número mínimo de pixels de estrela, é um Monstro de Fusão.
            if star_pixel_count > 10:
                return 'Monster Card'
            else:
                # Se não houver estrelas, é uma Carta de Armadilha.
                return 'Trap Card'

        # Se não for Magia ou roxo, assume-se que é um Monstro (Normal, Efeito, etc.).
        return 'Monster Card'
        
    except Exception:
        return None

# --- FUNÇÃO PARA ORGANIZAR IMAGENS POR COR ---
def organize_images_by_color(source_images_path, organized_dir):
    print(f"Analisando e organizando imagens de '{source_images_path}' para '{organized_dir}'...")
    
    spell_dir = os.path.join(organized_dir, 'Spell Card')
    trap_dir = os.path.join(organized_dir, 'Trap Card')
    monster_dir = os.path.join(organized_dir, 'Monster Card')
    os.makedirs(spell_dir, exist_ok=True); os.makedirs(trap_dir, exist_ok=True); os.makedirs(monster_dir, exist_ok=True)
    
    image_files = glob.glob(os.path.join(source_images_path, '*.*'))
    print(f"Encontradas {len(image_files)} imagens para processar...")
    
    for image_path in tqdm(image_files, desc="Analisando cores"):
        card_type = get_card_type_from_color(image_path)
        if card_type == 'Spell Card': shutil.copy(image_path, spell_dir)
        elif card_type == 'Trap Card': shutil.copy(image_path, trap_dir)
        elif card_type == 'Monster Card': shutil.copy(image_path, monster_dir)

    total_files = len(glob.glob(os.path.join(organized_dir, '**', '*.*'), recursive=True))
    print(f"\nOrganização concluída. Total de imagens na pasta: {total_files}.")
    if total_files == 0: raise FileNotFoundError(f"Nenhuma imagem foi copiada.")
    return organized_dir

# --- FUNÇÃO PARA PREVER UMA ÚNICA IMAGEM ---
def predict_single_image(model, image_path, class_names):
    try:
        img = tf.keras.utils.load_img(image_path, target_size=IMAGE_SIZE)
        img_array = tf.keras.utils.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)

        predictions = model.predict(img_array)
        score = tf.nn.softmax(predictions[0])
        
        predicted_class = class_names[np.argmax(score)]
        confidence = 100 * np.max(score)

        plt.figure(figsize=(4, 4))
        plt.imshow(img)
        plt.title(f"Previsto: {predicted_class}\nConfiança: {confidence:.2f}%")
        plt.axis("off")
        plt.show()

    except Exception as e:
        print(f"Não foi possível processar a imagem: {e}")

# --- SCRIPT PRINCIPAL ---
print("--- Etapa 1: Preparação do Dataset ---")
try:
    if "caminho/para/sua/pasta" in LOCAL_IMAGES_SOURCE_PATH:
        raise ValueError("ERRO: Edite a variável 'LOCAL_IMAGES_SOURCE_PATH'.")
    if not os.path.isdir(LOCAL_IMAGES_SOURCE_PATH):
        raise FileNotFoundError(f"ERRO: Caminho não encontrado: {LOCAL_IMAGES_SOURCE_PATH}")

    organized_data_dir = os.path.join(script_dir, "yugioh_organized_by_color")
    
    if not os.path.exists(organized_data_dir):
        images_path = organize_images_by_color(LOCAL_IMAGES_SOURCE_PATH, organized_data_dir)
    else:
        images_path = organized_data_dir
        print(f"Usando dados já organizados em: '{images_path}'")

    print("\nCarregando datasets de treino e validação...")
    train_dataset = tf.keras.utils.image_dataset_from_directory(images_path, validation_split=0.2, subset="training", seed=123, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE)
    validation_dataset = tf.keras.utils.image_dataset_from_directory(images_path, validation_split=0.2, subset="validation", seed=123, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE)
    class_names = train_dataset.class_names
    print(f"\nClasses encontradas: {class_names}")

    AUTOTUNE = tf.data.AUTOTUNE
    train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)

    print("\n--- Etapa 2: Carregamento ou Construção do Modelo ---")
    if os.path.exists(MODEL_PATH):
        print(f"Carregando modelo treinado de '{MODEL_PATH}'...")
        model = keras.models.load_model(MODEL_PATH)
        history = None
    else:
        print("Criando novo modelo com Data Augmentation...")
        num_classes = len(class_names)
        
        data_augmentation = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ])

        model = keras.Sequential([
            data_augmentation,
            layers.Rescaling(1./255, input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
            layers.Conv2D(32, 3, padding='same', activation='relu'), layers.MaxPooling2D(),
            layers.Conv2D(64, 3, padding='same', activation='relu'), layers.MaxPooling2D(),
            layers.Conv2D(128, 3, padding='same', activation='relu'), layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dense(num_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        
        print("\n--- Etapa 3: Treinamento do Modelo ---")
        history = model.fit(train_dataset, validation_data=validation_dataset, epochs=EPOCHS)
        print("Treinamento concluído!")
        model.save(MODEL_PATH)
        print(f"Modelo salvo em '{MODEL_PATH}'")

    print("\n--- Etapa 4: Avaliação do Desempenho do Modelo ---")
    if history:
        # Extrai os dados do histórico
        acc = history.history['accuracy']
        val_acc = history.history['val_accuracy']
        loss = history.history['loss']
        val_loss = history.history['val_loss']

        # Cria a figura para os gráficos
        plt.figure(figsize=(14, 5))

        # Gráfico de Acurácia
        plt.subplot(1, 2, 1)
        plt.plot(range(EPOCHS), acc, label='Acurácia de Treino')
        plt.plot(range(EPOCHS), val_acc, label='Acurácia de Validação')
        plt.legend(loc='lower right')
        plt.title('Acurácia de Treino e Validação')
        plt.xlabel('Época')
        plt.ylabel('Acurácia')
        plt.grid(True, alpha=0.3)

        # Gráfico de Taxa de Erro (Loss)
        plt.subplot(1, 2, 2)
        plt.plot(range(EPOCHS), loss, label='Erro de Treino (Loss)')
        plt.plot(range(EPOCHS), val_loss, label='Erro de Validação (Loss)')
        plt.legend(loc='upper right')
        plt.title('Taxa de Erro (Loss) de Treino e Validação')
        plt.xlabel('Época')
        plt.ylabel('Erro (Loss)')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(script_dir, "resultados_treinamento_cnn.png"))
        print("Gráficos de resultados salvos como 'resultados_treinamento_cnn.png'")
        plt.show()
    else:
        print("Avaliando modelo carregado no conjunto de validação...")
        loss, accuracy = model.evaluate(validation_dataset, verbose=0)
        error_rate = 1 - accuracy
        print(f"Acurácia no conjunto de validação: {accuracy:.4f}")
        print(f"Taxa de Erro no conjunto de validação: {error_rate:.4f}")
        print(f"Loss (Erro) no conjunto de validação: {loss:.4f}")

    print("\n--- Etapa 5: Previsão Interativa ---")
    while True:
        user_input = input("\nDigite o caminho para a imagem da carta (ou 'sair' para terminar): ")
        if user_input.lower() in ['sair', 'exit', 'quit']: break
        image_path = user_input.strip().strip("'\"")
        if os.path.exists(image_path):
            predict_single_image(model, image_path, class_names)
        else:
            print(f"ERRO: Arquivo não encontrado em '{image_path}'")

except Exception as e:
    print(f"\nOcorreu um erro inesperado: {e}")

