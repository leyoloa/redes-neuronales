
import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
from collections import Counter
from tkinter import Tk, filedialog

# =====================================================
# PROYECTO 2: RED NEURONAL DE KOHONEN
# CLASIFICACION DE GENEROS MUSICALES
# =====================================================

CARPETA_DATASET = "dataset"

GENEROS = [
    "electronica",
    "regueton",
    "rap",
    "corridos_tumbados"
]

TAMANO_MAPA = 5
NUM_EPOCAS = 1000


# =====================================================
# 1. EXTRAER CARACTERISTICAS MUSICALES
# =====================================================

def extraer_caracteristicas(archivo):

    audio, frecuencia = librosa.load(
        archivo,
        sr=22050,
        mono=True
    )

    if len(audio) < 2048:
        raise ValueError("La cancion es demasiado corta.")

    tempo = librosa.feature.tempo(
        y=audio,
        sr=frecuencia
    )[0]

    rms = librosa.feature.rms(y=audio)

    centroide = librosa.feature.spectral_centroid(
        y=audio,
        sr=frecuencia
    )

    ancho = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=frecuencia
    )

    zcr = librosa.feature.zero_crossing_rate(audio)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=frecuencia,
        n_mfcc=13
    )

    caracteristicas = [
        tempo,
        np.mean(rms),
        np.mean(centroide),
        np.mean(ancho),
        np.mean(zcr)
    ]

    caracteristicas.extend(
        np.mean(mfcc, axis=1)
    )

    return np.array(caracteristicas, dtype=float)


# =====================================================
# 2. CARGAR CANCIONES DEL DATASET
# =====================================================

def cargar_dataset():

    datos = []
    etiquetas = []

    for genero in GENEROS:

        carpeta = os.path.join(
            CARPETA_DATASET,
            genero
        )

        if not os.path.isdir(carpeta):
            print("No existe la carpeta:", carpeta)
            continue

        for archivo in os.listdir(carpeta):

            if archivo.lower().endswith(
                (".mp3", ".wav", ".flac", ".ogg")
            ):

                ruta = os.path.join(carpeta, archivo)

                try:
                    caracteristicas = extraer_caracteristicas(
                        ruta
                    )

                    datos.append(caracteristicas)
                    etiquetas.append(genero)

                    print("Cancion procesada:", archivo)

                except Exception as error:
                    print("Error en", archivo, ":", error)

    if len(datos) == 0:
        raise ValueError(
            "No se encontraron canciones validas."
        )

    return np.array(datos), np.array(etiquetas)


# =====================================================
# 3. NORMALIZAR LOS DATOS
# =====================================================

def normalizar_datos(datos):

    media = np.mean(datos, axis=0)
    desviacion = np.std(datos, axis=0)

    desviacion[desviacion == 0] = 1

    datos_normalizados = (
        datos - media
    ) / desviacion

    return datos_normalizados, media, desviacion


# =====================================================
# 4. CONSTRUIR LA RED DE KOHONEN
# =====================================================

class RedKohonen:

    def __init__(self, filas, columnas, entradas):

        self.filas = filas
        self.columnas = columnas

        self.pesos = np.random.default_rng(
            42
        ).uniform(
            -0.5,
            0.5,
            (filas, columnas, entradas)
        )

    def encontrar_ganadora(self, entrada):

        distancias = np.linalg.norm(
            self.pesos - entrada,
            axis=2
        )

        return np.unravel_index(
            np.argmin(distancias),
            distancias.shape
        )

    def entrenar(self, datos, epocas):

        tasa_inicial = 0.5
        radio_inicial = max(
            self.filas,
            self.columnas
        ) / 2

        for epoca in range(epocas):

            np.random.shuffle(datos)

            tasa = tasa_inicial * (
                1 - epoca / epocas
            )

            radio = radio_inicial * (
                1 - epoca / epocas
            )

            radio = max(radio, 0.1)

            for entrada in datos:

                fila, columna = (
                    self.encontrar_ganadora(entrada)
                )

                for i in range(self.filas):
                    for j in range(self.columnas):

                        distancia = np.sqrt(
                            (i - fila) ** 2 +
                            (j - columna) ** 2
                        )

                        if distancia <= radio:

                            influencia = np.exp(
                                -(distancia ** 2) /
                                (2 * radio ** 2)
                            )

                            self.pesos[i, j] += (
                                tasa * influencia *
                                (entrada - self.pesos[i, j])
                            )

            if (epoca + 1) % 100 == 0:
                print(
                    "Epoca:",
                    epoca + 1,
                    "de",
                    epocas
                )

        print("Entrenamiento terminado.")


# =====================================================
# 5. ASIGNAR GENEROS A LAS NEURONAS
# =====================================================

def etiquetar_neuronas(red, datos, etiquetas):

    mapa = {}

    for entrada, genero in zip(datos, etiquetas):

        neurona = red.encontrar_ganadora(entrada)

        if neurona not in mapa:
            mapa[neurona] = []

        mapa[neurona].append(genero)

    etiquetas_mapa = {}

    for neurona, generos in mapa.items():

        etiquetas_mapa[neurona] = Counter(
            generos
        ).most_common(1)[0][0]

    return etiquetas_mapa


# =====================================================
# 6. CLASIFICAR UNA CANCION NUEVA
# =====================================================

def clasificar_cancion(
    red,
    etiquetas_mapa,
    media,
    desviacion
):

    ventana = Tk()
    ventana.withdraw()

    archivo = filedialog.askopenfilename(
        title="Selecciona una cancion",
        filetypes=[
            ("Archivos de audio",
             "*.mp3 *.wav *.flac *.ogg")
        ]
    )

    ventana.destroy()

    if not archivo:
        print("No seleccionaste ninguna cancion.")
        return

    try:

        caracteristicas = extraer_caracteristicas(
            archivo
        )

        entrada = (
            caracteristicas - media
        ) / desviacion

        neurona = red.encontrar_ganadora(
            entrada
        )

        if neurona in etiquetas_mapa:

            genero = etiquetas_mapa[neurona]

        else:

            if not etiquetas_mapa:
                print("No hay neuronas etiquetadas.")
                return

            neurona_cercana = min(
                etiquetas_mapa,
                key=lambda n: (
                    (n[0] - neurona[0]) ** 2 +
                    (n[1] - neurona[1]) ** 2
                )
            )

            genero = etiquetas_mapa[neurona_cercana]

        print("\n================================")
        print(" RESULTADO DE LA CLASIFICACION")
        print("================================")
        print("Cancion:", os.path.basename(archivo))
        print("Genero identificado:", genero)
        print("Neurona ganadora:", neurona)
        print("================================")

    except Exception as error:
        print("No se pudo analizar la cancion:", error)


# =====================================================
# 7. VISUALIZAR EL MAPA DE KOHONEN
# =====================================================

def visualizar_mapa(red, datos, etiquetas):

    plt.figure(figsize=(8, 7))

    colores = {
        "electronica": "blue",
        "regueton": "red",
        "rap": "green",
        "corridos_tumbados": "orange"
    }

    for entrada, genero in zip(datos, etiquetas):

        fila, columna = red.encontrar_ganadora(
            entrada
        )

        plt.scatter(
            columna,
            fila,
            color=colores[genero],
            s=100,
            label=genero
        )

    plt.title("Mapa de autoorganizacion de Kohonen")
    plt.xlabel("Neuronas - Columnas")
    plt.ylabel("Neuronas - Filas")
    plt.grid(True)
    plt.gca().invert_yaxis()

    plt.show()


# =====================================================
# 8. PROGRAMA PRINCIPAL
# =====================================================

def main():

    print("====================================")
    print(" RED NEURONAL DE KOHONEN")
    print(" CLASIFICACION MUSICAL")
    print("====================================")

    datos, etiquetas = cargar_dataset()

    print("\nCanciones procesadas:", len(datos))

    datos, media, desviacion = normalizar_datos(
        datos
    )

    red = RedKohonen(
        TAMANO_MAPA,
        TAMANO_MAPA,
        datos.shape[1]
    )

    print("\nIniciando entrenamiento...")

    red.entrenar(datos, NUM_EPOCAS)

    etiquetas_mapa = etiquetar_neuronas(
        red,
        datos,
        etiquetas
    )

    visualizar_mapa(
        red,
        datos,
        etiquetas
    )

    while True:

        print("\nMENU PRINCIPAL")
        print("1. Clasificar una nueva cancion")
        print("2. Salir")

        opcion = input("Selecciona una opcion: ")

        if opcion == "1":

            clasificar_cancion(
                red,
                etiquetas_mapa,
                media,
                desviacion
            )

        elif opcion == "2":

            print("Programa finalizado.")
            break

        else:

            print("Opcion no valida.")


if __name__ == "__main__":
    main()
