
import os
import numpy as np
import librosa
import matplotlib.pyplot as plt

from tkinter import Tk, filedialog


# ==================================================
# SISTEMA DE ANALISIS COMPARATIVO MUSICAL
# ==================================================

DURACION_ANALISIS = 60
FRECUENCIA = 22050


# ==================================================
# 1. SELECCIONAR LAS CINCO CANCIONES
# ==================================================

def seleccionar_canciones():

    ventana = Tk()
    ventana.withdraw()

    archivos = filedialog.askopenfilenames(
        title="Selecciona cinco canciones",
        filetypes=[
            ("Archivos de audio",
             "*.mp3 *.wav *.flac *.ogg")
        ]
    )

    ventana.destroy()

    if len(archivos) == 0:
        print("No seleccionaste canciones.")
        return []

    if len(archivos) != 5:
        print("\nDebes seleccionar exactamente cinco canciones.")
        print("Canciones seleccionadas:", len(archivos))
        return []

    return archivos


# ==================================================
# 2. EXTRAER CARACTERISTICAS MUSICALES
# ==================================================

def analizar_cancion(archivo):

    print("\nProcesando:", os.path.basename(archivo))

    audio, sr = librosa.load(
        archivo,
        sr=FRECUENCIA,
        mono=True,
        duration=DURACION_ANALISIS
    )

    if len(audio) == 0:
        raise ValueError("El archivo no contiene audio.")

    duracion = len(audio) / sr

    # Tempo
    tempo, pulsos = librosa.beat.beat_track(
        y=audio,
        sr=sr
    )

    tempo = float(np.asarray(tempo).flatten()[0])

    # Energia RMS
    rms = librosa.feature.rms(y=audio)

    # Centroide espectral
    centroide = librosa.feature.spectral_centroid(
        y=audio,
        sr=sr
    )

    # Ancho de banda
    ancho = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=sr
    )

    # Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(
        y=audio
    )

    # Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(
        y=audio,
        sr=sr
    )

    # MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13
    )

    # Guardar resultados
    resultados = {

        "nombre": os.path.basename(archivo),

        "duracion": duracion,

        "tempo": tempo,

        "energia": float(np.mean(rms)),

        "centroide": float(np.mean(centroide)),

        "ancho": float(np.mean(ancho)),

        "zcr": float(np.mean(zcr)),

        "rolloff": float(np.mean(rolloff)),

        "mfcc": np.mean(mfcc, axis=1)

    }

    print("Lectura y analisis correctos.")

    return resultados


# ==================================================
# 3. MOSTRAR RESULTADOS EN CONSOLA
# ==================================================

def mostrar_resultados(datos):

    print("\n")
    print("=" * 90)
    print("             RESULTADOS DEL ANALISIS MUSICAL")
    print("=" * 90)

    for i, cancion in enumerate(datos):

        print("\nCANCION", i + 1)
        print("-" * 50)

        print("Archivo:", cancion["nombre"])

        print("Duracion:",
              round(cancion["duracion"], 2), "segundos")

        print("Tempo:",
              round(cancion["tempo"], 2), "BPM")

        print("Energia RMS:",
              round(cancion["energia"], 5))

        print("Centroide espectral:",
              round(cancion["centroide"], 2), "Hz")

        print("Ancho de banda:",
              round(cancion["ancho"], 2), "Hz")

        print("Zero Crossing Rate:",
              round(cancion["zcr"], 5))

        print("Spectral Rolloff:",
              round(cancion["rolloff"], 2), "Hz")

        print("\nMFCC:")

        for j, valor in enumerate(cancion["mfcc"]):

            print(
                "MFCC", j + 1, ":",
                round(float(valor), 4)
            )

    print("\nANALISIS DE LAS CINCO CANCIONES COMPLETADO.")


# ==================================================
# 4. CREAR TABLA COMPARATIVA
# ==================================================

def mostrar_tabla(datos):

    print("\n")
    print("=" * 110)
    print("                 TABLA COMPARATIVA MUSICAL")
    print("=" * 110)

    encabezado = (
        "{:<18} {:>9} {:>10} {:>12} {:>12} {:>10} {:>12}"
    )

    print(encabezado.format(
        "Cancion",
        "BPM",
        "RMS",
        "Centroide",
        "Ancho Hz",
        "ZCR",
        "Rolloff"
    ))

    print("-" * 110)

    for cancion in datos:

        print(encabezado.format(
            cancion["nombre"][:17],
            round(cancion["tempo"], 1),
            round(cancion["energia"], 4),
            round(cancion["centroide"], 1),
            round(cancion["ancho"], 1),
            round(cancion["zcr"], 4),
            round(cancion["rolloff"], 1)
        ))

    print("-" * 110)


# ==================================================
# 5. GENERAR GRAFICAS COMPARATIVAS
# ==================================================

def generar_graficas(datos):

    nombres = [
        cancion["nombre"][:15]
        for cancion in datos
    ]

    caracteristicas = [

        ("tempo", "Tempo musical", "BPM"),

        ("energia", "Energia RMS", "Valor RMS"),

        ("centroide", "Centroide espectral", "Hz"),

        ("ancho", "Ancho de banda", "Hz"),

        ("zcr", "Zero Crossing Rate", "Valor"),

        ("rolloff", "Spectral Rolloff", "Hz")

    ]

    fig, ejes = plt.subplots(
        3, 2,
        figsize=(14, 12)
    )

    fig.suptitle(
        "COMPARACION DE CARACTERISTICAS MUSICALES",
        fontsize=15
    )

    for eje, (clave, titulo, unidad) in zip(
        ejes.flatten(), caracteristicas
    ):

        valores = [
            cancion[clave]
            for cancion in datos
        ]

        eje.bar(nombres, valores)

        eje.set_title(titulo)

        eje.set_ylabel(unidad)

        eje.tick_params(
            axis="x",
            rotation=25,
            labelsize=8
        )

        eje.grid(
            axis="y",
            alpha=0.3
        )

    plt.tight_layout()
    plt.show()


# ==================================================
# 6. PROGRAMA PRINCIPAL
# ==================================================

def main():

    print("=" * 65)
    print("       SISTEMA DE ANALISIS COMPARATIVO MUSICAL")
    print("=" * 65)

    archivos = seleccionar_canciones()

    if not archivos:
        return

    datos = []

    print("\nINICIANDO LECTURA DE AUDIO...")

    for archivo in archivos:

        try:

            resultado = analizar_cancion(archivo)

            datos.append(resultado)

        except Exception as error:

            print("\nNo se pudo procesar:")
            print(os.path.basename(archivo))
            print("Error:", error)

    if len(datos) == 0:

        print("\nNo se pudo analizar ninguna cancion.")
        return

    print("\nCanciones procesadas:", len(datos))

    # Mostrar resultados
    mostrar_resultados(datos)

    # Mostrar tabla comparativa
    mostrar_tabla(datos)

    # Generar graficas
    generar_graficas(datos)

    print("\nPROCESO FINALIZADO.")


# ==================================================
# EJECUCION
# ==================================================

if __name__ == "__main__":

    main()
