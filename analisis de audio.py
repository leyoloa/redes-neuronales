
import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

from tkinter import Tk, filedialog


# ==============================================
# ANALISIS DE CARACTERISTICAS MUSICALES
# ==============================================

def analizar_audio():

    print("=" * 55)
    print("       SISTEMA DE ANALISIS MUSICAL")
    print("=" * 55)

    # Seleccionar una cancion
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
        print("No se selecciono ningun archivo.")
        return

    try:

        # ======================================
        # 1. LECTURA DEL AUDIO
        # ======================================

        audio, sr = librosa.load(
            archivo,
            sr=22050,
            mono=True,
            duration=60
        )

        if len(audio) == 0:
            raise ValueError("El archivo no contiene audio.")

        duracion = len(audio) / sr

        # ======================================
        # 2. EXTRAER CARACTERISTICAS
        # ======================================

        tempo, pulsos = librosa.beat.beat_track(
            y=audio,
            sr=sr
        )

        tempo = float(
            np.asarray(tempo).flatten()[0]
        )

        energia = librosa.feature.rms(
            y=audio
        )

        centroide = librosa.feature.spectral_centroid(
            y=audio,
            sr=sr
        )

        ancho = librosa.feature.spectral_bandwidth(
            y=audio,
            sr=sr
        )

        zcr = librosa.feature.zero_crossing_rate(
            audio
        )

        rolloff = librosa.feature.spectral_rolloff(
            y=audio,
            sr=sr
        )

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=13
        )

        # ======================================
        # 3. MOSTRAR RESULTADOS
        # ======================================

        print("\nLECTURA DEL AUDIO: CORRECTA")

        print("\nINFORMACION GENERAL")
        print("-" * 40)

        print("Archivo:", os.path.basename(archivo))
        print("Frecuencia:", sr, "Hz")
        print("Duracion analizada:", round(duracion, 2), "segundos")
        print("Muestras de audio:", len(audio))

        print("\nCARACTERISTICAS MUSICALES")
        print("-" * 40)

        print("Tempo:", round(tempo, 2), "BPM")

        print("Energia RMS:",
              round(float(np.mean(energia)), 5))

        print("Centroide espectral:",
              round(float(np.mean(centroide)), 2), "Hz")

        print("Ancho de banda:",
              round(float(np.mean(ancho)), 2), "Hz")

        print("Zero Crossing Rate:",
              round(float(np.mean(zcr)), 5))

        print("Spectral Rolloff:",
              round(float(np.mean(rolloff)), 2), "Hz")

        # ======================================
        # 4. MOSTRAR MFCC
        # ======================================

        print("\nCOEFICIENTES MFCC")
        print("-" * 40)

        for i in range(13):

            valor = np.mean(mfcc[i])

            print(
                "MFCC",
                i + 1,
                ":",
                round(float(valor), 4)
            )

        print("\nLECTURA Y ANALISIS COMPLETADOS")
        print("=" * 55)

        # ======================================
        # 5. GRAFICAS DEL AUDIO
        # ======================================

        fig, ejes = plt.subplots(3, 1, figsize=(11, 10))

        # Forma de onda
        librosa.display.waveshow(
            audio,
            sr=sr,
            ax=ejes[0]
        )

        ejes[0].set_title("Forma de onda del audio")
        ejes[0].set_xlabel("Tiempo (segundos)")
        ejes[0].set_ylabel("Amplitud")

        # Espectrograma
        espectro = librosa.stft(audio)

        espectro_db = librosa.amplitude_to_db(
            np.abs(espectro),
            ref=np.max
        )

        imagen = librosa.display.specshow(
            espectro_db,
            sr=sr,
            x_axis="time",
            y_axis="log",
            ax=ejes[1]
        )

        ejes[1].set_title("Espectrograma de frecuencias")

        fig.colorbar(
            imagen,
            ax=ejes[1],
            format="%+2.0f dB"
        )

        # Caracteristicas MFCC
        imagen_mfcc = librosa.display.specshow(
            mfcc,
            sr=sr,
            x_axis="time",
            ax=ejes[2]
        )

        ejes[2].set_title("Coeficientes MFCC")
        ejes[2].set_ylabel("Coeficientes")

        fig.colorbar(
            imagen_mfcc,
            ax=ejes[2]
        )

        plt.tight_layout()
        plt.show()

    except Exception as error:

        print("\nERROR AL ANALIZAR EL AUDIO:")
        print(error)


# ==============================================
# EJECUCION PRINCIPAL
# ==============================================

if __name__ == "__main__":

    analizar_audio()
