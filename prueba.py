
import os

print("UBICACION ACTUAL DEL PROGRAMA:")
print(os.getcwd())

print("\nCARPETAS ENCONTRADAS:")

ruta = os.path.join(
    os.getcwd(),
    "dataset"
)

print("Ruta dataset:", ruta)

if os.path.exists(ruta):

    print("La carpeta dataset existe.")

    for carpeta in os.listdir(ruta):
        print("-", carpeta)

else:

    print("ERROR: No existe la carpeta dataset.")
