"""
Capturador de señales EMG desde Arduino.

Lee datos seriales del sensor EMG conectado al Arduino y los guarda en
archivos CSV organizados por tipo de gesto (reposo, cerrado, abierto, pinza).

Uso:
    python codigo.py
"""

import csv
import os
import sys
import time
from typing import Optional

import serial

# =============================================================================
# CONSTANTES DE CONFIGURACIÓN
# =============================================================================

PUERTO_SERIAL: str = "COM4"
BAUDRATE: int = 115200
TIEMPO_CAPTURA_SEG: float = 32.0
CARPETA_DATOS: str = "datos_emg"
ENCABEZADOS_CSV: list[str] = ["t_ms", "EMG"]

GESTOS: dict[str, str] = {
    "1": "reposo",
    "2": "cerrado",
    "3": "abierto",
    "4": "pinza",
    "5": "otro",
}
OPCION_SALIR: str = "6"


# =============================================================================
# MENÚ DE USUARIO
# =============================================================================

def mostrar_menu() -> None:
    """Muestra el menú de selección de gestos por pantalla."""
    print(f"\n{'=' * 40}")
    print("¿Qué gesto harás?")
    for clave, nombre in GESTOS.items():
        print(f"{clave}.- {nombre.capitalize()}")
    print(f"{OPCION_SALIR}.- Salir")
    print("=" * 40)


def leer_opcion() -> str:
    """Lee la opción del usuario desde stdin."""
    return input("Selecciona una opción: ").strip()


def validar_opcion(opcion: str) -> Optional[str]:
    """
    Valida la opción elegida por el usuario.

    Returns:
        El nombre del gesto si la opción es válida.
        None si la opción es inválida (el caller debe volver a preguntar).

    Raises:
        StopIteration: si el usuario eligió la opción de salir.
    """
    if opcion == OPCION_SALIR:
        raise StopIteration("¡Hasta luego!")
    if opcion not in GESTOS:
        print("Opción inválida, intenta de nuevo.")
        return None
    return GESTOS[opcion]


# =============================================================================
# CONEXIÓN SERIAL
# =============================================================================

def conectar_arduino(puerto: str, baudrate: int) -> serial.Serial:
    """
    Abre la conexión serial con el Arduino.

    Raises:
        SystemExit: si el puerto no está disponible.
    """
    print(f"Conectando al Arduino en {puerto} a {baudrate} baudios…")
    try:
        conexion = serial.Serial(puerto, baudrate, timeout=1.0)
        conexion.reset_input_buffer()
        conexion.readline()  # Descartar primera línea (puede estar truncada)
        print("¡Conexión exitosa!\n")
        return conexion
    except serial.SerialException as error:
        print(f"Error al conectar: {error}")
        print(
            "Asegúrate de CERRAR el Monitor Serial del IDE de Arduino "
            "antes de ejecutar este script."
        )
        sys.exit(1)


def vaciar_buffer(conexion: serial.Serial) -> None:
    """Descarta cualquier dato residual en el buffer del Arduino."""
    conexion.reset_input_buffer()
    try:
        conexion.readline()
    except serial.SerialException:
        pass


# =============================================================================
# CAPTURA DE DATOS
# =============================================================================

def _mostrar_inicio(nombre_gesto: str) -> None:
    """Imprime el aviso de inicio de captura."""
    print()
    print("=" * 40)
    print(f"¡INICIANDO CAPTURA DE {TIEMPO_CAPTURA_SEG:.0f} SEGUNDOS!")
    print("Mantén el gesto estable y no muevas el brazo…")
    print(f"Gesto: {nombre_gesto}")
    print("=" * 40)
    print()


def _mostrar_resultado(ruta: str, total: int, duracion: float) -> None:
    """Imprime el resumen de la captura."""
    print("\n¡TIEMPO TERMINADO! Captura finalizada.")
    print(f"CSV guardado en: {ruta}")
    print(f"Total de registros: {total}")
    if total > 0:
        print(f"Frecuencia real: ~{total / duracion:.0f} Hz")
    else:
        print("Frecuencia real: 0 Hz (no se recibieron datos)")


def capturar_datos(
    conexion: serial.Serial,
    ruta_csv: str,
    duracion_seg: float,
) -> int:
    """
    Lee datos del Arduino durante *duracion_seg* segundos y los guarda en *ruta_csv*.

    Returns:
        Número de registros efectivamente guardados.
    """
    with open(ruta_csv, mode="w", newline="", encoding="utf-8") as archivo:
        writer = csv.writer(archivo)
        writer.writerow(ENCABEZADOS_CSV)

        contador = 0
        inicio = time.time()

        while (time.time() - inicio) < duracion_seg:
            if conexion.in_waiting <= 0:
                time.sleep(0.001)  # Evitar consumo innecesario de CPU
                continue

            try:
                linea = (
                    conexion.readline()
                    .decode("utf-8", errors="replace")
                    .strip()
                )
                if not linea or "," not in linea:
                    continue

                t_ms, emg_val = linea.split(",", 1)

                # Evitar guardar cabeceras que el Arduino pueda reenviar
                if t_ms != "t_ms":
                    writer.writerow([t_ms, emg_val])
                    contador += 1
            except (ValueError, UnicodeDecodeError):
                continue  # Línea corrupta o mal formada

    return contador


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================

def main() -> None:
    """Función principal: conecta con Arduino y administra las capturas."""
    # -- Preparar carpeta de destino --
    carpeta_base = os.path.dirname(os.path.abspath(__file__))
    carpeta_salida = os.path.join(carpeta_base, CARPETA_DATOS)
    os.makedirs(carpeta_salida, exist_ok=True)

    # -- Una única conexión para toda la sesión --
    arduino = conectar_arduino(PUERTO_SERIAL, BAUDRATE)

    try:
        while True:
            # --- Menú interactivo ---
            mostrar_menu()
            opcion = leer_opcion()

            try:
                nombre_gesto = validar_opcion(opcion)
            except StopIteration as despedida:
                print(despedida)
                break

            if nombre_gesto is None:
                continue  # Opción inválida, reintentar

            print(f"\nGesto seleccionado: {nombre_gesto}")
            ruta_csv = os.path.join(carpeta_salida, f"{nombre_gesto}.csv")

            # --- Captura ---
            vaciar_buffer(arduino)
            _mostrar_inicio(nombre_gesto)
            registros = capturar_datos(arduino, ruta_csv, TIEMPO_CAPTURA_SEG)
            _mostrar_resultado(ruta_csv, registros, TIEMPO_CAPTURA_SEG)

    except KeyboardInterrupt:
        print("\n\nCaptura interrumpida por el usuario.")
    finally:
        if arduino.is_open:
            arduino.close()
            print("Conexión serial cerrada.")


if __name__ == "__main__":
    main()
