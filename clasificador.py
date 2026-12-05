import csv
import os
import time

import customtkinter as ctk
import cv2
import numpy as np
import serial
try:
    from tf_keras.layers import DepthwiseConv2D
    from tf_keras.models import load_model
except ImportError:
    from keras.layers import DepthwiseConv2D
    from keras.models import load_model
from PIL import Image as PILImage
from PIL import ImageOps, ImageTk


class CompatDepthwiseConv2D(DepthwiseConv2D):
    """Permite cargar modelos de Teachable Machine (Keras 2) en Keras 3+."""

    def __init__(self, **kwargs):
        kwargs.pop("groups", None)
        super().__init__(**kwargs)


def cargar_modelo_compat(ruta_modelo: str):
    """Carga un modelo .h5 manteniendo compatibilidad entre Keras 2 y Keras 3."""
    return load_model(
        ruta_modelo,
        compile=False,
        custom_objects={"DepthwiseConv2D": CompatDepthwiseConv2D},
    )

# =========================================================
# CONFIGURACIÓN DEL SISTEMA Y RUTAS
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "keras_model.h5")
LABELS_PATH = os.path.join(BASE_DIR, "models", "labels.txt")
REGISTROS_DIR = os.path.join(BASE_DIR, "registros")

SERIAL_PORT = "COM3"
SERIAL_BAUDRATE = 115200
CAMERA_INDEX = 1

INPUT_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.85
FRAMES_CONFIRMACION = 8

DISPENSER_INTERVAL_SEC = 6.0
SERVO_DELAY_SEC = 2.0
SERVO_OPEN_SEC = 10.0
VERDE_COOLDOWN_SEC = 3.0

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class ClasificadorApp(ctk.CTk):
    """Interfaz principal de control y clasificación de limones en tiempo real."""

    def __init__(self):
        super().__init__()

        self.title("Clasificador Inteligente de Limones - Panel de Control")
        self.after(0, lambda: self.state("zoomed"))
        self.configure(fg_color="#1e1e24")

        self.estado_sistema = "DETENIDO"
        self.contadores = {"Maduro": 0, "Dañado": 0, "Verde": 0, "Total": 0}
        self._cerrando = False
        self._after_id = None

        self.ser = None
        self.cap = None
        self.model = None
        self.class_names = []
        self.ultimo_dispensador = time.time()
        self.cooldown_verde_hasta = 0.0
        self._reiniciar_estado_ciclo()

        self.iniciar_hardware()
        self.preparar_base_datos()
        self.crear_widgets()

        self.actualizar_frame()

    def _reiniciar_estado_ciclo(self):
        """Restablece las variables de confirmación y temporización de servos."""
        self.clase_anterior = ""
        self.consecutivos = 0
        self.tiempo_para_abrir = 0.0
        self.tiempo_para_cerrar = 0.0
        self.servo_ocupado = False
        self.comando_listo = None
        self.accion_ejecutada = False

    def _enviar_serial(self, comando: bytes):
        """Envía un comando al ESP32 protegiendo contra desconexiones USB."""
        if self.ser is None or not self.ser.is_open:
            return
        try:
            self.ser.write(comando)
        except (serial.SerialException, OSError) as exc:
            print(f"Error de comunicación serial: {exc}")

    @staticmethod
    def _cargar_etiquetas(ruta: str) -> list[str]:
        """Lee labels.txt limpiando índices numéricos iniciales (ej. '0 Dañado')."""
        etiquetas = []
        with open(ruta, "r", encoding="utf-8") as archivo:
            for linea in archivo:
                limpia = linea.strip()
                if not limpia:
                    continue
                partes = limpia.split(maxsplit=1)
                if len(partes) == 2 and partes[0].isdigit():
                    etiquetas.append(partes[1].strip())
                else:
                    etiquetas.append(limpia)
        return etiquetas

    def iniciar_hardware(self):
        """Conecta con el ESP32, carga el modelo neuronal e inicializa la cámara."""
        try:
            self.ser = serial.Serial(SERIAL_PORT, SERIAL_BAUDRATE, timeout=1)
            print(f"Comunicación Serial ({SERIAL_PORT}): OK")
        except (serial.SerialException, OSError) as exc:
            print(f"Advertencia: ESP32 no detectado en {SERIAL_PORT} ({exc}). Modo simulación.")
            self.ser = None

        print("Cargando modelo neuronal...")
        if not os.path.exists(LABELS_PATH):
            raise FileNotFoundError(f"No se encontró el archivo de etiquetas: {LABELS_PATH}")
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"No se encontró el modelo: {MODEL_PATH}")

        self.class_names = self._cargar_etiquetas(LABELS_PATH)
        self.model = cargar_modelo_compat(MODEL_PATH)

        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            print(f"Advertencia: No se pudo abrir la cámara en el índice {CAMERA_INDEX}.")

    def preparar_base_datos(self):
        os.makedirs(REGISTROS_DIR, exist_ok=True)
        nombre_csv = f"reporte_limones_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self.csv_file = os.path.join(REGISTROS_DIR, nombre_csv)
        with open(self.csv_file, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["Fecha", "Hora", "Evento", "Maduros", "Dañados", "Verdes", "Total"])

    def registrar_evento(self, evento: str):
        fecha = time.strftime("%Y-%m-%d")
        hora = time.strftime("%H:%M:%S")
        with open(self.csv_file, mode="a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                fecha,
                hora,
                evento,
                self.contadores["Maduro"],
                self.contadores["Dañado"],
                self.contadores["Verde"],
                self.contadores["Total"],
            ])

    def crear_widgets(self):
        """Diseño responsivo: 70% video a la izquierda y 30% controles a la derecha."""
        self.grid_columnconfigure(0, weight=7)
        self.grid_columnconfigure(1, weight=3)
        self.grid_rowconfigure(0, weight=1)

        # --- Panel de Video (Izquierda) ---
        self.video_frame = ctk.CTkFrame(self, corner_radius=20, fg_color="#2b2b36")
        self.video_frame.grid(row=0, column=0, padx=(20, 10), pady=20, sticky="nsew")
        self.lbl_video = ctk.CTkLabel(
            self.video_frame,
            text="Iniciando Cámara...",
            font=("Roboto", 16),
        )
        self.lbl_video.pack(expand=True, fill="both", padx=10, pady=10)

        # --- Panel de Control (Derecha) ---
        self.control_frame = ctk.CTkFrame(self, corner_radius=20, fg_color="#2b2b36")
        self.control_frame.grid(row=0, column=1, padx=(10, 20), pady=20, sticky="nsew")

        ctk.CTkLabel(
            self.control_frame,
            text="MONITOR DE CLASIFICACIÓN",
            font=("Roboto", 22, "bold"),
            text_color="#a8b2d1",
        ).pack(pady=(30, 5))
        self.lbl_estado = ctk.CTkLabel(
            self.control_frame,
            text="SISTEMA DETENIDO",
            font=("Roboto", 18, "bold"),
            text_color="#ff4d4d",
        )
        self.lbl_estado.pack(pady=(0, 30))

        self.crear_tarjeta("Maduros", "#4dff4d", "Maduro")
        self.crear_tarjeta("Dañados", "#ff4d4d", "Dañado")
        self.crear_tarjeta("Verdes", "#4da6ff", "Verde")
        self.crear_tarjeta("Total Procesado", "#b066ff", "Total")

        botones_frame = ctk.CTkFrame(self.control_frame, fg_color="transparent")
        botones_frame.pack(side="bottom", fill="x", pady=30)

        self.btn_play = ctk.CTkButton(
            botones_frame,
            height=50,
            text="▶ INICIAR",
            fg_color="#2a9d8f",
            hover_color="#21867a",
            font=("Roboto", 16, "bold"),
            command=self.btn_iniciar,
        )
        self.btn_play.pack(fill="x", padx=30, pady=10)

        self.btn_stop = ctk.CTkButton(
            botones_frame,
            height=50,
            text="⏸ DETENER",
            fg_color="#e9c46a",
            hover_color="#cdae5a",
            text_color="black",
            font=("Roboto", 16, "bold"),
            state="disabled",
            command=self.btn_detener,
        )
        self.btn_stop.pack(fill="x", padx=30, pady=10)

        self.btn_exit = ctk.CTkButton(
            botones_frame,
            height=50,
            text="⏹ TERMINAR (SALIR)",
            fg_color="#e76f51",
            hover_color="#ce6146",
            font=("Roboto", 16, "bold"),
            command=self.btn_terminar,
        )
        self.btn_exit.pack(fill="x", padx=30, pady=10)

    def crear_tarjeta(self, titulo: str, color: str, clave: str):
        tarjeta = ctk.CTkFrame(self.control_frame, height=75, corner_radius=10, fg_color="#3a3a4a")
        tarjeta.pack(fill="x", padx=30, pady=10)
        tarjeta.pack_propagate(False)

        ctk.CTkLabel(tarjeta, text=titulo, font=("Roboto", 18), text_color="white").pack(side="left", padx=20)

        if not hasattr(self, "lbl_contadores"):
            self.lbl_contadores = {}
        self.lbl_contadores[clave] = ctk.CTkLabel(
            tarjeta,
            text="0",
            font=("Roboto", 28, "bold"),
            text_color=color,
        )
        self.lbl_contadores[clave].pack(side="right", padx=20)

    def actualizar_interfaz_contadores(self):
        for clave, valor in self.contadores.items():
            self.lbl_contadores[clave].configure(text=str(valor))

    # =========================================================
    # ACCIONES DE LOS BOTONES
    # =========================================================
    def btn_iniciar(self):
        if self.estado_sistema == "PLAY":
            return
        self.estado_sistema = "PLAY"
        self._reiniciar_estado_ciclo()
        self.ultimo_dispensador = time.time()
        self.lbl_estado.configure(text="SISTEMA ACTIVO", text_color="#4dff4d")
        self.btn_play.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.registrar_evento("INICIO DE PRODUCCIÓN")

    def btn_detener(self):
        if self.estado_sistema == "DETENIDO":
            return
        self.estado_sistema = "DETENIDO"
        self._reiniciar_estado_ciclo()
        self._enviar_serial(b"0")
        self.lbl_estado.configure(text="SISTEMA DETENIDO", text_color="#e9c46a")
        self.btn_play.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.registrar_evento("SISTEMA PAUSADO")

    def btn_terminar(self):
        self.on_closing()

    # =========================================================
    # NÚCLEO DE PROCESAMIENTO
    # =========================================================
    def _evaluar_clase(self, clase_actual: str):
        """Mapea la etiqueta del modelo a (comando_serial, tipo_limon)."""
        clase_limpia = clase_actual.lower()
        if "maduro" in clase_limpia:
            return b"2", "Maduro"
        if "da" in clase_limpia or "podrido" in clase_limpia:
            return b"1", "Dañado"
        if "verde" in clase_limpia:
            return None, "Verde"
        return None, ""

    def actualizar_frame(self):
        if self._cerrando:
            return

        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
        else:
            ret, frame = False, None

        if ret and frame is not None:
            # --- 1. Preprocesamiento e Inferencia ---
            img_rgb = PILImage.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image = ImageOps.fit(img_rgb, INPUT_SIZE, PILImage.Resampling.LANCZOS)
            data = np.empty((1, 224, 224, 3), dtype=np.float32)
            data[0] = (np.asarray(image, dtype=np.float32) / 127.5) - 1.0

            prediction = self.model(data, training=False).numpy()
            index = int(np.argmax(prediction[0]))
            clase_actual = self.class_names[index]
            confianza = float(prediction[0][index])
            ahora = time.time()

            # OpenCV no renderiza la 'ñ' con fuentes estándar
            clase_video = clase_actual.replace("ñ", "n").replace("Ñ", "N")

            # --- 2. Lógica de Control ---
            if self.estado_sistema == "PLAY":
                if not self.servo_ocupado and (ahora - self.ultimo_dispensador > DISPENSER_INTERVAL_SEC):
                    self._enviar_serial(b"3")
                    self.ultimo_dispensador = ahora

                if confianza > CONFIDENCE_THRESHOLD and not self.servo_ocupado:
                    comando_evaluado, tipo_limon = self._evaluar_clase(clase_actual)

                    if tipo_limon == "Verde" and ahora < self.cooldown_verde_hasta:
                        self.consecutivos = 0
                    elif tipo_limon != "":
                        if clase_actual == self.clase_anterior:
                            self.consecutivos += 1
                        else:
                            self.consecutivos = 1
                            self.clase_anterior = clase_actual

                        if self.consecutivos >= FRAMES_CONFIRMACION:
                            self.contadores[tipo_limon] += 1
                            self.contadores["Total"] += 1
                            self.actualizar_interfaz_contadores()
                            self.registrar_evento(f"Clasificado: {tipo_limon}")
                            self.consecutivos = 0

                            if comando_evaluado is None:
                                # Verde sigue de largo sin desviar servo; solo aplicamos cooldown de conteo
                                self.cooldown_verde_hasta = ahora + VERDE_COOLDOWN_SEC
                            else:
                                self.tiempo_para_abrir = ahora + SERVO_DELAY_SEC
                                self.tiempo_para_cerrar = self.tiempo_para_abrir + SERVO_OPEN_SEC
                                self.servo_ocupado = True
                                self.comando_listo = comando_evaluado
                                self.accion_ejecutada = False
                    else:
                        self.consecutivos = 0
                elif not self.servo_ocupado:
                    self.consecutivos = 0

                if self.servo_ocupado:
                    if ahora >= self.tiempo_para_abrir and not self.accion_ejecutada:
                        if self.comando_listo is not None:
                            self._enviar_serial(self.comando_listo)
                        self.accion_ejecutada = True

                    if ahora >= self.tiempo_para_cerrar:
                        self._enviar_serial(b"0")
                        self.servo_ocupado = False
                        self.accion_ejecutada = False
                        self.comando_listo = None
                        self.ultimo_dispensador = time.time()

            # --- 3. Indicador Visual sobre el Video ---
            if self.estado_sistema == "PLAY" and self.servo_ocupado:
                tiempo_restante = max(0.0, self.tiempo_para_cerrar - ahora)
                cv2.putText(
                    frame,
                    f"SISTEMA OCUPADO: ({tiempo_restante:.1f}s)",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    f"Buscando: {clase_video} ({confianza * 100:.0f}%)",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

            # --- 4. Redimensionamiento proporcional al panel ---
            ancho_video = max(100, self.video_frame.winfo_width() - 20)
            alto_video = max(100, self.video_frame.winfo_height() - 20)

            img_ctk = PILImage.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img_ctk = ImageOps.contain(img_ctk, (ancho_video, alto_video), PILImage.Resampling.BILINEAR)
            img_tk = ImageTk.PhotoImage(image=img_ctk)

            self.lbl_video.imgtk = img_tk
            self.lbl_video.configure(image=img_tk, text="")
        else:
            self.lbl_video.configure(
                image=None,
                text=f"Cámara no disponible (índice {CAMERA_INDEX}).\nEjecuta scripts/buscar_camara.py para verificar.",
            )

        self._after_id = self.after(20, self.actualizar_frame)

    def on_closing(self):
        if self._cerrando:
            return
        self._cerrando = True

        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass

        try:
            self.registrar_evento("SISTEMA APAGADO")
        except OSError as exc:
            print(f"No se pudo registrar el cierre en CSV: {exc}")

        self._enviar_serial(b"0")
        if self.ser is not None:
            try:
                self.ser.close()
            except (serial.SerialException, OSError):
                pass

        if self.cap is not None and self.cap.isOpened():
            self.cap.release()

        self.destroy()
        print("Sistema cerrado correctamente.")


if __name__ == "__main__":
    app = ClasificadorApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
