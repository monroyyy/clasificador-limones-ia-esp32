<div align="center">

# 🍋 Clasificador Inteligente de Limones con Visión Artificial y ESP32

**Sistema automatizado de inspección y clasificación de cítricos en tiempo real mediante Deep Learning (MobileNetV2 / Keras), OpenCV, interfaz gráfica en CustomTkinter y control electromecánico con ESP32.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-MobileNetV2-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Visi%C3%B3n%20Artificial-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![ESP32](https://img.shields.io/badge/ESP32-Control%20Serial-E7352C?style=for-the-badge&logo=espressif&logoColor=white)](https://www.espressif.com/)
[![CI](https://img.shields.io/github/actions/workflow/status/monroyyy/clasificador-limones-ia-esp32/ci.yml?branch=main&style=for-the-badge&label=Tests)](https://github.com/monroyyy/clasificador-limones-ia-esp32/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

[🎥 Ver video de funcionamiento en YouTube](https://youtube.com/shorts/j8CMerDksE0) • [📊 Diagrama de Flujo](docs/diagrama_flujo.md) • [🚀 Instalación y Uso](#-instalación-y-uso)

</div>

---

## 📌 Descripción del Proyecto

Este proyecto nació como una solución tecnológica accesible para pequeños y medianos productores agrícolas, reemplazando la selección manual de limones —lenta y propensa a fatiga y subjetividad— por una **banda transportadora automatizada con tolva dosificadora, cámara de iluminación controlada y brazos desviadores accionados por servomotores**.

La arquitectura separa el cómputo pesado del control físico en tiempo real:
- **Computadora (Python):** captura el video en tiempo real, ejecuta la inferencia con una Red Neuronal Convolucional (`MobileNetV2` / Keras), aplica confirmación multiframe (`8` frames consecutivos con `> 85%` de confianza), muestra el panel de monitoreo y registra cada evento en archivos CSV.
- **ESP32 (Comunicación Serial `115200` baudios):** recibe comandos simples (`b'0'`, `b'1'`, `b'2'`, `b'3'`) para accionar el dispensador de tolva y los servomotores de las rampas de desvío.

> **Rol en el proyecto:** Líder de proyecto e implementación completa de software, entrenamiento de modelos, integración serial PC–ESP32 y pruebas en banda real (**Universidad Autónoma del Estado de México — Centro Universitario UAEM Atlacomulco**, Ingeniería en Computación).

---

## 🎥 Demo en Funcionamiento

Puedes ver el prototipo físico operando en tiempo real (tolva dosificadora, banda transportadora, detección por cámara y desvío con servomotores) en el siguiente video:

👉 **[Ver demostración en YouTube Shorts](https://youtube.com/shorts/j8CMerDksE0)**

---

## 📸 Capturas del Sistema y Entrenamiento

### Panel de Control en Ejecución (`CustomTkinter` + `MobileNetV2`)
<div align="center">
  <img src="docs/assets/interfaz_panel.png" alt="Interfaz completa del Clasificador de Limones en ejecución" width="850"/>
</div>

### Clasificación en Tiempo Real sobre la Banda
| Limón Maduro (`100.0%`) | Limón Verde (`100.0%`) | Limón Dañado (`100.0%`) |
| :---: | :---: | :---: |
| ![Clasificación Maduro](docs/assets/clasificacion_maduro.jpg) | ![Clasificación Verde](docs/assets/clasificacion_verde.jpg) | ![Clasificación Dañado](docs/assets/clasificacion_danado.jpg) |

### Entrenamiento del Modelo y Curvas de Aprendizaje
| Dataset y Entrenamiento (4 clases) | Rendimiento Banda Real | Rendimiento Dataset Amplio |
| :---: | :---: | :---: |
| ![Teachable Machine](docs/assets/teachable_machine.jpg) | ![Reporte Dinámico](reports/reporte_dinamico.png) | ![Reporte Entrenamiento](reports/reporte_entrenamiento.png) |

---

## 🔄 Diagrama de Flujo del Sistema

El diagrama está alineado directamente con la lógica de control de [`clasificador.py`](clasificador.py): confirmación de `8` frames consecutivos sobre `85%` de confianza, temporización de desvío (`+2.0s` espera, `+10.0s` apertura), paso directo con cooldown (`3.0s`) para limones verdes y disparo periódico del dispensador (`6.0s`).

<div align="center">
  <img src="docs/assets/diagrama_flujo.png" alt="Diagrama de Flujo del Clasificador de Limones" width="760"/>
</div>

Ver también la versión interactiva en Mermaid en [`docs/diagrama_flujo.md`](docs/diagrama_flujo.md).

---

## ⚙️ Arquitectura y Protocolo Serial (PC ↔ ESP32)

El ESP32 controla los 3 servomotores a través de un driver **PCA9685** por I2C (`Adafruit_PWMServoDriver` a `50 Hz`, implementado en [`firmware/clasificador_esp32/clasificador_esp32.ino`](firmware/clasificador_esp32/clasificador_esp32.ino)):

| Comando | Canal PCA9685 | Acción física en el prototipo | Cuándo se envía |
| :---: | :---: | :--- | :--- |
| `b'0'` | Canales 0 y 1 | Posición de reposo (`S1_MIN=320`, `S2_MIN=415`) | Al finalizar los `10.0s` de desvío, al pulsar `DETENER` o al cerrar la app |
| `b'1'` | Canal 0 (`S1_MAX=450`) | Activar Servo 1 — **Limón Dañado** | `2.0s` después de confirmar un limón dañado/podrido |
| `b'2'` | Canal 1 (`S2_MAX=500`) | Activar Servo 2 — **Limón Maduro** | `2.0s` después de confirmar un limón maduro |
| `b'3'` | Canal 2 (`S3_ACTIVO=500`) | Activar Servo 3 — **Dispensador** (`600 ms` y regresa a `600`) | Cada `6.0s` en modo `PLAY` mientras no haya servo ocupado |
| *Sin comando* | — | **Limón Verde** continúa recto por la banda | Al confirmar un limón verde (aplica cooldown de `3.0s`) |

---

## 📁 Estructura del Repositorio

```text
proyecto/
├── clasificador.py                 # Aplicación principal (UI CustomTkinter, inferencia y control serial)
├── requirements.txt                # Dependencias de Python
├── LICENSE                         # Licencia MIT
├── README.md                       # Documentación principal del proyecto
├── docs/
│   ├── diagrama_flujo.md           # Diagrama de flujo en Mermaid
│   └── assets/                     # Capturas reales, interfaz UI y diagrama de flujo en PNG
├── firmware/
│   └── clasificador_esp32/
│       └── clasificador_esp32.ino  # Sketch Arduino/ESP32 con PCA9685 para los 3 servos
├── models/
│   ├── keras_model.h5              # Modelo activo usado por clasificador.py (4 clases)
│   ├── labels.txt                  # Etiquetas: Dañado, Verde, Maduro, nulo
│   ├── modelo_clasificador.h5      # Modelo MobileNetV2 entrenado con dataset amplio
│   └── modelo_dinamico_v3.h5       # Modelo MobileNetV2 entrenado con capturas locales en banda
├── scripts/
│   ├── buscar_camara.py            # Escanea índices de cámara disponibles (0..4)
│   ├── crear_dataset_local.py      # Recolector con seguimiento de contornos para datasets/local
│   ├── train_local.py              # Entrenamiento MobileNetV2 + Data Augmentation (datasets/train)
│   └── entrenar_modelo_dinamico.py # Entrenamiento MobileNetV2 + Data Augmentation (datasets/local)
├── tests/
│   └── test_clasificador.py        # Pruebas unitarias (etiquetas, mapeo, CSV e inferencia)
├── reports/
│   ├── reporte_dinamico.png        # Gráfica de precisión (entrenamiento/validación) en banda real
│   └── reporte_entrenamiento.png   # Gráfica de precisión (entrenamiento/validación) dataset amplio
└── registros/                      # Bitácoras CSV generadas por cada sesión de clasificación
```

> **Nota sobre datasets:** La carpeta `datasets/` se excluye en `.gitignore` por su peso (~345 MB de imágenes). Puedes generar tu propio dataset local en banda ejecutando `python scripts/crear_dataset_local.py`.

---

## 🚀 Instalación y Uso

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/monroyyy/clasificador-limones-ia-esp32.git
   cd clasificador-limones-ia-esp32
   ```

2. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verificar el índice de cámara (opcional):**
   ```bash
   python scripts/buscar_camara.py
   ```
   Si tu cámara está en otro índice o tu ESP32 en otro puerto COM, ajusta `CAMERA_INDEX` y `SERIAL_PORT` al inicio de [`clasificador.py`](clasificador.py).

4. **Ejecutar el clasificador:**
   ```bash
   python clasificador.py
   ```
   *(Si el ESP32 no está conectado en `COM3`, el sistema inicia automáticamente en **modo simulación** para probar cámara, modelo e interfaz.)*

5. **Ejecutar las pruebas unitarias:**
   ```bash
   python -m unittest discover -s tests -v
   ```

---

## 👥 Créditos

- **Jorge Monroy Peña** — Líder del proyecto, arquitectura de software, entrenamiento de modelos, interfaz gráfica, integración PC–ESP32 y construcción del prototipo.
- **Edgar Rodríguez Rodríguez** & **Diana Laura Pérez Toribio** — Colaboradores del proyecto de investigación.
- **Asesor:** Dr. Everardo Efrén Granda Gutiérrez — *Gestión de Proyectos de Investigación*, Centro Universitario UAEM Atlacomulco.

---

## 📄 Licencia

Este proyecto se distribuye bajo la licencia **MIT**. Consulta el archivo [LICENSE](LICENSE) para más detalles.
