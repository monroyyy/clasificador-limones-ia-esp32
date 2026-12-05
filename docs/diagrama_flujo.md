# Diagrama de Flujo del Sistema

Este diagrama refleja la lógica exacta implementada en [`clasificador.py`](../clasificador.py), reemplazando la versión preliminar del protocolo de investigación (que contemplaba un botón `Reset` inexistente en la interfaz final y omitía la confirmación multiframe y el control de tiempos de los actuadores).

```mermaid
flowchart TD
    A([Inicio]) --> B[Inicializar ESP32 COM3 115200, Modelo Keras, Cámara y CSV]
    B --> C{Estado == DETENIDO<br/>¿Presionó ▶ INICIAR?}
    C -- NO --> D[Esperar evento<br/>o ⏹ TERMINAR]
    C -- SÍ --> E[Estado = PLAY<br/>Registrar 'INICIO DE PRODUCCIÓN' en CSV]

    E --> F[Capturar frame de cámara<br/>Preprocesar 224x224 e inferir clase]
    F --> G{¿servo_ocupado == False y<br/>tiempo > 6.0s desde último disparo?}
    G -- SÍ --> H[Enviar b'3' al ESP32<br/>Activar dispensador]
    G -- NO --> I{¿servo_ocupado == True?}
    H --> I

    I -- SÍ --> J[Control de tiempos:<br/>• t >= +2.0s: enviar b'1' o b'2'<br/>• t >= +12.0s: enviar b'0' y liberar]
    I -- NO --> K{¿Confianza > 85% y clase != 'nulo'<br/>durante 8 frames consecutivos?}

    K -- NO --> L[Reiniciar consecutivos = 0]
    K -- SÍ --> M[Incrementar contador de clase y Total<br/>Actualizar UI y registrar en CSV]

    M --> N1[LIMÓN VERDE<br/>Sin comando a servo<br/>Sigue recto a caja Verde<br/>Cooldown de conteo: 3.0s]
    M --> N2[LIMÓN DAÑADO<br/>Programar b'1' al ESP32<br/>+2.0s espera, +10.0s abierto<br/>servo_ocupado = True]
    M --> N3[LIMÓN MADURO<br/>Programar b'2' al ESP32<br/>+2.0s espera, +10.0s abierto<br/>servo_ocupado = True]

    J --> O{¿Presionó ⏸ DETENER<br/>o ⏹ TERMINAR?}
    L --> O
    N1 --> O
    N2 --> O
    N3 --> O

    O -- NO --> F
    O -- SÍ --> P[Enviar b'0' cerrar servos y reiniciar ciclo<br/>DETENER: volver a espera<br/>TERMINAR: liberar cámara/serial y salir]
```

## Versión gráfica

![Diagrama de Flujo del Sistema](assets/diagrama_flujo.png)
