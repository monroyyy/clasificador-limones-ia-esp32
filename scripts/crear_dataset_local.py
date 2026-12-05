import os

import cv2

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(PROJECT_DIR, "datasets", "local")
CLASES = ["verde", "maduro", "podrido", "fondo_vacio"]
CAMERA_INDEX = 1


def contar_existentes(directorio: str) -> int:
    """Cuenta archivos existentes para no sobrescribir capturas previas."""
    if not os.path.exists(directorio):
        return 0
    return len([f for f in os.listdir(directorio) if os.path.isfile(os.path.join(directorio, f))])


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir la cámara en el índice {CAMERA_INDEX}.")
        return

    contadores = {}
    for clase in CLASES:
        ruta_clase = os.path.join(BASE_DIR, clase)
        os.makedirs(ruta_clase, exist_ok=True)
        contadores[clase] = contar_existentes(ruta_clase)

    print("\n=== RECOLECTOR DE DATOS CON RASTREO DINÁMICO ===")
    print("El recuadro perseguirá automáticamente al limón.")
    print("[V] VERDE  |  [M] MADURO  |  [P] PODRIDO  |  [F] FONDO VACÍO")
    print("[Q] Salir")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        roi_redimensionado = None

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        desenfoque = cv2.GaussianBlur(gris, (11, 11), 0)
        _, umbral = cv2.threshold(desenfoque, 60, 255, cv2.THRESH_BINARY)
        contornos, _ = cv2.findContours(umbral, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contorno in contornos:
            if cv2.contourArea(contorno) > 4000:
                x, y, w, h = cv2.boundingRect(contorno)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
                roi_original = frame[y : y + h, x : x + w]
                if roi_original.size > 0:
                    roi_redimensionado = cv2.resize(roi_original, (224, 224))

        texto = (
            f"V:{contadores['verde']}  M:{contadores['maduro']}  "
            f"P:{contadores['podrido']}  F:{contadores['fondo_vacio']}"
        )
        cv2.putText(frame, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow("Radar de Entrenamiento", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        if key == ord("f"):
            fondo = cv2.resize(frame, (224, 224))
            ruta = os.path.join(BASE_DIR, "fondo_vacio", f"fondo_vacio_{contadores['fondo_vacio']}.jpg")
            cv2.imwrite(ruta, fondo)
            contadores["fondo_vacio"] += 1
            print(f"Fondo guardado: #{contadores['fondo_vacio']}")
            continue

        if roi_redimensionado is not None:
            label = None
            if key == ord("v"):
                label = "verde"
            elif key == ord("m"):
                label = "maduro"
            elif key == ord("p"):
                label = "podrido"

            if label:
                ruta = os.path.join(BASE_DIR, label, f"{label}_{contadores[label]}.jpg")
                cv2.imwrite(ruta, roi_redimensionado)
                contadores[label] += 1
                print(f"Foto recortada guardada: {label.upper()} #{contadores[label]}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
