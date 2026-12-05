import cv2

print("Escaneando puertos de video disponibles...")

puertos_abiertos = []
for i in range(5): # Escanea los primeros 5 puertos
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"¡Éxito! Cámara detectada en el puerto: {i}")
            puertos_abiertos.append(i)
        cap.release()
    else:
        print(f"Puerto {i} vacío o inaccesible.")

print(f"\nResumen: Los puertos que puedes usar en tu código son {puertos_abiertos}")