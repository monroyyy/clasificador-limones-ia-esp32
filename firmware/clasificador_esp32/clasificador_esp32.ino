#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver();

// --- Límites de los clasificadores ---
const int S1_MIN = 320; const int S1_MAX = 450;
const int S2_MIN = 415; const int S2_MAX = 500;

// --- Límites del Dispensador (Servo 3) ---
const int S3_HOME = 600;
const int S3_ACTIVO = 500;

void setup() {
  Serial.begin(115200);
  pwm.begin();
  pwm.setPWMFreq(50);

  // Posición inicial (Home) para dejar la banda libre al encender
  pwm.setPWM(0, 0, S1_MIN);
  pwm.setPWM(1, 0, S2_MIN);
  pwm.setPWM(2, 0, S3_HOME); // El dispensador inicia retraído
}

void loop() {
  if (Serial.available() > 0) {
    char comando = Serial.read();

    if (comando == '1') {
      // Abre Servo 1 (Limón Dañado)
      pwm.setPWM(0, 0, S1_MAX);

    } else if (comando == '2') {
      // Abre Servo 2 (Limón Maduro)
      pwm.setPWM(1, 0, S2_MAX);

    } else if (comando == '3') {
      // --- LÓGICA DEL DISPENSADOR (Servo 3) ---
      pwm.setPWM(2, 0, S3_ACTIVO); // Sale el gatillo
      delay(600);                  // Tiempo para que el motor reaccione físicamente
      pwm.setPWM(2, 0, S3_HOME);   // Regresa el gatillo

    } else if (comando == '0') {
      // Cierre global / Liberar banda
      pwm.setPWM(0, 0, S1_MIN);
      pwm.setPWM(1, 0, S2_MIN);
    }
  }
}
