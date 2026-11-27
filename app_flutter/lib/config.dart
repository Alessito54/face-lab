// URL del modelo publicado en Okteto. Cámbiala por la tuya después del deploy:
//   https://rostros-service-<namespace>.cloud.okteto.net/v1/models/rostros:predict
// Para probar contra Kubernetes local (kind) desde el celular en la misma red Wi-Fi:
//   http://<IP-de-tu-Mac>:8551/v1/models/rostros:predict
const String serverUrlPorDefecto =
    'https://rostros-service-NAMESPACE.cloud.okteto.net/v1/models/rostros:predict';

// Debajo de esta confianza la app avisa que puede ser alguien desconocido.
const double umbralConfianza = 0.60;

// Tamaño de entrada del modelo (igual que entrenamiento.py).
const int tamano = 150;
