// URL del modelo publicado en Render (servidor TFLite con la misma API que TF Serving).
// El plan gratis se duerme a los 15 min sin uso: la primera petición puede tardar ~1 min.
// Para probar contra Kubernetes local (kind) desde el celular en la misma red Wi-Fi:
//   http://<IP-de-tu-Mac>:8551/v1/models/rostros:predict
const String serverUrlPorDefecto =
    'https://face-lab-9sdr.onrender.com/v1/models/rostros:predict';

// Debajo de esta confianza la app avisa que puede ser alguien desconocido.
const double umbralConfianza = 0.60;

// Tamaño de entrada del modelo (igual que entrenamiento.py).
const int tamano = 150;

// Margen alrededor de la cara detectada (25% por lado), igual que MARGEN en recorte.py.
// El modelo se entrena con este recorte: si lo cambias, cámbialo en los dos lados.
const double margenRostro = 0.25;
