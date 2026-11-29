# face-lab: Reconocimiento de rostros con ResNet + Kubernetes + Okteto + Flutter

Proyecto final de Computer Vision. Basado en [IABunnies](https://github.com/JazaeloG/IABunnies) y en el documento del curso `modelops_devops.docx`.

| Rúbrica | Dónde está |
|---|---|
| Computer Vision con ResNet (40) | `entrenamiento.py` (ResNet50V2, transfer learning) |
| Kubernetes local, 1 o más nodos (10) | `k8s-local/` (kind, 3 nodos) |
| URL de Okteto con el modelo publicado (10) | `.github/workflows/modelops.yml` + `manifests/` |
| Cliente Flutter: predicción con Id (10) y con nombre (10) | `app_flutter/` |

```
captura.py ──► data/<Persona>/*.jpg ──► entrenamiento.py ──► rostros/1 (SavedModel)
                                                              │
                     git push ──► GitHub Actions ──► Docker Hub ──► Okteto (TF Serving)
                                                                        ▲
                                         app Flutter (foto ► cara ► 150x150) ┘  → Id + nombre
```

**Contrato del modelo:** entrada `[N,150,150,3]` RGB con valores 0-255. Salida: 5 probabilidades.
`Id = argmax`, `nombre = clases[Id]`. Las clases van en orden alfabético de las carpetas de `data/`.

---

## 1. Entorno
```bash
cd ~/face-lab
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 2. Capturar las fotos (5 personas)
El nombre de la carpeta es el nombre que mostrará la app. Escríbelo sin espacios ni acentos.
```bash
python captura.py Ana
python captura.py Maria
# ... una vez por persona, 300 fotos cada una
```
**Opción B (recomendada): con un video del iPhone.** Es la misma cámara que usa la app. Pasa el video a la Mac (AirDrop) y ejecuta:
```bash
python extraer_video.py Ana video_ana.mov                 # unas 300-500 caras recortadas
python extraer_video.py Ana video_luz_dia.mov video_noche.mov
python extraer_video.py Ana Dataset/Ana/                  # carpeta con fotos (HEIC/JPG/PNG) y videos juntos
```
Graba 40-60 s girando la cabeza despacio y cambiando gestos; mejor 2 o 3 videos con luz distinta.
Al final revisa `data/Ana/` y borra las que no sirvan.

En la webcam, mueve un poco la cabeza, cambia de gesto y, si puedes, de iluminación. Mientras más variadas sean las fotos, mejor reconoce.
La primera vez, la Mac va a pedir permiso de cámara para la Terminal.

## 3. Entrenar
```bash
python entrenamiento.py --clase0 Ana   # ResNet50V2; Ana = Id 0 (el profesor pide que la clase 0 sean ustedes)
python entrenamiento.py --fine-tune   # opcional, si la precisión sale baja
python entrenamiento.py --modelo cnn  # la CNN de la diapositiva, por si la piden
```
Genera `rostros/1/` (para TF Serving), `clases.json` y `app_flutter/lib/clases.dart`.
Al final imprime la precisión en validación, es decir, con fotos que el modelo no vio.

## 4. Probar con Docker
```bash
# Mac Apple Silicon (la imagen oficial truena con "Illegal instruction"):
docker build --build-arg BASE_IMAGE=emacski/tensorflow-serving:latest -t rostros:local .
docker run -d --name rostros -p 8501:8501 rostros:local
curl http://localhost:8501/v1/models/rostros          # "state": "AVAILABLE"
python cliente.py data/Ana/rostro_0.jpg        # Id, Nombre, Confianza
docker rm -f rostros
```

## 5. Kubernetes local (kind, 3 nodos)
```bash
kind create cluster --config k8s-local/kind-config.yml
kind load docker-image rostros:local --name face-lab
kubectl apply -f k8s-local/rostros-local.yml
kubectl get nodes          # 3 nodos
kubectl get pods -o wide   # 2 réplicas repartidas en los workers
curl http://localhost:8551/v1/models/rostros
SERVER_URL=http://localhost:8551/v1/models/rostros:predict python cliente.py data/Ana/rostro_0.jpg
```
Para borrarlo: `kind delete cluster --name face-lab`.

## 6. Modelo público en Render (gratis)
Okteto ya no acepta correo personal, así que el modelo público va en **Render** con un servidor ligero (TFLite) que expone **la misma API que TF Serving**.
```bash
# Probar en local (desde la raíz del repo)
docker build -f render/Dockerfile -t rostros-render .
docker run -d --name rostros-render -p 8540:8501 rostros-render
SERVER_URL=http://localhost:8540/v1/models/rostros:predict python cliente.py data/Ana/IMG_0001.jpg
```
En Render: **New → Blueprint →** elegir el repo de GitHub (usa `render.yaml`). La URL queda así:
`https://<servicio>.onrender.com/v1/models/rostros:predict`. El plan gratis se duerme a los 15 min: ábrela antes de usarla.

## 6b. GitHub Actions + Docker Hub (+ Okteto opcional)
1. Crea el repo **público** `face-lab` en GitHub y sube el código. Las fotos (`data/`) **no** se suben: están en `.gitignore`. El modelo `rostros/1` sí se sube (pesa unos 90 MB).
2. En Docker Hub crea un *Personal access token* (Account settings → Personal access tokens).
3. En Okteto crea un *Personal Access Token* y anota tu namespace.
4. En GitHub, en Settings → Secrets and variables → Actions, agrega:
   | Secret | Valor |
   |---|---|
   | `DOCKER_USER` | `alessandro117` |
   | `DOCKER_PASSWORD` | el token de Docker Hub |
   | `OKTETO_TOKEN` | el token de Okteto |
   | `OKTETO_NAMESPACE` | tu namespace de Okteto |
5. Cada `git push` a `main` construye la imagen `alessandro117/tensorflow-rostros:<sha>` y la despliega.
   La URL queda así:
   `https://rostros-service-<namespace>.cloud.okteto.net/v1/models/rostros:predict`
   La URL exacta aparece en Okteto, en *Endpoints*.

## 7. App Flutter (en el celular)
1. Instala Flutter (https://docs.flutter.dev/get-started/install/macos) y Android Studio (incluye el SDK de Android).
   Para iPhone necesitas Xcode completo.
2. Prepara la app (solo una vez):
   ```bash
   cd app_flutter
   bash setup.sh
   ```
3. Pon tu URL de Okteto en `lib/config.dart`. También se puede cambiar dentro de la app.
4. Conecta el celular (Android con *Depuración USB* activada) y ejecuta:
   ```bash
   flutter run                  # o: flutter build apk --release
   ```
La app toma la foto, detecta la cara con ML Kit, la recorta a 150×150, la manda a TF Serving y muestra **Id**, **Nombre**, confianza y las probabilidades de cada persona.

> Cada vez que reentrenes: vuelve a hacer push (para actualizar Okteto) y recompila la app, porque `clases.dart` cambia.
