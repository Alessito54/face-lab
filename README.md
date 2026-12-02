# face-lab: Reconocimiento de rostros + Kubernetes + Docker Hub/Render + Flutter

Proyecto final de Computer Vision. El entrenamiento es el de [IABunnies](https://github.com/JazaeloG/IABunnies) (`Entrenamiento.py`, CNN en escala de grises) y el despliegue sigue el documento del curso `modelops_devops.docx`.

| Rúbrica | Dónde está |
|---|---|
| Computer Vision (40) | `Entrenamiento.py` (CNN de IABunnies) |
| Kubernetes local, 1 o más nodos (10) | `k8s-local/` (kind, 3 nodos) |
| URL con el modelo publicado (10) | `.github/workflows/master_ci_cd.yml` → Docker Hub → Render (Okteto opcional con `manifests/k8s.yml`) |
| Cliente Flutter: predicción con Id (10) y con nombre (10) | `app_flutter/` |

```
extraccion/ ──► data/<Persona>/rostro_*.jpg ──► Entrenamiento.py ──► reconocimiento-rostro/1 (SavedModel)
                                                                        │
                        git push ──► GitHub Actions ──► Docker Hub ──► Render (TF Serving)
                                                                        ▲
                                  app Flutter (foto ► cara ► 150x150 gris) ┘  → Id + nombre
```

**Contrato del modelo:** nombre `reconocimiento-rostro`, entrada `[N,150,150,1]` en escala de grises con valores 0-1 (píxel / 255). Salida `output_0`: 5 probabilidades. `Id = argmax`, `nombre = listaPersonas[Id]` (orden alfabético).

---

## 1. Entorno
```bash
cd ~/face-lab
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

## 2. Sacar las caras (carpeta `extraccion/`)
El nombre de la carpeta es el nombre que mostrará la app. Escríbelo sin espacios ni acentos. Se corre desde la raíz del proyecto.
```bash
venv/bin/python extraccion/AlmacenarRostros.py Ana                    # webcam, 300 fotos
venv/bin/python extraccion/extraer_video.py Ana video_ana.mov         # video del iPhone (recomendado)
venv/bin/python extraccion/extraer_video.py Ana Dataset/Ana/          # carpeta con fotos (HEIC/JPG/PNG) y videos
```
Graba 40-60 s girando la cabeza despacio y cambiando gestos; mejor 2 o 3 videos con luz distinta. Al final revisa `data/Ana/` y borra las que no sirvan.

## 3. Entrenar
```bash
venv/bin/python Entrenamiento.py
```
Usa `listaPersonas` (dentro del script) y solo los recortes `data/<Persona>/rostro_*.jpg`. Genera `reconocimiento-rostro/1/`. Tarda alrededor de 1 minuto con el CPU de la Mac. Si agregas una persona, agrégala también a `listaPersonas` en `Entrenamiento.py`, `prueba.py` y `app_flutter/lib/clases.dart`.

## 4. Probar con Docker
```bash
# Mac Apple Silicon (la imagen oficial truena con "Illegal instruction"):
docker build --build-arg BASE_IMAGE=emacski/tensorflow-serving:latest -t reconocimiento-rostro:local .
docker run -d --name reconocimiento-rostro -p 8501:8501 reconocimiento-rostro:local
curl http://localhost:8501/v1/models/reconocimiento-rostro     # "state": "AVAILABLE"
venv/bin/python prueba.py                                       # usa la línea image = ... activa
venv/bin/python prueba.py data/Ana/rostro_0.jpg                 # o una foto en particular
```

## 5. Kubernetes local (kind, 3 nodos)
```bash
kind create cluster --config k8s-local/kind-config.yml
kind load docker-image reconocimiento-rostro:local --name face-lab
kubectl apply -f k8s-local/k8s-local.yml
kubectl get nodes
curl http://localhost:8551/v1/models/reconocimiento-rostro
SERVER_URL=http://localhost:8551/v1/models/reconocimiento-rostro:predict venv/bin/python prueba.py
```
Para borrarlo: `kind delete cluster --name face-lab`.

## 6. GitHub Actions → Docker Hub → Render
Secrets del repo (Settings → Secrets and variables → Actions): `DOCKER_USER`, `DOCKER_PASSWORD` (token de Docker Hub) y `RENDER_DEPLOY_HOOK`. Okteto (`OKTETO_TOKEN`, `OKTETO_NAMESPACE`) es opcional.

Cada push a `main` que cambie el modelo construye `alessandro117/reconocimiento-rostro:{latest,<sha>}`, la sube a Docker Hub y llama al Deploy Hook de Render. En Render el servicio usa *Existing Image* `docker.io/alessandro117/reconocimiento-rostro:latest`. URL:
`https://face-lab-9sdr.onrender.com/v1/models/reconocimiento-rostro:predict`. El plan gratis se duerme a los 15 min: ábrela antes de usarla.

Después de entrenar:
```bash
git add reconocimiento-rostro && git commit -m "Modelo nuevo" && git push
```

## 7. App Flutter (iPhone)
```bash
cd app_flutter
flutter build ios --release
xcrun devicectl device install app --device <id-del-iphone> build/ios/iphoneos/Runner.app
```
La app toma la foto, detecta la cara con ML Kit, la recorta a 150×150, la pasa a gris (0-1), la manda al modelo (URL fija en `lib/config.dart`) y muestra **Id**, **Nombre** y el % de cada persona.
