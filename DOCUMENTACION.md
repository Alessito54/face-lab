# face-lab: documentación del proyecto

> Última actualización: 2026-12-01
> Para los pasos de uso (comandos), ver [README.md](README.md). Este archivo explica **qué se hizo, por qué y qué falta**.

---

## 1. Qué pide el proyecto

Proyecto final de Computer Vision. Se entrega el día del examen ordinario.

| Rúbrica | Puntos | Estado |
|---|---|---|
| Proyecto Computer Vision (ResNet) | 40 | Código listo y probado con datos sintéticos. **Faltan las fotos reales** |
| Kubernetes local con 1 o más nodos | 10 | **Hecho:** cluster kind `face-lab` de 3 nodos con TF Serving, probado en `localhost:8551` |
| URL de okteto.com con el modelo publicado | 10 | **Okteto ya no acepta correo personal.** Publicado en **Render**: `https://face-lab-9sdr.onrender.com/v1/models/rostros:predict` (misma API que TF Serving). **Avisar al profesor** |
| Cliente (Flutter): predicción con Id | 10 | App release instalada en el iPhone, apuntando a Render. **Falta probarla con las 5 personas** |
| Cliente (Flutter): predicción con nombre | 10 | Igual que el anterior |

Material del profesor:
- Diapositivas "final → face lab": usar el modelo de https://github.com/JazaeloG/IABunnies/blob/master/Entrenamiento.py
- "Github Actions with tensorflow": https://github.com/adsoftsito/tecnologias-construccion/blob/main/modelops_devops.docx.
  Describe esta cadena: SavedModel → `tensorflow/serving` + `docker cp` + `docker commit` → Docker Hub → manifiesto k8s → Okteto → cliente con POST `{"instances": [...]}`.

---

## 2. Arquitectura

```
captura.py ─► data/<Persona>/*.jpg ─► entrenamiento.py ─► rostros/1/ (SavedModel) + clases.json + app_flutter/lib/clases.dart
                                                               │
            git push main ─► GitHub Actions ─► Docker Hub (alessandro117/tensorflow-rostros:<sha>) ─► Okteto (TF Serving :8501)
                                                                                                          ▲
                          App Flutter: foto ─► ML Kit detecta cara ─► recorte 150x150 RGB ─► POST ──────────┘ ─► Id + nombre
```

### Contrato del modelo (no romperlo)
- **Nombre del modelo en TF Serving:** `rostros`. Endpoint: `/v1/models/rostros:predict`.
- **Entrada:** `imagen`, float32 `[N, 150, 150, 3]`, **RGB con valores 0-255**. El escalado va dentro del modelo.
- **Salida:** `output_0`, float32 `[N, num_personas]` con probabilidades (softmax).
- **Id** = `argmax(salida)`. **Nombre** = `clases[Id]`.
- **Recorte de la cara:** cuadrado centrado en la cara con 25% de margen por lado (`recorte.MARGEN` = `margenRostro` en Flutter). El dataset y los clientes **tienen que usar el mismo recorte**.
- **Orden de las clases:** alfabético según las carpetas de `data/`, que es lo que hace `image_dataset_from_directory`. Lo usan `clases.json` (cliente Python) y `app_flutter/lib/clases.dart` (Flutter). Los dos los regenera `entrenamiento.py`.

---

## 3. Archivos

| Archivo | Qué hace |
|---|---|
| `captura.py` | Webcam + Haar Cascade → recortes de 150×150 a color en `data/<Nombre>/`. Si la carpeta ya existe, agrega fotos. Uso: `python captura.py Nombre [--fotos 300]` |
| `entrenamiento.py` | **Misma estructura que `app-flowers.py`** del curso (cv2 + `pandas.get_dummies` + shuffle + `keras.Sequential` + `Adam(0.001)` + predicción de prueba). Cambios para caras: `data/`, solo `rostro_*.jpg`, 150×150 RGB 0-255, ResNet50V2 congelada + Dense(128, tanh) + Dense(softmax), 10 épocas con `validation_split=0.2`, exportación compacta en vez de `model.export()`, y genera `rostros.tflite`, `clases.json` y `clases.dart`. Id = orden alfabético de `data/` |
| `extraer_video.py` | Saca caras de videos y fotos (HEIC del iPhone vía `sips`, JPG, PNG; acepta carpetas con ambos): un fotograma cada 0.15 s, Haar, descarta casi duplicados, `--rotar 90/180/270` para videos acostados, guarda en `data/<Nombre>/`. Recomendado con videos del iPhone (misma cámara que la app) |
| `recorte.py` | Detección Haar + **recorte cuadrado con margen del 25%** (cara completa: cabello, orejas, barbilla). Lo usan `captura.py`, `extraer_video.py` y `cliente.py`; la app usa el mismo margen (`margenRostro` en `config.dart`) |
| `render/servidor.py` | Servidor **ligero** (TFLite, ~176 MB de RAM) con la **misma API que TF Serving** (`GET /v1/models/rostros`, `POST /v1/models/rostros:predict`). Para Render gratis (512 MB), donde TF Serving con ResNet (~470 MB) no cabe |
| `render/Dockerfile`, `render.yaml` | Imagen `python:3.12-slim` + `ai-edge-litert` (se construye desde la raíz: `docker build -f render/Dockerfile .`). El *Blueprint* de Render ya no construye desde el repo: usa la imagen `alessandro117/face-lab-render` de Docker Hub (`runtime: image`, plan free, health check `/v1/models/rostros`) |
| `rostros.tflite` | El mismo modelo ResNet en TFLite float16 (47 MB), generado por `entrenamiento.py`. Mismas predicciones que el SavedModel (100/100 iguales, diferencia < 0.001) |
| `cliente.py` | Cliente Python para TF Serving: recorta la cara y muestra Id, nombre, confianza y latencia. `SERVER_URL` se configura por variable de entorno |
| `Dockerfile` | TF Serving + modelo. `BASE_IMAGE` se puede cambiar (en Mac arm64 se usa emacski) |
| `k8s-local/kind-config.yml` | Cluster kind `face-lab` con 3 nodos (1 control-plane + 2 workers). NodePort 30851 → `localhost:8551` |
| `k8s-local/rostros-local.yml` | Deployment con 2 réplicas (imagen `rostros:local`, `imagePullPolicy: Never`) + Service NodePort |
| `manifests/rostros_k8s.yml` | Manifiesto para Okteto, con placeholders `{model_name}`, `{docker_user}` y `{github.sha}` que llena el workflow |
| `okteto.yml` | `kubectl apply -f manifests` (formato del curso) |
| `.github/workflows/modelops.yml` | Push a `main` que cambie el modelo (`rostros/**`, `rostros.tflite`, `clases.json`, Dockerfiles) → construye y sube a Docker Hub `tensorflow-rostros` (TF Serving) y `face-lab-render` (TFLite), con tags `latest` y `<sha>` → llama al Deploy Hook de Render con la imagen del commit → Okteto opcional |
| `app_flutter/` | App móvil. `lib/main.dart` (UI + ML Kit + HTTP), `lib/config.dart` (URL y umbral), `lib/clases.dart` (generado), `setup.sh` (genera android/ios, dependencias y permisos) |

---

## 4. Decisiones tomadas y por qué

1. **ResNet en vez de la CNN de la diapositiva.** La rúbrica dice "(Resnet)" y vale 40 puntos. La diapositiva dice "use this model" (la CNN de IABunnies). Usamos **ResNet50V2 con transfer learning** El script sigue la estructura de `app-flowers.py` (la actividad es cambiar flores por caras); la opción `--modelo cnn` se quitó el 2026-12-01. *Pendiente: confirmar con el profesor.*
2. **Entrada RGB de 150×150 en vez de gris.** ResNet necesita 3 canales. La CNN también se cambió a RGB para mantener un solo contrato.
3. **Exportación "compacta compatible".** `model.export()` (Keras 3) funciona en TF Serving pero guarda los pesos dos veces (**180 MB**, más que el límite de 100 MB de GitHub). `tf.saved_model.save(model)` pesa 90 MB, pero **TF Serving falla al predecir** (`Could not find variable ...`). La solución (en `entrenamiento.py`) es guardar un `tf.Module` con solo la función `serve` y `_all_variables = concrete_function.variables`: **90 MB y funciona en TF Serving**. También se guarda `rostros.keras` (fuera de git) para re-exportar sin reentrenar.
4. **`opencv-python==4.14.0.94`.** OpenCV 5.x quitó `cv2.CascadeClassifier` (Haar), que usan `captura.py` y `cliente.py`.
5. **TF Serving en la Mac:** `tensorflow/serving` es solo amd64 y truena con `Illegal instruction` en Apple Silicon. Localmente se usa `emacski/tensorflow-serving:latest`. En GitHub Actions (amd64) se usa la oficial.
6. **El recorte de la cara se hace en el cliente.** El modelo se entrena con caras recortadas; una foto completa da basura. En Python se recorta con Haar y en Flutter con ML Kit (`google_mlkit_face_detection`), en cuadrado alrededor de la cara.
7. **Las fotos no se suben a GitHub** (`data/` está en `.gitignore`): son datos personales. Solo se sube el modelo entrenado `rostros/1/`. El workflow no entrena, solo empaqueta y despliega.
8. **App nativa móvil (no web).** Así no hay problema de CORS con TF Serving. La app se llama directo contra Okteto.
10. **Hosting público:** Okteto pide correo de empresa; Hugging Face Spaces (Docker) ahora requiere PRO (402 Payment Required); Render gratis tiene 512 MB y TF Serving con ResNet usa ~470 MB. Se eligió **Render + servidor TFLite** con la misma API, así que la app no cambia. Kubernetes local sigue usando TF Serving, como en el curso.
9. **Workflow modernizado respecto al curso:** `actions/checkout@v4`, `docker login --password-stdin` con token, y Okteto CLI (`okteto context use` + `okteto kubeconfig` + `kubectl apply`) en vez de `okteto/actions/deploy@v1`, que está descontinuado.

---

## 5. Qué ya se probó

- Entrenamiento con ResNet y con la CNN usando 5 clases sintéticas (círculos de colores): exportan bien, 100% de validación con 8 épocas.
- Firma del SavedModel verificada con `saved_model_cli`: `imagen [-1,150,150,3] float` → `output_0 [-1,5]`.
- `cliente.preparar()` + serialización JSON + el modelo cargado con `tf.saved_model.load` dan el Id y el nombre correctos para las 5 clases.
- Tamaño de la exportación de ResNet: unos 92 MB.
- Flutter 3.50.1 instalado; `app_flutter/setup.sh` ya se ejecutó (`android/` e `ios/` generados, permisos configurados).
- **iOS:** la app compila, se firma y está instalada en un iPhone como release.
- `flutter analyze`: sin problemas. `flutter test`: 2 tests pasan (Id = argmax, nombre = clases[Id], y la pantalla carga).

- **Dataset real (2026-11-27):** solo se entrena con `rostro_*.jpg` (recorte con margen); los originales (`IMG_*.jpg`, convertidas de HEIC, y `.MOV`) viven en la misma carpeta y se ignoran.
  | Persona | Recortes | Originales | Video |
  |---|---|---|---|
  | Alessandro | 560 | 67 fotos | 4 videos (22 + 33 + 6.5 + 25 s) |
  | Mauricio | 543 | 513 fotos | 2 videos (1.3 s + 23 s, este en baja resolución 478×850) |
  | Dany | 530 | 35 fotos | 2 videos (30 + 55 s) |
  | Daiana | 550 | 0 | 2 videos (85 + 88 s, `--cada 0.3`) |
  | Jared | 546 | 0 | 1 video (183 s, `--cada 0.33`) |
  Revisados a ojo. A Mauricio se le borraron 5 recortes falsos (oreja, nariz muy de cerca); a Dany, 3 (frente/ojo muy de cerca, borroso); a Daiana, 3 (solo ojos). Alessandro: segunda tanda con otra luz y riendo/hablando; `IMG_8935.MOV` venía girado y se procesó con `--rotar 90`. Se descartaron 15 recortes malos (pelo, borrosos).

- **Primer entrenamiento real (2026-11-28):** `python entrenamiento.py --clase0 Alessandro`, ResNet50V2, paró en la época 10 (EarlyStopping). **Validación: 99.82%** (Alessandro 99%, los demás 100%). Ids: 0 Alessandro, 1 Daiana, 2 Dany, 3 Jared, 4 Mauricio. Modelo `rostros/1/` de 92 MB. *Ojo:* la validación sale de los mismos videos que el entrenamiento (fotogramas parecidos), así que la cifra es optimista; la prueba real es con fotos nuevas desde la app.

- **Reentrenado con la exportación compatible (2026-11-28):** validación **100%**. **Probado en TF Serving (Docker local, emacski):** `AVAILABLE` y predicciones correctas con `cliente.py` para las 5 personas (95–100% de confianza, ~30–100 ms). El único fallo fue una foto de **perfil** donde Haar detectó la **oreja** (problema del detector, no del modelo).

- **Kubernetes local (2026-11-28):** kind `face-lab` (control-plane + 2 workers), 1 réplica (la VM de Colima tiene 2 GB), NodePort `localhost:8551`, predicciones correctas. Para que cupiera se **detuvieron** (no se borraron) los contenedores de `red-gps` y el de prueba `rostros`; `flowers-serving` sigue corriendo. Para reactivar red-gps: `docker start red-gps-control-plane red-gps-worker red-gps-worker2`.
- **Servidor Render probado en local:** `docker build -f render/Dockerfile -t rostros-render .`, 5/5 personas correctas, ~70 ms, 176 MB de RAM.

- **Render (2026-11-28):** repo `Alessito54/face-lab` conectado como Blueprint. `https://face-lab-9sdr.onrender.com` → `AVAILABLE`, 5/5 personas correctas desde internet (0.7–1.8 s por foto en el plan gratis). La app usa esa URL (timeout de 90 s por si Render está dormido) y está reinstalada en el iPhone.

- **Limpieza (2026-12-01):** sin comentarios ni docstrings en el código (`.py`, `.dart`, Dockerfiles, YAML, `setup.sh`). Se quitó código sin uso: CORS/`OPTIONS` y `/health` de `render/servidor.py` (la app es nativa) y el `lr` duplicado de `entrenamiento.py`. Verificado: `flutter analyze` sin problemas, `flutter test` 3/3, y el servidor de Render en Docker local reconoce bien (Jared, 99.8%).

- **`entrenamiento.py` al estilo `app-flowers.py` (2026-12-01):** 64 de las 86 líneas de flowers quedan idénticas. Reentrenado: `val_accuracy` 100% las 10 épocas, `rostros/1` de 95 MB, `rostros.tflite` de 48 MB. Probado en TF Serving (emacski) y en el servidor de Render con fotos originales no usadas en el entrenamiento: 5/5 correctas. Se quitó el aumento de datos y EarlyStopping; si en la app falla con luz o ángulos distintos, ese es el primer sospechoso. Requiere `pandas`.

## 6. Qué falta (en orden)

- [ ] **Confirmar con el profesor** si es ResNet o la CNN de la diapositiva.
- [ ] **Confirmar con el profesor** qué significa "la clase 0 son ustedes": ¿tú solo como Id 0, o todo el equipo en una carpeta? Hoy Alessandro es Id 0 por orden alfabético.
- [x] Las 5 personas tienen fotos: Alessandro, Daiana, Dany, Jared y Mauricio.
- [ ] (Opcional) Mauricio: unos 15-20 s más de video para llegar a 500 (tiene 414). (mejor con video del iPhone + `extraer_video.py`). El profesor **no permite datasets públicos**. Todavía no hay nombres ni fotos: `python captura.py <Nombre>`, unas 300 por persona.
- [x] **Entrenar con las fotos reales** (hecho, ver sección 5) (`python entrenamiento.py`) y revisar la precisión por persona. Si sale baja, tomar más fotos variadas.
- [x] **Probar TF Serving en Docker local** (funciona, ver sección 5).
- [x] **Kubernetes local** (hecho, ver sección 5).
- [x] Repo público `https://github.com/Alessito54/face-lab` (workflow en verde).
- [ ] **Secrets en GitHub:** `DOCKER_USER=alessandro117`, `DOCKER_PASSWORD` (token de Docker Hub, Read & Write) y `RENDER_DEPLOY_HOOK`. Okteto (`OKTETO_TOKEN`, `OKTETO_NAMESPACE`, `OKTETO_URL`) es opcional.
- [ ] **Render desde Docker Hub (2026-12-01):** el workflow y `render.yaml` ya están cambiados (sin probar todavía). Falta: secrets → push → que el workflow suba la imagen → en Render, servicio *Image* con `docker.io/alessandro117/face-lab-render:latest` → copiar su Deploy Hook al secret. Si la URL de Render cambia, actualizar `app_flutter/lib/config.dart` y reinstalar la app.
- Flujo después de entrenar: `python entrenamiento.py` → `git add rostros rostros.tflite clases.json app_flutter/lib/clases.dart` → commit + push → el workflow hace lo demás.
- [ ] **Avisar al profesor** que Okteto exige correo de empresa y que el modelo se publica en **Render** con la misma API.
- [x] **Render** (hecho). Referencia: render.com → New → **Blueprint** → elegir el repo (usa `render.yaml`). Anotar la URL `https://<servicio>.onrender.com/v1/models/rostros:predict`. El plan gratis se duerme a los 15 min sin uso: abrir la URL antes de la demostración.
- [ ] Revisar que el workflow de GitHub Actions corra en verde (Docker Hub opcional; los pasos de Okteto se saltan sin token).
- [ ] **Flutter:** poner la URL real de Okteto en `lib/config.dart`, regenerar `clases.dart` (lo hace el entrenamiento) y reinstalar con `flutter build ios --release` + `xcrun devicectl device install app` (ver sección 7). Probar con las 5 personas.
- [ ] **Reinstalar cada 7 días:** con una cuenta gratuita de Apple, el perfil expira y la app deja de abrir. Reinstalar justo antes de la entrega.
- [ ] Probar la app con las 5 personas y tomar capturas para la entrega.

## 7. Entorno de desarrollo

- macOS en Apple Silicon (arm64), Docker (colima), kind, kubectl.
- Python 3.13: TensorFlow 2.21, Keras 3.15, OpenCV 4.14 (ver `requirements.txt`).
- Flutter 3.50 + Xcode (el cliente se probó en un iPhone). En Flutter 3.50, Material se importa como `package:material_ui/material_ui.dart`.
- En Mac arm64 la imagen oficial `tensorflow/serving` truena: se usa `emacski/tensorflow-serving` localmente.
- iOS con cuenta gratuita de Apple: la app se firma por 7 días; después hay que reinstalarla (`flutter build ios --release` + `xcrun devicectl device install app --device <id> build/ios/iphoneos/Runner.app`). Los builds debug no abren desde el ícono en iOS 14+.
