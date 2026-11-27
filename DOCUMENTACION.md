# face-lab: documentación del proyecto

> Última actualización: 2026-11-26
> Para los pasos de uso (comandos), ver [README.md](README.md). Este archivo explica **qué se hizo, por qué y qué falta**.

---

## 1. Qué pide el proyecto

Proyecto final de Computer Vision. Se entrega el día del examen ordinario.

| Rúbrica | Puntos | Estado |
|---|---|---|
| Proyecto Computer Vision (ResNet) | 40 | Código listo y probado con datos sintéticos. **Faltan las fotos reales** |
| Kubernetes local con 1 o más nodos | 10 | Manifiestos listos (`k8s-local/`). **Sin probar** |
| URL de okteto.com con el modelo publicado | 10 | Workflow listo. **Falta el repo, los secrets y la cuenta de Okteto** |
| Cliente (Flutter): predicción con Id | 10 | App instalada en el iPhone (release) y abre. **Falta la URL de Okteto para que prediga** |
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
- **Orden de las clases:** alfabético según las carpetas de `data/`, que es lo que hace `image_dataset_from_directory`. Lo usan `clases.json` (cliente Python) y `app_flutter/lib/clases.dart` (Flutter). Los dos los regenera `entrenamiento.py`.

---

## 3. Archivos

| Archivo | Qué hace |
|---|---|
| `captura.py` | Webcam + Haar Cascade → recortes de 150×150 a color en `data/<Nombre>/`. Si la carpeta ya existe, agrega fotos. Uso: `python captura.py Nombre [--fotos 300]` |
| `entrenamiento.py` | `--modelo resnet` (default, ResNet50V2 congelada + Dense) o `--modelo cnn` (la de la diapositiva). Validación 80/20, aumento de datos, EarlyStopping, `--fine-tune` opcional. Exporta `rostros/1/`, `clases.json` y `clases.dart` |
| `cliente.py` | Cliente Python para TF Serving: recorta la cara y muestra Id, nombre, confianza y latencia. `SERVER_URL` se configura por variable de entorno |
| `Dockerfile` | TF Serving + modelo. `BASE_IMAGE` se puede cambiar (en Mac arm64 se usa emacski) |
| `k8s-local/kind-config.yml` | Cluster kind `face-lab` con 3 nodos (1 control-plane + 2 workers). NodePort 30851 → `localhost:8551` |
| `k8s-local/rostros-local.yml` | Deployment con 2 réplicas (imagen `rostros:local`, `imagePullPolicy: Never`) + Service NodePort |
| `manifests/rostros_k8s.yml` | Manifiesto para Okteto, con placeholders `{model_name}`, `{docker_user}` y `{github.sha}` que llena el workflow |
| `okteto.yml` | `kubectl apply -f manifests` (formato del curso) |
| `.github/workflows/modelops.yml` | Push a `main` → imagen con `docker commit` → push a Docker Hub → deploy con Okteto CLI + kubectl |
| `app_flutter/` | App móvil. `lib/main.dart` (UI + ML Kit + HTTP), `lib/config.dart` (URL y umbral), `lib/clases.dart` (generado), `setup.sh` (genera android/ios, dependencias y permisos) |

---

## 4. Decisiones tomadas y por qué

1. **ResNet en vez de la CNN de la diapositiva.** La rúbrica dice "(Resnet)" y vale 40 puntos. La diapositiva dice "use this model" (la CNN de IABunnies). Usamos **ResNet50V2 con transfer learning** y dejamos la CNN como `--modelo cnn`. Las dos tienen el mismo contrato, así que cambiar entre ellas no rompe nada. *Pendiente: confirmar con el profesor.*
2. **Entrada RGB de 150×150 en vez de gris.** ResNet necesita 3 canales. La CNN también se cambió a RGB para mantener un solo contrato.
3. **Se exporta con `tf.saved_model.save`, no con `model.export()`.** `model.export` (Keras 3) guarda los pesos dos veces: **180 MB**, más que el límite de 100 MB de GitHub. Con `tf.saved_model.save` y firma explícita pesa **unos 90 MB**.
4. **`opencv-python==4.14.0.94`.** OpenCV 5.x quitó `cv2.CascadeClassifier` (Haar), que usan `captura.py` y `cliente.py`.
5. **TF Serving en la Mac:** `tensorflow/serving` es solo amd64 y truena con `Illegal instruction` en Apple Silicon. Localmente se usa `emacski/tensorflow-serving:latest`. En GitHub Actions (amd64) se usa la oficial.
6. **El recorte de la cara se hace en el cliente.** El modelo se entrena con caras recortadas; una foto completa da basura. En Python se recorta con Haar y en Flutter con ML Kit (`google_mlkit_face_detection`), en cuadrado alrededor de la cara.
7. **Las fotos no se suben a GitHub** (`data/` está en `.gitignore`): son datos personales. Solo se sube el modelo entrenado `rostros/1/`. El workflow no entrena, solo empaqueta y despliega.
8. **App nativa móvil (no web).** Así no hay problema de CORS con TF Serving. La app se llama directo contra Okteto.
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

## 6. Qué falta (en orden)

- [ ] **Confirmar con el profesor** si es ResNet o la CNN de la diapositiva.
- [ ] **Capturar las fotos de las 5 personas.** Todavía no hay nombres ni fotos: `python captura.py <Nombre>`, unas 300 por persona.
- [ ] **Entrenar con las fotos reales** (`python entrenamiento.py`) y revisar la precisión por persona. Si sale baja, usar `--fine-tune` o tomar más fotos variadas.
- [ ] **Probar TF Serving en Docker local** con la imagen emacski y `cliente.py` (paso 4 del README). No se ha probado: no está verificado que emacski, que es vieja, cargue un SavedModel de TF 2.21. Si falla, probar `--platform linux/amd64` con la oficial o buscar otra imagen arm64.
- [ ] **Kubernetes local:** `kind create cluster --config k8s-local/kind-config.yml`, cargar la imagen, aplicar y probar en `localhost:8551`. Ya existe otro cluster kind `red-gps` de otro proyecto: **no tocarlo**.
- [ ] **Crear el repo público `face-lab`** en GitHub (cuenta `Alessito54`) y subir el código junto con `rostros/1/`.
- [ ] **Secrets en GitHub:** `DOCKER_USER=alessandro117`, `DOCKER_PASSWORD` (token de Docker Hub), `OKTETO_TOKEN`, `OKTETO_NAMESPACE` y, opcional, `OKTETO_URL`.
- [ ] **Verificar la cuenta de Okteto.** Su plan gratuito cambió en los últimos años; si `cloud.okteto.com` ya no da namespace gratis, hablar con el profesor.
- [ ] Revisar que el workflow corra en verde y anotar la **URL pública** (Okteto → Endpoints).
- [ ] **Flutter:** poner la URL real de Okteto en `lib/config.dart`, regenerar `clases.dart` (lo hace el entrenamiento) y reinstalar con `flutter build ios --release` + `xcrun devicectl device install app` (ver sección 7). Probar con las 5 personas.
- [ ] **Reinstalar cada 7 días:** con una cuenta gratuita de Apple, el perfil expira y la app deja de abrir. Reinstalar justo antes de la entrega.
- [ ] Probar la app con las 5 personas y tomar capturas para la entrega.

## 7. Entorno de desarrollo

- macOS en Apple Silicon (arm64), Docker (colima), kind, kubectl.
- Python 3.13: TensorFlow 2.21, Keras 3.15, OpenCV 4.14 (ver `requirements.txt`).
- Flutter 3.50 + Xcode (el cliente se probó en un iPhone). En Flutter 3.50, Material se importa como `package:material_ui/material_ui.dart`.
- En Mac arm64 la imagen oficial `tensorflow/serving` truena: se usa `emacski/tensorflow-serving` localmente.
- iOS con cuenta gratuita de Apple: la app se firma por 7 días; después hay que reinstalarla (`flutter build ios --release` + `xcrun devicectl device install app --device <id> build/ios/iphoneos/Runner.app`). Los builds debug no abren desde el ícono en iOS 14+.
