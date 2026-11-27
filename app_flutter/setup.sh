#!/usr/bin/env bash
# Prepara la app de Flutter (ejecutar una vez, ya con Flutter instalado):
#   cd app_flutter && bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

# 1. Genera las carpetas android/ e ios/ sin tocar lib/ ni pubspec.yaml
flutter create --org com.facelab --project-name face_lab --platforms=android,ios .

# 2. Dependencias (versiones actuales)
flutter pub add material_ui http image image_picker google_mlkit_face_detection
flutter pub add dev:flutter_lints

# 3. Permisos
python3 - <<'PY'
import pathlib, re

# Android: internet + permitir http (para probar contra Kubernetes local)
m = pathlib.Path('android/app/src/main/AndroidManifest.xml')
s = m.read_text()
if 'android.permission.INTERNET' not in s:
    s = s.replace('<application', '<uses-permission android:name="android.permission.INTERNET"/>\n    <application', 1)
if 'usesCleartextTraffic' not in s:
    s = s.replace('<application', '<application\n        android:usesCleartextTraffic="true"', 1)
m.write_text(s)

# iOS: textos de permiso para cámara y galería + http local
p = pathlib.Path('ios/Runner/Info.plist')
s = p.read_text()
extra = {
    'NSCameraUsageDescription': 'Se usa la cámara para tomar la foto del rostro a reconocer.',
    'NSPhotoLibraryUsageDescription': 'Se usa la galería para elegir una foto del rostro a reconocer.',
}
for k, v in extra.items():
    if k not in s:
        s = s.replace('<dict>', f'<dict>\n\t<key>{k}</key>\n\t<string>{v}</string>', 1)
if 'NSAppTransportSecurity' not in s:
    s = s.replace('<dict>', '<dict>\n\t<key>NSAppTransportSecurity</key>\n\t<dict>\n\t\t<key>NSAllowsArbitraryLoads</key>\n\t\t<true/>\n\t</dict>', 1)
p.write_text(s)
print('Permisos configurados (Android e iOS)')
PY

# 4. ML Kit en iOS requiere iOS 15.5 o superior
if [ -f ios/Podfile ]; then
  sed -i.bak -E "s/^#? *platform :ios.*/platform :ios, '15.5'/" ios/Podfile && rm -f ios/Podfile.bak
fi

flutter pub get
echo
echo "Listo. Conecta tu celular y ejecuta:  flutter run"
echo "APK para instalar en Android:        flutter build apk --release"
