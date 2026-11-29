import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:http/http.dart' as http;
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';

import 'clases.dart';
import 'config.dart';

void main() => runApp(const FaceLabApp());

class FaceLabApp extends StatelessWidget {
  const FaceLabApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Face Lab',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(colorSchemeSeed: Colors.indigo, useMaterial3: true),
      home: const PaginaPrincipal(),
    );
  }
}

/// Resultado de una predicción.
class Prediccion {
  Prediccion(this.probabilidades, this.latencia)
      : id = _argmax(probabilidades);

  final List<double> probabilidades;
  final Duration latencia;
  final int id;

  String get nombre => id < clases.length ? clases[id] : 'Id $id';
  double get confianza => probabilidades[id];

  static int _argmax(List<double> v) {
    var mejor = 0;
    for (var i = 1; i < v.length; i++) {
      if (v[i] > v[mejor]) mejor = i;
    }
    return mejor;
  }
}

class PaginaPrincipal extends StatefulWidget {
  const PaginaPrincipal({super.key});

  @override
  State<PaginaPrincipal> createState() => _PaginaPrincipalState();
}

class _PaginaPrincipalState extends State<PaginaPrincipal> {
  final _picker = ImagePicker();
  final _detector = FaceDetector(
    options: FaceDetectorOptions(performanceMode: FaceDetectorMode.accurate),
  );
  final _urlCtrl = TextEditingController(text: serverUrlPorDefecto);

  Uint8List? _rostro; // recorte 150x150 que se envía al modelo
  Prediccion? _resultado;
  String? _error;
  String? _aviso;
  bool _cargando = false;

  @override
  void dispose() {
    _detector.close();
    _urlCtrl.dispose();
    super.dispose();
  }

  Future<void> _elegir(ImageSource fuente) async {
    final foto = await _picker.pickImage(
      source: fuente,
      preferredCameraDevice: CameraDevice.front,
      maxWidth: 1280,
    );
    if (foto == null) return;

    setState(() {
      _cargando = true;
      _error = null;
      _aviso = null;
      _resultado = null;
    });

    try {
      final rostro = await _recortarRostro(foto.path);
      setState(() => _rostro = Uint8List.fromList(img.encodePng(rostro)));
      final pred = await _predecir(rostro);
      setState(() => _resultado = pred);
    } catch (e) {
      setState(() => _error = e.toString());
    } finally {
      setState(() => _cargando = false);
    }
  }

  /// Detecta la cara con ML Kit y la recorta a 150x150 (igual que captura.py con Haar).
  Future<img.Image> _recortarRostro(String ruta) async {
    final original = img.decodeImage(await File(ruta).readAsBytes());
    if (original == null) throw Exception('No se pudo leer la imagen');
    // Endereza según EXIF y guarda una copia, para que ML Kit y el recorte
    // usen exactamente las mismas coordenadas.
    final derecha = img.bakeOrientation(original);
    final temp = File('${Directory.systemTemp.path}/face_lab_${DateTime.now().millisecondsSinceEpoch}.jpg');
    await temp.writeAsBytes(img.encodeJpg(derecha, quality: 95));

    final caras = await _detector.processImage(InputImage.fromFilePath(temp.path));
    temp.delete().ignore();

    img.Image recorte;
    if (caras.isEmpty) {
      _aviso = 'No se detectó una cara; se usó el centro de la imagen.';
      final lado = math.min(derecha.width, derecha.height);
      recorte = img.copyCrop(derecha,
          x: (derecha.width - lado) ~/ 2,
          y: (derecha.height - lado) ~/ 2,
          width: lado,
          height: lado);
    } else {
      // La cara más grande, en cuadrado y con margen (igual que recorte.py).
      final caja = caras
          .map((f) => f.boundingBox)
          .reduce((a, b) => a.width * a.height >= b.width * b.height ? a : b);
      var lado = (math.max(caja.width, caja.height) * (1 + 2 * margenRostro)).round();
      lado = math.min(lado, math.min(derecha.width, derecha.height));
      // Si se sale de la foto, se recorre hacia dentro (sin deformar el cuadrado)
      final x = (caja.center.dx - lado / 2).round().clamp(0, derecha.width - lado);
      final y = (caja.center.dy - lado / 2).round().clamp(0, derecha.height - lado);
      recorte = img.copyCrop(derecha, x: x, y: y, width: lado, height: lado);
    }
    return img.copyResize(recorte,
        width: tamano, height: tamano, interpolation: img.Interpolation.average);
  }

  /// Envía la imagen a TF Serving: {"instances": [ [150][150][3] RGB 0-255 ]}
  Future<Prediccion> _predecir(img.Image rostro) async {
    final filas = List.generate(rostro.height, (y) {
      return List.generate(rostro.width, (x) {
        final p = rostro.getPixel(x, y);
        return [p.r.toInt(), p.g.toInt(), p.b.toInt()];
      });
    });
    final cuerpo = jsonEncode({
      'instances': [filas]
    });

    final inicio = DateTime.now();
    final r = await http
        .post(Uri.parse(_urlCtrl.text.trim()),
            headers: {'Content-Type': 'application/json'}, body: cuerpo)
        .timeout(const Duration(seconds: 60));
    final latencia = DateTime.now().difference(inicio);

    if (r.statusCode != 200) {
      throw Exception('Error ${r.statusCode}: ${r.body}');
    }
    final preds = (jsonDecode(r.body)['predictions'] as List).first as List;
    return Prediccion(preds.map((e) => (e as num).toDouble()).toList(), latencia);
  }

  @override
  Widget build(BuildContext context) {
    final tema = Theme.of(context);
    return Scaffold(
      appBar: AppBar(title: const Text('Face Lab · Reconocimiento de rostros')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          TextField(
            controller: _urlCtrl,
            decoration: const InputDecoration(
              labelText: 'URL del modelo (TF Serving)',
              border: OutlineInputBorder(),
            ),
            style: tema.textTheme.bodySmall,
          ),
          const SizedBox(height: 16),
          Row(
            children: [
              Expanded(
                child: FilledButton.icon(
                  onPressed: _cargando ? null : () => _elegir(ImageSource.camera),
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Cámara'),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: OutlinedButton.icon(
                  onPressed: _cargando ? null : () => _elegir(ImageSource.gallery),
                  icon: const Icon(Icons.photo_library),
                  label: const Text('Galería'),
                ),
              ),
            ],
          ),
          const SizedBox(height: 24),
          if (_rostro != null)
            Center(
              child: ClipRRect(
                borderRadius: BorderRadius.circular(12),
                child: Image.memory(_rostro!, width: 180, height: 180, fit: BoxFit.cover),
              ),
            ),
          if (_aviso != null)
            Padding(
              padding: const EdgeInsets.only(top: 8),
              child: Text(_aviso!, textAlign: TextAlign.center, style: tema.textTheme.bodySmall),
            ),
          const SizedBox(height: 16),
          if (_cargando) const Center(child: CircularProgressIndicator()),
          if (_error != null)
            Card(
              color: tema.colorScheme.errorContainer,
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Text(_error!),
              ),
            ),
          if (_resultado != null) _TarjetaResultado(pred: _resultado!),
        ],
      ),
    );
  }
}

class _TarjetaResultado extends StatelessWidget {
  const _TarjetaResultado({required this.pred});
  final Prediccion pred;

  @override
  Widget build(BuildContext context) {
    final tema = Theme.of(context);
    final dudoso = pred.confianza < umbralConfianza;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Predicción', style: tema.textTheme.titleMedium),
            const SizedBox(height: 12),
            _Fila('Id', '${pred.id}'),
            _Fila('Nombre', pred.nombre),
            _Fila('Confianza', '${(pred.confianza * 100).toStringAsFixed(1)} %'),
            _Fila('Latencia', '${pred.latencia.inMilliseconds} ms'),
            if (dudoso)
              Padding(
                padding: const EdgeInsets.only(top: 8),
                child: Text('Confianza baja: puede ser alguien que el modelo no conoce.',
                    style: TextStyle(color: tema.colorScheme.error)),
              ),
            const Divider(height: 24),
            for (var i = 0; i < pred.probabilidades.length; i++)
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 3),
                child: Row(
                  children: [
                    SizedBox(
                      width: 110,
                      child: Text('$i · ${i < clases.length ? clases[i] : '?'}',
                          overflow: TextOverflow.ellipsis),
                    ),
                    Expanded(child: LinearProgressIndicator(value: pred.probabilidades[i])),
                    SizedBox(
                      width: 52,
                      child: Text('${(pred.probabilidades[i] * 100).toStringAsFixed(0)}%',
                          textAlign: TextAlign.right),
                    ),
                  ],
                ),
              ),
          ],
        ),
      ),
    );
  }
}

class _Fila extends StatelessWidget {
  const _Fila(this.etiqueta, this.valor);
  final String etiqueta;
  final String valor;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 2),
      child: Row(
        children: [
          SizedBox(width: 90, child: Text(etiqueta, style: const TextStyle(fontWeight: FontWeight.w600))),
          Expanded(child: Text(valor)),
        ],
      ),
    );
  }
}
