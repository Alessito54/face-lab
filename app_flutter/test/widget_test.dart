import 'package:flutter_test/flutter_test.dart';

import 'package:face_lab/clases.dart';
import 'package:face_lab/main.dart';

void main() {
  test('Prediccion: Id = argmax y nombre = clases[Id]', () {
    final p = Prediccion([0.1, 0.05, 0.7, 0.1, 0.05]);
    expect(p.id, 2);
    expect(p.nombre, clases[2]);
    expect(p.confianza, 0.7);
  });

  test('porcentaje nunca muestra 100', () {
    expect(porcentaje(1.0, 4), '99.9999');
    expect(porcentaje(0.9999999, 4), '99.9999');
    expect(porcentaje(0.999994, 4), '99.9994');
    expect(porcentaje(0.976, 4), '97.6000');
    expect(porcentaje(1.0, 1), '99.9');
    expect(porcentaje(0.0, 1), '0.0');
  });

  testWidgets('La pantalla principal carga', (tester) async {
    await tester.pumpWidget(const FaceLabApp());
    expect(find.text('Cámara'), findsOneWidget);
    expect(find.text('Galería'), findsOneWidget);
  });
}
