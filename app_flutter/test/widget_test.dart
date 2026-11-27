import 'package:flutter_test/flutter_test.dart';

import 'package:face_lab/clases.dart';
import 'package:face_lab/main.dart';

void main() {
  test('Prediccion: Id = argmax y nombre = clases[Id]', () {
    final p = Prediccion([0.1, 0.05, 0.7, 0.1, 0.05], Duration.zero);
    expect(p.id, 2);
    expect(p.nombre, clases[2]);
    expect(p.confianza, 0.7);
  });

  testWidgets('La pantalla principal carga', (tester) async {
    await tester.pumpWidget(const FaceLabApp());
    expect(find.text('Cámara'), findsOneWidget);
    expect(find.text('Galería'), findsOneWidget);
  });
}
