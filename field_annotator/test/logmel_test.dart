import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:phoenix_field_annotator/audio/wav_io.dart';
import 'package:phoenix_field_annotator/ml/audio_features.dart';

void main() {
  test('Dart log-mel matches the Python training frontend', () {
    final refPath = 'test/logmel_reference.json';
    final ref = jsonDecode(File(refPath).readAsStringSync()) as Map<String, dynamic>;
    final wavPath = ref['file'] as String;
    final bytes = File(wavPath).readAsBytesSync();
    final info = WavIo.readInfo(bytes);
    final pcm = WavIo.readPcm16(bytes, info);

    final feat = AudioFeatures.logMel(pcm, info.sampleRate);
    expect(feat.length, (ref['shape'] as List<dynamic>)[0] * (ref['shape'] as List<dynamic>)[1]);

    final indices = (ref['indices'] as List<dynamic>).cast<int>();
    final values = (ref['values'] as List<dynamic>).cast<double>();
    for (var i = 0; i < indices.length; i++) {
      expect(
        feat[indices[i]],
        closeTo(values[i], 0.08),
        reason: 'index ${indices[i]}',
      );
    }
  });
}
