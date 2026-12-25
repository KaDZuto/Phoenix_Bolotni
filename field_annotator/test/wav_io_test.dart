import 'dart:io';
import 'dart:typed_data';

import 'package:phoenix_field_annotator/audio/wav_io.dart';
import 'package:flutter_test/flutter_test.dart';

Uint8List makeWav(List<int> samples, {int channels = 1, int sampleRate = 1000}) {
  final pcm = Int16List.fromList(samples);
  final dataSize = pcm.length * 2;
  final bytes = Uint8List(44 + dataSize);
  final view = ByteData.sublistView(bytes);
  void ascii(int offset, String text) {
    for (var i = 0; i < text.length; i++) {
      view.setUint8(offset + i, text.codeUnitAt(i));
    }
  }

  ascii(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, Endian.little);
  ascii(8, 'WAVE');
  ascii(12, 'fmt ');
  view.setUint32(16, 16, Endian.little);
  view.setUint16(20, 1, Endian.little);
  view.setUint16(22, channels, Endian.little);
  view.setUint32(24, sampleRate, Endian.little);
  view.setUint32(28, sampleRate * channels * 2, Endian.little);
  view.setUint16(32, channels * 2, Endian.little);
  view.setUint16(34, 16, Endian.little);
  ascii(36, 'data');
  view.setUint32(40, dataSize, Endian.little);
  for (var i = 0; i < pcm.length; i++) {
    view.setInt16(44 + i * 2, pcm[i], Endian.little);
  }
  return bytes;
}

void main() {
  group('WavIo', () {
    test('reads PCM16 header and duration', () {
      final bytes = makeWav(List<int>.filled(2000, 0));
      final info = WavIo.readInfo(bytes);
      expect(info.channels, 1);
      expect(info.sampleRate, 1000);
      expect(info.bitsPerSample, 16);
      expect(info.durationMs, 2000);
    });

    test('computes peaks and ignores stereo channel pairing errors', () {
      final samples = <int>[];
      for (var i = 0; i < 400; i++) {
        samples
          ..add(i % 100 == 0 ? 16000 : 100)
          ..add(i % 100 == 0 ? -8000 : 50);
      }
      final peaks = WavIo.peaks(makeWav(samples, channels: 2), bars: 4);
      expect(peaks.length, 4);
      expect(peaks.every((p) => p >= 0.02 && p <= 1.0), isTrue);
      expect(peaks.any((p) => p > 0.4), isTrue);
    });

    test('cuts a fragment into a valid WAV file', () async {
      final dir = await Directory.systemTemp.createTemp('wav_io_test');
      addTearDown(() => dir.delete(recursive: true));
      final source = File('${dir.path}/source.wav')
        ..writeAsBytesSync(makeWav(List<int>.filled(5000, 1234)));
      final target = '${dir.path}/cut.wav';

      final result = await WavIo.cutToFile(
        sourcePath: source.path,
        targetPath: target,
        startMs: 1000,
        endMs: 3000,
      );

      final info = WavIo.readInfo(await result.readAsBytes());
      expect(info.sampleRate, 1000);
      expect(info.durationMs, 2000);
    });

    test('rejects non-PCM files', () {
      expect(
        () => WavIo.readInfo(Uint8List(64)),
        throwsA(isA<FormatException>()),
      );
    });
  });
}
