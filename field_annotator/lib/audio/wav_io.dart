import 'dart:io';
import 'dart:typed_data';

/// Minimal PCM 16-bit WAV reader/writer.
///
/// The recorder is configured to produce exactly this format, so we do not
/// need a generic audio decoding dependency just to draw a waveform.
class WavInfo {
  final int channels;
  final int sampleRate;
  final int bitsPerSample;
  final int dataOffset;
  final int dataSize;
  final int byteRate;

  const WavInfo({
    required this.channels,
    required this.sampleRate,
    required this.bitsPerSample,
    required this.dataOffset,
    required this.dataSize,
    required this.byteRate,
  });

  int get durationMs => byteRate == 0 ? 0 : (dataSize * 1000 / byteRate).round();
}

class WavIo {
  static WavInfo readInfo(Uint8List bytes) {
    String tag(int start) => String.fromCharCodes(bytes.getRange(start, start + 4));
    if (bytes.length < 44 || tag(0) != 'RIFF') {
      throw const FormatException('Not a RIFF/WAVE file');
    }
    if (tag(8) != 'WAVE') {
      throw const FormatException('Not a WAVE file');
    }

    final view = ByteData.sublistView(bytes);
    int? fmtOffset;
    int? dataOffset;
    int dataSize = 0;
    var pos = 12;
    while (pos + 8 <= bytes.length) {
      final id = String.fromCharCodes(bytes.getRange(pos, pos + 4));
      final size = view.getUint32(pos + 4, Endian.little);
      final chunkStart = pos + 8;
      if (id == 'fmt ') {
        fmtOffset = chunkStart;
      } else if (id == 'data') {
        dataOffset = chunkStart;
        dataSize = size;
        break;
      }
      pos = chunkStart + size + (size.isOdd ? 1 : 0);
    }

    if (fmtOffset == null || dataOffset == null) {
      throw const FormatException('WAVE file is missing fmt/data chunks');
    }
    if (fmtOffset + 16 > bytes.length) {
      throw const FormatException('Truncated fmt chunk');
    }

    final format = view.getUint16(fmtOffset, Endian.little);
    final channels = view.getUint16(fmtOffset + 2, Endian.little);
    final sampleRate = view.getUint32(fmtOffset + 4, Endian.little);
    final byteRate = view.getUint32(fmtOffset + 8, Endian.little);
    final bits = view.getUint16(fmtOffset + 14, Endian.little);
    if (format != 1 || bits != 16) {
      throw FormatException('Only PCM 16-bit WAV is supported (got format=$format, bits=$bits)');
    }
    if (channels < 1 || sampleRate < 1) {
      throw const FormatException('Invalid WAV channel count or sample rate');
    }
    if (dataOffset + dataSize > bytes.length) {
      throw const FormatException('Truncated data chunk');
    }

    return WavInfo(
      channels: channels,
      sampleRate: sampleRate,
      bitsPerSample: bits,
      dataOffset: dataOffset,
      dataSize: dataSize,
      byteRate: byteRate == 0 ? sampleRate * channels * 2 : byteRate,
    );
  }

  static Int16List readPcm16(Uint8List bytes, WavInfo info) {
    final sampleCount = info.dataSize ~/ 2;
    final data = ByteData.view(
      bytes.buffer,
      bytes.offsetInBytes + info.dataOffset,
      info.dataSize,
    );
    final samples = Int16List(sampleCount);
    for (var i = 0; i < sampleCount; i++) {
      samples[i] = data.getInt16(i * 2, Endian.little);
    }
    return samples;
  }

  /// One peak per requested bar, normalised to 0..1.
  static List<double> peaks(Uint8List bytes, {int bars = 120}) {
    final info = readInfo(bytes);
    final samples = readPcm16(bytes, info);
    final frames = samples.length ~/ info.channels;
    if (frames == 0 || bars < 1) return List<double>.filled(bars < 1 ? 1 : bars, 0.02);

    final result = List<double>.filled(bars, 0.02);
    for (var bar = 0; bar < bars; bar++) {
      final from = (bar * frames) ~/ bars;
      final to = ((bar + 1) * frames) ~/ bars;
      var peak = 0;
      for (var frame = from; frame < to; frame++) {
        for (var ch = 0; ch < info.channels; ch++) {
          final value = samples[frame * info.channels + ch].abs();
          if (value > peak) peak = value;
        }
      }
      result[bar] = (peak / 32768.0).clamp(0.02, 1.0).toDouble();
    }
    return result;
  }

  /// Writes a valid PCM16 WAV file from raw interleaved samples.
  static void writePcm16Wav({
    required String path,
    required Int16List samples,
    required int sampleRate,
    required int channels,
  }) {
    final dataSize = samples.length * 2;
    final header = ByteData(44);
    void putAscii(int offset, String text) {
      for (var i = 0; i < text.length; i++) {
        header.setUint8(offset + i, text.codeUnitAt(i));
      }
    }

    putAscii(0, 'RIFF');
    header.setUint32(4, 36 + dataSize, Endian.little);
    putAscii(8, 'WAVE');
    putAscii(12, 'fmt ');
    header.setUint32(16, 16, Endian.little);
    header.setUint16(20, 1, Endian.little);
    header.setUint16(22, channels, Endian.little);
    header.setUint32(24, sampleRate, Endian.little);
    header.setUint32(28, sampleRate * channels * 2, Endian.little);
    header.setUint16(32, channels * 2, Endian.little);
    header.setUint16(34, 16, Endian.little);
    putAscii(36, 'data');
    header.setUint32(40, dataSize, Endian.little);

    final out = ByteData(44 + dataSize);
    for (var i = 0; i < 44; i++) {
      out.setUint8(i, header.getUint8(i));
    }
    for (var i = 0; i < samples.length; i++) {
      out.setInt16(44 + i * 2, samples[i], Endian.little);
    }
    File(path).writeAsBytesSync(out.buffer.asUint8List(), flush: true);
  }

  /// Cuts [startMs]..[endMs] into a new WAV file for fragment playback.
  static Future<File> cutToFile({
    required String sourcePath,
    required String targetPath,
    required int startMs,
    required int endMs,
  }) async {
    final bytes = await File(sourcePath).readAsBytes();
    final info = readInfo(bytes);
    final samples = readPcm16(bytes, info);

    var startFrame = (startMs / 1000 * info.sampleRate).round();
    var endFrame = (endMs / 1000 * info.sampleRate).round();
    final totalFrames = samples.length ~/ info.channels;
    startFrame = startFrame.clamp(0, totalFrames).round();
    endFrame = endFrame.clamp(startFrame + 1, totalFrames).round();

    final out = Int16List((endFrame - startFrame) * info.channels);
    var outIndex = 0;
    for (var frame = startFrame; frame < endFrame; frame++) {
      for (var ch = 0; ch < info.channels; ch++) {
        out[outIndex++] = samples[frame * info.channels + ch];
      }
    }

    writePcm16Wav(
      path: targetPath,
      samples: out,
      sampleRate: info.sampleRate,
      channels: info.channels,
    );
    return File(targetPath);
  }
}
