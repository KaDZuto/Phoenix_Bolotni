import 'dart:math';
import 'dart:typed_data';

/// Log-Mel frontend that mirrors scripts/train_hf_pipeline.py exactly:
/// 5 s @ 32 kHz, 1024-point FFT, 320 hop, 128 triangular mel filters,
/// log + global mean/std normalisation.
class AudioFeatures {
  static const int targetSr = 32000;
  static const int nFft = 1024;
  static const int hop = 320;
  static const int nMels = 128;
  static const int clipSamples = targetSr * 5;
  static const int frames = 1 + (clipSamples + 2 * (nFft ~/ 2) - nFft) ~/ hop;
  static const int nFreqs = nFft ~/ 2 + 1;

  static final Float32List _melBank = _buildMelBank();
  static final Float32List _hann = _buildHann();

  static Float32List _buildHann() {
    final w = Float32List(nFft);
    for (var i = 0; i < nFft; i++) {
      w[i] = 0.5 * (1 - cos(2 * pi * i / nFft));
    }
    return w;
  }

  static double _hzToMel(double hz) => 2595.0 * log(1 + hz / 700.0) / ln10;
  static double _melToHz(double mel) =>
      700.0 * (pow(10.0, mel / 2595.0).toDouble() - 1.0);

  static Float32List _buildMelBank() {
    final bank = Float32List(nMels * nFreqs);
    final lo = _hzToMel(0.0);
    final hi = _hzToMel(targetSr / 2.0);
    final points = List<double>.generate(nMels + 2, (i) => lo + (hi - lo) * i / (nMels + 1));
    final bins = points.map((m) {
      final v = ((nFft + 1) * _melToHz(m) / targetSr).floor();
      return v.clamp(0, nFreqs - 1);
    }).toList();

    for (var m = 1; m <= nMels; m++) {
      final a = bins[m - 1];
      final b = bins[m];
      final c = bins[m + 1];
      final row = (m - 1) * nFreqs;
      if (b > a) {
        for (var k = a; k <= b; k++) {
          bank[row + k] = (k - a) / (b - a);
        }
      }
      if (c > b) {
        for (var k = b; k <= c; k++) {
          bank[row + k] = (c - k) / (c - b);
        }
      }
    }
    return bank;
  }

  /// Linear resampling to 32 kHz. The recorder already uses 32 kHz, so this is
  /// only needed for older recordings made at 44.1 kHz.
  static Int16List resample(Int16List input, int sourceRate) {
    if (sourceRate == targetSr) return input;
    final ratio = sourceRate / targetSr;
    final outLength = max(1, (input.length / ratio).round());
    final out = Int16List(outLength);
    for (var i = 0; i < outLength; i++) {
      final pos = i * ratio;
      final left = pos.floor().clamp(0, input.length - 1);
      final right = (left + 1).clamp(0, input.length - 1);
      final frac = pos - left;
      final value = input[left] * (1 - frac) + input[right] * frac;
      out[i] = value.round().clamp(-32768, 32767).toInt();
    }
    return out;
  }

  static Float32List logMel(Int16List input, int sourceRate) {
    final pcm = resample(input, sourceRate);
    final x = Float32List(clipSamples);
    final copy = pcm.length > clipSamples ? clipSamples : pcm.length;
    for (var i = 0; i < copy; i++) {
      x[i] = pcm[i] / 32768.0;
    }

    final out = Float32List(nMels * frames);
    final re = Float32List(nFft);
    final im = Float32List(nFft);
    final power = Float32List(nFreqs);
    final half = nFft ~/ 2;

    for (var t = 0; t < frames; t++) {
      final start = t * hop;
      for (var i = 0; i < nFft; i++) {
        final idx = start + i - half;
        final sample = (idx >= 0 && idx < clipSamples) ? x[idx] : 0.0;
        re[i] = sample * _hann[i];
        im[i] = 0.0;
      }
      _fft(re, im);
      for (var k = 0; k < nFreqs; k++) {
        power[k] = re[k] * re[k] + im[k] * im[k];
      }
      for (var m = 0; m < nMels; m++) {
        var sum = 0.0;
        final row = m * nFreqs;
        for (var k = 0; k < nFreqs; k++) {
          final w = _melBank[row + k];
          if (w != 0) sum += w * power[k];
        }
        out[m * frames + t] = log(max(sum, 1e-10));
      }
    }

    var mean = 0.0;
    for (final v in out) {
      mean += v;
    }
    mean /= out.length;
    var variance = 0.0;
    for (final v in out) {
      final d = v - mean;
      variance += d * d;
    }
    final std = sqrt(variance / out.length) + 1e-6;
    for (var i = 0; i < out.length; i++) {
      out[i] = (out[i] - mean) / std;
    }
    return out;
  }

  /// In-place iterative radix-2 Cooley-Tukey FFT.
  static void _fft(Float32List re, Float32List im) {
    final n = re.length;
    for (var i = 1, j = 0; i < n; i++) {
      var bit = n >> 1;
      while (j & bit != 0) {
        j ^= bit;
        bit >>= 1;
      }
      j ^= bit;
      if (i < j) {
        final tr = re[i];
        re[i] = re[j];
        re[j] = tr;
        final ti = im[i];
        im[i] = im[j];
        im[j] = ti;
      }
    }

    for (var len = 2; len <= n; len <<= 1) {
      final angle = -2 * pi / len;
      final wLenRe = cos(angle);
      final wLenIm = sin(angle);
      for (var i = 0; i < n; i += len) {
        var wRe = 1.0;
        var wIm = 0.0;
        for (var k = 0; k < len ~/ 2; k++) {
          final uRe = re[i + k];
          final uIm = im[i + k];
          final vRe = re[i + k + len ~/ 2] * wRe - im[i + k + len ~/ 2] * wIm;
          final vIm = re[i + k + len ~/ 2] * wIm + im[i + k + len ~/ 2] * wRe;
          re[i + k] = uRe + vRe;
          im[i + k] = uIm + vIm;
          re[i + k + len ~/ 2] = uRe - vRe;
          im[i + k + len ~/ 2] = uIm - vIm;
          final nextRe = wRe * wLenRe - wIm * wLenIm;
          wIm = wRe * wLenIm + wIm * wLenRe;
          wRe = nextRe;
        }
      }
    }
  }
}
