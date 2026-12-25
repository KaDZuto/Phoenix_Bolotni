import 'dart:convert';
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

import 'audio_features.dart';

class ClassProbability {
  final String slug;
  final String russian;
  final double probability;

  const ClassProbability(this.slug, this.russian, this.probability);
}

class RecognitionResult {
  final List<ClassProbability> probabilities;
  final String decision;
  final String decisionRussian;
  final double targetScore;
  final double threshold;
  final bool detected;
  final bool abstain;
  final int windows;

  const RecognitionResult({
    required this.probabilities,
    required this.decision,
    required this.decisionRussian,
    required this.targetScore,
    required this.threshold,
    required this.detected,
    required this.abstain,
    required this.windows,
  });
}

/// On-device classifier using the same ONNX model and calibration as
/// scripts/recognize.py. No network and no server needed.
class OnnxRecognizer {
  OrtSession? _session;
  List<String> _classes = [];
  Map<String, String> _russian = {};
  double _threshold = 0.66;
  double _rejectThreshold = 0.0;

  bool get ready => _session != null;

  Future<void> load() async {
    if (_session != null) return;
    final ort = OnnxRuntime();
    final session = await ort.createSessionFromAsset(
      'assets/models/bird.onnx',
      options: OrtSessionOptions(
        intraOpNumThreads: 2,
        interOpNumThreads: 1,
        providers: [OrtProvider.CPU],
      ),
    );
    final classesRaw = await rootBundle.loadString('assets/classes.json');
    final ruRaw = await rootBundle.loadString('assets/species_ru.json');
    final cfgRaw = await rootBundle.loadString('assets/run_config.json');
    final classes = (jsonDecode(classesRaw) as List<dynamic>).cast<String>();
    final ru = (jsonDecode(ruRaw) as Map<String, dynamic>)
        .map((k, v) => MapEntry<String, String>(k, v.toString()));
    final cfg = jsonDecode(cfgRaw) as Map<String, dynamic>;
    _session = session;
    _classes = classes;
    _russian = ru;
    _threshold = (cfg['threshold'] as num?)?.toDouble() ?? 0.66;
    _rejectThreshold = (cfg['reject_threshold'] as num?)?.toDouble() ?? 0.0;
  }

  Future<void> close() async {
    await _session?.close();
    _session = null;
  }

  Future<RecognitionResult> recognize(
    List<Int16List> windows,
    List<int> sampleRates,
  ) async {
    final session = _session;
    if (session == null) throw StateError('Recognizer is not loaded');

    final flat = Float32List(windows.length * 3 * AudioFeatures.nMels * AudioFeatures.frames);
    for (var w = 0; w < windows.length; w++) {
      final mel = AudioFeatures.logMel(windows[w], sampleRates[w]);
      final base = w * 3 * mel.length;
      for (var c = 0; c < 3; c++) {
        final offset = base + c * mel.length;
        for (var i = 0; i < mel.length; i++) {
          flat[offset + i] = mel[i];
        }
      }
    }

    OrtValue? input;
    Map<String, OrtValue>? outputs;
    try {
      input = await OrtValue.fromList(
        flat,
        [windows.length, 3, AudioFeatures.nMels, AudioFeatures.frames],
      );
      outputs = await session.run({'input': input});
      final data = (await outputs['logits']!.asFlattenedList()).cast<num>();
      final n = _classes.length;
      if (data.length < windows.length * n) {
        throw FormatException('Unexpected ONNX output size: ${data.length}');
      }

      final summed = Float64List(n);
      for (var w = 0; w < windows.length; w++) {
        var maxLogit = double.negativeInfinity;
        for (var i = 0; i < n; i++) {
          maxLogit = max(maxLogit, data[w * n + i].toDouble());
        }
        var expSum = 0.0;
        final exps = Float64List(n);
        for (var i = 0; i < n; i++) {
          final e = exp(data[w * n + i].toDouble() - maxLogit);
          exps[i] = e;
          expSum += e;
        }
        for (var i = 0; i < n; i++) {
          summed[i] += exps[i] / expSum;
        }
      }
      for (var i = 0; i < n; i++) {
        summed[i] /= windows.length;
      }

      final probs = List<ClassProbability>.generate(
        n,
        (i) => ClassProbability(
          _classes[i],
          _russian[_classes[i]] ?? 'Неизвестный/фон',
          summed[i],
        ),
      )..sort((a, b) => b.probability.compareTo(a.probability));

      final known = _classes
          .asMap()
          .entries
          .where((e) => e.value != '_noise' && e.value != '_background')
          .toList();
      var targetScore = 0.0;
      var bestKnownIndex = known.first.key;
      var bestKnownProb = -1.0;
      for (final e in known) {
        targetScore += summed[e.key];
        if (summed[e.key] > bestKnownProb) {
          bestKnownProb = summed[e.key];
          bestKnownIndex = e.key;
        }
      }
      final detected = targetScore >= _threshold;
      var maxProb = 0.0;
      for (final p in summed) {
        if (p > maxProb) maxProb = p;
      }
      final abstain = maxProb < _rejectThreshold;

      String decision;
      if (abstain) {
        decision = '_reject';
      } else if (detected) {
        decision = _classes[bestKnownIndex];
      } else {
        final noiseIdx = _classes.indexOf('_noise');
        final bgIdx = _classes.indexOf('_background');
        decision = _classes[summed[noiseIdx] >= summed[bgIdx] ? noiseIdx : bgIdx];
      }

      return RecognitionResult(
        probabilities: probs,
        decision: decision,
        decisionRussian: decision == '_reject'
            ? 'Отказ от ответа'
            : (_russian[decision] ?? decision),
        targetScore: targetScore,
        threshold: _threshold,
        detected: detected,
        abstain: abstain,
        windows: windows.length,
      );
    } finally {
      await input?.dispose();
      if (outputs != null) {
        for (final tensor in outputs.values) {
          await tensor.dispose();
        }
      }
    }
  }
}
