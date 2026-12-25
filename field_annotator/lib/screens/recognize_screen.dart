import 'dart:io';
import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:record/record.dart';

import '../audio/wav_io.dart';
import '../ml/audio_features.dart';
import '../ml/onnx_recognizer.dart';

class RecognizeScreen extends StatefulWidget {
  const RecognizeScreen({super.key});

  @override
  State<RecognizeScreen> createState() => _RecognizeScreenState();
}

class _RecognizeScreenState extends State<RecognizeScreen> {
  final AudioRecorder _recorder = AudioRecorder();
  final OnnxRecognizer _recognizer = OnnxRecognizer();

  bool _busy = false;
  String _status = 'Модель загружается...';
  RecognitionResult? _result;

  @override
  void initState() {
    super.initState();
    _recognizer.load().then((_) {
      if (!mounted) return;
      setState(() => _status = 'Готово. Нажмите «Записать 5 секунд и распознать».');
    }).catchError((e) {
      if (!mounted) return;
      setState(() => _status = 'Ошибка загрузки модели: $e');
    });
  }

  @override
  void dispose() {
    _recorder.dispose();
    _recognizer.close();
    super.dispose();
  }

  Future<void> _recordAndRecognize() async {
    if (_busy || !_recognizer.ready) return;
    setState(() {
      _busy = true;
      _status = 'Запись 5 секунд...';
      _result = null;
    });
    try {
      final granted = await _recorder.hasPermission();
      if (!granted) {
        setState(() => _status = 'Доступ к микрофону не разрешён');
        return;
      }
      final cache = await getTemporaryDirectory();
      final path = p.join(cache.path, 'recognize_${DateTime.now().millisecondsSinceEpoch}.wav');
      await _recorder.start(
        const RecordConfig(
          encoder: AudioEncoder.wav,
          numChannels: 1,
          sampleRate: AudioFeatures.targetSr,
        ),
        path: path,
      );
      await Future<void>.delayed(const Duration(seconds: 5));
      final returned = await _recorder.stop();
      final file = File(returned ?? path);

      if (!mounted) return;
      setState(() => _status = 'Вычисление признаков и вывод модели...');

      final bytes = await file.readAsBytes();
      final info = WavIo.readInfo(bytes);
      final pcm = WavIo.readPcm16(bytes, info);

      final stride = (AudioFeatures.targetSr * 2.5).round();
      final windows = <Int16List>[];
      if (pcm.length <= AudioFeatures.clipSamples) {
        windows.add(pcm);
      } else {
        for (var start = 0;
            start <= pcm.length - AudioFeatures.clipSamples;
            start += stride) {
          windows.add(
            Int16List.sublistView(pcm, start, start + AudioFeatures.clipSamples),
          );
        }
      }

      final result = await _recognizer.recognize(
        windows,
        List<int>.filled(windows.length, info.sampleRate),
      );
      if (!mounted) return;
      setState(() {
        _result = result;
        _status = 'Готово';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => _status = 'Ошибка: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final result = _result;
    return Scaffold(
      appBar: AppBar(title: const Text('Распознавание с микрофона')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: ListView(
          children: [
            const Text(
              'Модель работает полностью на телефоне: запись 5 секунд → лог-мел → '
              'ONNX → проценты по всем классам. Интернет не нужен.',
            ),
            const SizedBox(height: 16),
            FilledButton.icon(
              onPressed: _busy || !_recognizer.ready ? null : _recordAndRecognize,
              icon: const Icon(Icons.mic),
              label: const Text('Записать 5 секунд и распознать'),
            ),
            const SizedBox(height: 8),
            Text(_status),
            const SizedBox(height: 20),
            if (result != null) ...[
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        '${result.decision} — ${result.decisionRussian}',
                        style: const TextStyle(
                          fontSize: 20,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      const SizedBox(height: 6),
                      Text(
                        'Сумма целевых видов: ${result.targetScore.toStringAsFixed(3)} '
                        '(порог ${result.threshold.toStringAsFixed(3)}); '
                        'окон: ${result.windows}; отказ: ${result.abstain ? 'да' : 'нет'}',
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 12),
              const Text(
                'Вероятности по классам:',
                style: TextStyle(fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 8),
              ...result.probabilities.map((p) {
                final pct = p.probability * 100;
                return Padding(
                  padding: const EdgeInsets.symmetric(vertical: 3),
                  child: Row(
                    children: [
                      SizedBox(
                        width: 180,
                        child: Text(
                          '${p.slug}\n${p.russian}',
                          style: const TextStyle(fontSize: 12),
                        ),
                      ),
                      Expanded(
                        child: LinearProgressIndicator(
                          value: p.probability.clamp(0.0, 1.0),
                          minHeight: 14,
                        ),
                      ),
                      const SizedBox(width: 8),
                      SizedBox(
                        width: 56,
                        child: Text(
                          '${pct.toStringAsFixed(1)}%',
                          textAlign: TextAlign.right,
                        ),
                      ),
                    ],
                  ),
                );
              }),
              const SizedBox(height: 16),
              const Text(
                'Это слабый baseline: восемь видов не распознаются на test. '
                'Проценты показывают правдоподобие, а не доказанный вид.',
                style: TextStyle(color: Colors.black54),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
