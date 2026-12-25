import 'dart:async';
import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:record/record.dart';
import 'package:uuid/uuid.dart';

import '../audio/wav_io.dart';
import '../data/app_database.dart';
import 'annotate_screen.dart';

class RecordScreen extends StatefulWidget {
  const RecordScreen({super.key});

  @override
  State<RecordScreen> createState() => _RecordScreenState();
}

class _RecordScreenState extends State<RecordScreen> {
  final AudioRecorder _recorder = AudioRecorder();
  final Stopwatch _stopwatch = Stopwatch();
  Timer? _timer;

  bool _recording = false;
  String? _status;
  String? _currentId;
  File? _currentFile;

  @override
  void dispose() {
    _timer?.cancel();
    _recorder.dispose();
    super.dispose();
  }

  String get _elapsedText {
    final ms = _stopwatch.elapsedMilliseconds;
    final sec = ms ~/ 1000;
    return '${sec.toString().padLeft(2, '0')}.${(ms % 1000).toString().padLeft(3, '0')} c';
  }

  Future<void> _start() async {
    setState(() => _status = 'Проверка доступа к микрофону...');
    final granted = await _recorder.hasPermission();
    if (!granted) {
      setState(() => _status = 'Доступ к микрофону не разрешён');
      return;
    }

    try {
      final docs = await getApplicationDocumentsDirectory();
      final dir = Directory(p.join(docs.path, 'recordings'));
      await dir.create(recursive: true);

      final id = const Uuid().v4();
      final fileName = '$id.wav';
      final file = File(p.join(dir.path, fileName));
      await _recorder.start(
        const RecordConfig(
          encoder: AudioEncoder.wav,
          numChannels: 1,
          sampleRate: 44100,
        ),
        path: file.path,
      );

      _currentId = id;
      _currentFile = file;
      _stopwatch
        ..reset()
        ..start();
      _timer = Timer.periodic(const Duration(milliseconds: 100), (_) {
        if (mounted) setState(() {});
      });
      setState(() {
        _recording = true;
        _status = 'Идёт запись...';
      });
    } catch (e) {
      setState(() => _status = 'Не удалось начать запись: $e');
    }
  }

  Future<void> _stop() async {
    _timer?.cancel();
    _stopwatch.stop();
    final id = _currentId;
    final file = _currentFile;
    if (id == null || file == null) {
      setState(() {
        _recording = false;
        _status = 'Нет активной записи';
      });
      return;
    }

    setState(() => _status = 'Сохранение...');
    try {
      final returnedPath = await _recorder.stop();
      final savedFile = returnedPath == null ? file : File(returnedPath);
      final bytes = await savedFile.readAsBytes();
      final info = WavIo.readInfo(bytes);

      final row = await AppDatabase.instance.createRecording(
        id: id,
        fileName: p.basename(savedFile.path),
        relativePath: 'recordings/${p.basename(savedFile.path)}',
        durationMs: info.durationMs > 0 ? info.durationMs : _stopwatch.elapsedMilliseconds,
        sampleRate: info.sampleRate,
        channels: info.channels,
      );

      if (!mounted) return;
      await Navigator.pushReplacement(
        context,
        MaterialPageRoute(builder: (_) => AnnotateScreen(recording: row)),
      );
    } catch (e) {
      setState(() {
        _recording = false;
        _status = 'Ошибка сохранения: $e';
      });
    }
  }

  Future<void> _cancel() async {
    _timer?.cancel();
    _stopwatch.stop();
    if (_recording) {
      try {
        await _recorder.stop();
      } catch (_) {
        // Ignore: we are discarding the take anyway.
      }
    }
    if (_currentFile != null && await _currentFile!.exists()) {
      await _currentFile!.delete();
    }
    if (mounted) Navigator.pop(context);
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Запись')),
      body: Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              _elapsedText,
              style: const TextStyle(fontSize: 40, fontFeatures: [FontFeature.tabularFigures()]),
            ),
            const SizedBox(height: 8),
            Text(_status ?? (_recording ? '' : 'Нажмите «Начать запись»')),
            const SizedBox(height: 24),
            FilledButton.icon(
              onPressed: _recording ? _stop : _start,
              icon: Icon(_recording ? Icons.stop : Icons.mic),
              label: Text(_recording ? 'Остановить и сохранить' : 'Начать запись'),
            ),
            if (_status != null) ...[
              const SizedBox(height: 12),
              TextButton(
                onPressed: _cancel,
                child: const Text('Вернуться без сохранения'),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
