import 'dart:async';
import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:just_audio/just_audio.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import '../audio/wav_io.dart';
import '../data/app_database.dart';
import '../data/models.dart';
import '../widgets/waveform_painter.dart';

const Map<String, String> kSpeciesLabels = {
  'unknown': 'не знаю / нужна проверка',
  '_noise': 'другая птица вне списка',
  '_background': 'не птица / фон',
  'carduelis_carduelis': 'Черноголовый щегол',
  'coloeus_monedula': 'Галка',
  'columba_palumbus': 'Вяхирь',
  'corvus_frugilegus': 'Грач',
  'fringilla_coelebs': 'Зяблик',
  'hirundo_rustica': 'Деревенская ласточка',
  'parus_major': 'Большая синица',
  'pica_pica': 'Обыкновенная сорока',
  'strix_aluco': 'Обыкновенная неясыть',
  'turdus_merula': 'Чёрный дрозд',
};

class AnnotateScreen extends StatefulWidget {
  final RecordingRow recording;

  const AnnotateScreen({super.key, required this.recording});

  @override
  State<AnnotateScreen> createState() => _AnnotateScreenState();
}

class _AnnotateScreenState extends State<AnnotateScreen> {
  final AudioPlayer _player = AudioPlayer();
  final TextEditingController _noteController = TextEditingController();
  StreamSubscription<Duration>? _positionSub;

  List<double> _peaks = const [];
  List<AnnotationRow> _annotations = const [];
  File? _audioFile;
  Duration _position = Duration.zero;
  RangeValues _range = const RangeValues(0, 1);
  int _durationMs = 0;
  String _species = 'unknown';
  int _confidence = 2;
  bool _loading = true;
  String? _error;

  int get _startMs => (_range.start * _durationMs).round();
  int get _endMs => (_range.end * _durationMs).round();

  @override
  void initState() {
    super.initState();
    _positionSub = _player.positionStream.listen((position) {
      if (!mounted) return;
      setState(() => _position = position);
    });
    _load();
  }

  @override
  void dispose() {
    _positionSub?.cancel();
    _player.dispose();
    _noteController.dispose();
    super.dispose();
  }

  Future<void> _load() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final docs = await getApplicationDocumentsDirectory();
      final file = await AppDatabase.instance
          .resolveRecordingFile(docs, widget.recording);
      final bytes = await file.readAsBytes();
      final info = WavIo.readInfo(bytes);
      final peaks = WavIo.peaks(bytes, bars: 140);

      await _player.setFilePath(file.path);
      await _loadAnnotations();
      if (!mounted) return;
      setState(() {
        _audioFile = file;
        _peaks = peaks;
        _durationMs = info.durationMs;
        _loading = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _error = 'Не удалось открыть запись: $e';
        _loading = false;
      });
    }
  }

  Future<void> _loadAnnotations() async {
    final rows = await AppDatabase.instance.listAnnotations(widget.recording.id);
    if (!mounted) return;
    setState(() => _annotations = rows);
  }

  Future<void> _playAll() async {
    final file = _audioFile;
    if (file == null) return;
    try {
      await _player.setFilePath(file.path);
      await _player.play();
    } catch (e) {
      if (mounted) setState(() => _error = 'Ошибка воспроизведения: $e');
    }
  }

  Future<void> _playSelection() async {
    final file = _audioFile;
    if (file == null || _endMs <= _startMs) return;
    try {
      final cache = await getTemporaryDirectory();
      final target = p.join(
        cache.path,
        'selection_${widget.recording.id}_$_startMs-$_endMs.wav',
      );
      final cut = await WavIo.cutToFile(
        sourcePath: file.path,
        targetPath: target,
        startMs: _startMs,
        endMs: _endMs,
      );
      await _player.setFilePath(cut.path);
      await _player.play();
    } catch (e) {
      if (mounted) setState(() => _error = 'Не удалось вырезать фрагмент: $e');
    }
  }

  Future<void> _save() async {
    if (_endMs - _startMs < 200) {
      setState(() => _error = 'Выделите фрагмент длительнее 200 мс');
      return;
    }
    try {
      final note = _noteController.text.trim();
      await AppDatabase.instance.createAnnotation(
        recordingId: widget.recording.id,
        startMs: _startMs,
        endMs: _endMs,
        speciesSlug: _species,
        confidence: _confidence,
        note: note,
      );
      await _loadAnnotations();
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Аннотация сохранена в локальную БД')),
      );
      setState(() => _error = null);
    } catch (e) {
      if (mounted) setState(() => _error = 'Не удалось сохранить: $e');
    }
  }

  String get _selectionText {
    return '${(_startMs / 1000).toStringAsFixed(2)}–'
        '${(_endMs / 1000).toStringAsFixed(2)} c '
        '(${((_endMs - _startMs) / 1000).toStringAsFixed(2)} c)';
  }

  @override
  Widget build(BuildContext context) {
    if (_loading) {
      return Scaffold(
        appBar: AppBar(title: const Text('Разметка')),
        body: const Center(child: CircularProgressIndicator()),
      );
    }

    return Scaffold(
      appBar: AppBar(title: Text(widget.recording.fileName)),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: ListView(
          children: [
            Text('Длительность: ${(_durationMs / 1000).toStringAsFixed(2)} c'),
            const SizedBox(height: 12),
            SizedBox(
              height: 130,
              child: CustomPaint(
                painter: WaveformPainter(
                  peaks: _peaks,
                  startRatio: _range.start,
                  endRatio: _range.end,
                  positionRatio: _durationMs == 0
                      ? 0
                      : _position.inMilliseconds / _durationMs,
                ),
              ),
            ),
            RangeSlider(
              values: _range,
              min: 0,
              max: 1,
              labels: RangeLabels(
                (_startMs / 1000).toStringAsFixed(1),
                (_endMs / 1000).toStringAsFixed(1),
              ),
              onChanged: (values) => setState(() => _range = values),
            ),
            Text('Выделено: $_selectionText'),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              children: [
                OutlinedButton.icon(
                  onPressed: _playAll,
                  icon: const Icon(Icons.play_arrow),
                  label: const Text('Играть всё'),
                ),
                OutlinedButton.icon(
                  onPressed: _playSelection,
                  icon: const Icon(Icons.play_arrow),
                  label: const Text('Играть фрагмент'),
                ),
                OutlinedButton.icon(
                  onPressed: () => _player.stop(),
                  icon: const Icon(Icons.stop),
                  label: const Text('Стоп'),
                ),
              ],
            ),
            const SizedBox(height: 20),
            DropdownButtonFormField<String>(
              initialValue: _species,
              decoration: const InputDecoration(
                labelText: 'Что слышно в фрагменте',
                border: OutlineInputBorder(),
              ),
              items: kSpeciesLabels.entries
                  .map(
                    (e) => DropdownMenuItem<String>(
                      value: e.key,
                      child: Text('${e.value} (${e.key})'),
                    ),
                  )
                  .toList(),
              onChanged: (value) {
                if (value != null) setState(() => _species = value);
              },
            ),
            const SizedBox(height: 12),
            DropdownButtonFormField<int>(
              initialValue: _confidence,
              decoration: const InputDecoration(
                labelText: 'Уверенность наблюдателя',
                border: OutlineInputBorder(),
              ),
              items: const [
                DropdownMenuItem(value: 1, child: Text('1 — не уверен')),
                DropdownMenuItem(value: 2, child: Text('2 — вероятно')),
                DropdownMenuItem(value: 3, child: Text('3 — уверен')),
              ],
              onChanged: (value) {
                if (value != null) setState(() => _confidence = value);
              },
            ),
            const SizedBox(height: 12),
            TextField(
              controller: _noteController,
              maxLines: 2,
              decoration: const InputDecoration(
                labelText: 'Комментарий',
                border: OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 12),
            FilledButton.icon(
              onPressed: _save,
              icon: const Icon(Icons.save),
              label: const Text('Сохранить аннотацию'),
            ),
            if (_error != null) ...[
              const SizedBox(height: 10),
              Text(_error!, style: const TextStyle(color: Colors.red)),
            ],
            const SizedBox(height: 24),
            const Text(
              'Сохранённые аннотации',
              style: TextStyle(fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 8),
            if (_annotations.isEmpty)
              const Text('Пока нет сохранённых аннотаций')
            else
              Column(
                children: _annotations.map((a) {
                  final label = kSpeciesLabels[a.speciesSlug] ?? a.speciesSlug;
                  return ListTile(
                    dense: true,
                    leading: const Icon(Icons.label_outline),
                    title: Text(label),
                    subtitle: Text(
                      '${(a.startMs / 1000).toStringAsFixed(2)}–'
                      '${(a.endMs / 1000).toStringAsFixed(2)} c · '
                      'уверенность ${a.confidence ?? '-'} · ${a.syncStatus}',
                    ),
                  );
                }).toList(),
              ),
          ],
        ),
      ),
    );
  }
}
