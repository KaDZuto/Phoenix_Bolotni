import 'package:material_ui/material_ui.dart';
import 'package:path_provider/path_provider.dart';

import '../data/app_database.dart';
import 'library_screen.dart';
import 'recognize_screen.dart';
import 'record_screen.dart';
import 'sync_screen.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final _observerController = TextEditingController();

  @override
  void initState() {
    super.initState();
    AppDatabase.instance.getObserverName().then((name) {
      if (!mounted) return;
      setState(() => _observerController.text = name);
    });
  }

  @override
  void dispose() {
    _observerController.dispose();
    super.dispose();
  }

  Future<void> _openRecorder() async {
    await Navigator.push(
      context,
      MaterialPageRoute(builder: (_) => const RecordScreen()),
    );
    if (mounted) setState(() {});
  }

  Future<void> _exportJson() async {
    try {
      final docs = await getApplicationDocumentsDirectory();
      final file = await AppDatabase.instance.exportJson(docs);
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Экспорт: ${file.path}')),
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Ошибка экспорта: $e')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Phoenix: сбор данных')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: ListView(
          children: [
            TextField(
              controller: _observerController,
              decoration: const InputDecoration(
                labelText: 'Наблюдатель',
                border: OutlineInputBorder(),
                helperText: 'Имя сохраняется локально и попадает в экспорт',
              ),
              onChanged: (value) {
                AppDatabase.instance.setObserverName(value.trim());
              },
            ),
            const SizedBox(height: 20),
            FutureBuilder<Map<String, int>>(
              future: _stats(),
              builder: (context, snapshot) {
                if (!snapshot.hasData) {
                  return const Text('Загрузка статистики...');
                }
                final s = snapshot.data!;
                return Wrap(
                  spacing: 12,
                  children: [
                    Chip(label: Text('Записей: ${s['recordings']}')),
                    Chip(label: Text('Аннотаций: ${s['annotations']}')),
                    Chip(label: Text('В очереди: ${s['outbox']}')),
                  ],
                );
              },
            ),
            const SizedBox(height: 20),
            FilledButton.icon(
              onPressed: _openRecorder,
              icon: const Icon(Icons.mic),
              label: const Text('Записать новое аудио'),
            ),
            const SizedBox(height: 10),
            OutlinedButton.icon(
              onPressed: () async {
                await Navigator.push(
                  context,
                  MaterialPageRoute(builder: (_) => const RecognizeScreen()),
                );
                if (mounted) setState(() {});
              },
              icon: const Icon(Icons.graphic_eq),
              label: const Text('Распознать с микрофона (офлайн)'),
            ),
            const SizedBox(height: 10),
            OutlinedButton.icon(
              onPressed: () async {
                await Navigator.push(
                  context,
                  MaterialPageRoute(builder: (_) => const LibraryScreen()),
                );
                if (mounted) setState(() {});
              },
              icon: const Icon(Icons.list),
              label: const Text('База записей и разметка'),
            ),
            const SizedBox(height: 10),
            OutlinedButton.icon(
              onPressed: () async {
                await Navigator.push(
                  context,
                  MaterialPageRoute(builder: (_) => const SyncScreen()),
                );
                if (mounted) setState(() {});
              },
              icon: const Icon(Icons.cloud_upload_outlined),
              label: const Text('Очередь синхронизации'),
            ),
            const SizedBox(height: 10),
            OutlinedButton.icon(
              onPressed: _exportJson,
              icon: const Icon(Icons.file_download_outlined),
              label: const Text('Экспорт JSON'),
            ),
            const SizedBox(height: 24),
            const Text(
              'Данные хранятся локально в SQLite и в каталоге recordings. '
              'Перезагрузка приложения/устройства их не удаляет. '
              'Серверная синхронизация пока не включена.',
              style: TextStyle(color: Colors.black54),
            ),
          ],
        ),
      ),
    );
  }

  Future<Map<String, int>> _stats() async {
    final db = AppDatabase.instance;
    return {
      'recordings': await db.recordingCount(),
      'annotations': await db.annotationCount(),
      'outbox': await db.pendingCount(),
    };
  }
}
