import 'package:material_ui/material_ui.dart';
import 'package:path_provider/path_provider.dart';

import '../data/app_database.dart';

class SyncScreen extends StatefulWidget {
  const SyncScreen({super.key});

  @override
  State<SyncScreen> createState() => _SyncScreenState();
}

class _SyncScreenState extends State<SyncScreen> {
  Future<void> _export() async {
    try {
      final docs = await getApplicationDocumentsDirectory();
      final file = await AppDatabase.instance.exportJson(docs);
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Файл: ${file.path}')),
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Ошибка: $e')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Очередь синхронизации')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              'Сервер пока не подключён. Все изменения остаются на устройстве '
              'и не удаляются. Каждая запись и аннотация имеет событие в outbox: '
              'позже его можно отправить на сервер без потери порядка.',
            ),
            const SizedBox(height: 16),
            FutureBuilder<int>(
              future: AppDatabase.instance.pendingCount(),
              builder: (context, snapshot) {
                final n = snapshot.data;
                return Text(
                  'Неотправленных событий: ${n ?? '...'}',
                  style: const TextStyle(fontSize: 20),
                );
              },
            ),
            const SizedBox(height: 12),
            FilledButton.icon(
              onPressed: _export,
              icon: const Icon(Icons.file_download_outlined),
              label: const Text('Экспортировать JSON сейчас'),
            ),
            const SizedBox(height: 20),
            const Text(
              'Последние события:',
              style: TextStyle(fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 8),
            Expanded(
              child: FutureBuilder<List<Map<String, Object?>>>(
                future: AppDatabase.instance.outboxRows(limit: 50),
                builder: (context, snapshot) {
                  final rows = snapshot.data ?? [];
                  if (snapshot.connectionState != ConnectionState.done) {
                    return const Center(child: CircularProgressIndicator());
                  }
                  if (rows.isEmpty) {
                    return const Text('Событий пока нет');
                  }
                  return ListView.builder(
                    itemCount: rows.length,
                    itemBuilder: (context, index) {
                      final r = rows[index];
                      return ListTile(
                        dense: true,
                        title: Text('${r['entity']} · ${r['op']}'),
                        subtitle: Text(
                          '${r['entity_id']} · attempts=${r['attempts']}'
                          ' · synced_at=${r['synced_at'] ?? '-'}',
                        ),
                      );
                    },
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}
