import 'package:material_ui/material_ui.dart';

import '../data/app_database.dart';
import '../data/models.dart';
import 'annotate_screen.dart';

class LibraryScreen extends StatefulWidget {
  const LibraryScreen({super.key});

  @override
  State<LibraryScreen> createState() => _LibraryScreenState();
}

class _LibraryScreenState extends State<LibraryScreen> {
  Future<List<RecordingRow>> _recordings =
      AppDatabase.instance.listRecordings();

  void _reload() {
    setState(() {
      _recordings = AppDatabase.instance.listRecordings();
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('База записей')),
      body: FutureBuilder<List<RecordingRow>>(
        future: _recordings,
        builder: (context, snapshot) {
          if (snapshot.connectionState != ConnectionState.done) {
            return const Center(child: CircularProgressIndicator());
          }
          if (snapshot.hasError) {
            return Center(child: Text('Ошибка: ${snapshot.error}'));
          }
          final rows = snapshot.data ?? [];
          if (rows.isEmpty) {
            return const Center(child: Text('Записей пока нет'));
          }
          return ListView.separated(
            itemCount: rows.length,
            separatorBuilder: (_, _) => const Divider(height: 1),
            itemBuilder: (context, index) {
              final r = rows[index];
              return ListTile(
                leading: const Icon(Icons.audio_file),
                title: Text(r.fileName, overflow: TextOverflow.ellipsis),
                subtitle: Text(
                  '${(r.durationMs / 1000).toStringAsFixed(1)} c · '
                  'аннотаций: ${r.annotationCount} · ${r.syncStatus}',
                ),
                onTap: () async {
                  await Navigator.push(
                    context,
                    MaterialPageRoute(
                      builder: (_) => AnnotateScreen(recording: r),
                    ),
                  );
                  if (!mounted) return;
                  _reload();
                },
              );
            },
          );
        },
      ),
    );
  }
}
