import 'dart:convert';
import 'dart:io';

import 'package:path/path.dart' as p;
import 'package:sqflite/sqflite.dart';
import 'package:uuid/uuid.dart';

import 'models.dart';

String isoNow() => DateTime.now().toUtc().toIso8601String();

/// Local-first SQLite store.
///
/// Every write also creates an outbox event in the same transaction. That is
/// what makes a future server sync possible without losing local edits.
class AppDatabase {
  AppDatabase._();

  static final AppDatabase instance = AppDatabase._();

  Database? _db;

  Future<Database> get database async {
    final existing = _db;
    if (existing != null) return existing;
    final dir = await getDatabasesPath();
    final path = p.join(dir, 'phoenix_field.sqlite');
    final opened = await openDatabase(
      path,
      version: 1,
      onCreate: _onCreate,
      onUpgrade: _onUpgrade,
      onOpen: (db) async {
        await db.execute('PRAGMA foreign_keys = ON');
        await db.execute('PRAGMA journal_mode = WAL');
      },
    );
    _db = opened;
    return opened;
  }

  Future<void> open() async {
    await database;
  }

  Future<void> _onCreate(Database db, int version) async {
    final batch = db.batch();
    batch.execute('''
      CREATE TABLE settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL
      )
    ''');
    batch.execute('''
      CREATE TABLE observers (
        id TEXT PRIMARY KEY,
        display_name TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
      )
    ''');
    batch.execute('''
      CREATE TABLE recordings (
        id TEXT PRIMARY KEY,
        file_name TEXT NOT NULL,
        relative_path TEXT NOT NULL,
        duration_ms INTEGER NOT NULL,
        sample_rate INTEGER,
        channels INTEGER,
        recorded_at TEXT NOT NULL,
        observer_id TEXT,
        note TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        sync_status TEXT NOT NULL DEFAULT 'pending',
        server_id TEXT,
        checksum TEXT,
        FOREIGN KEY (observer_id) REFERENCES observers(id)
      )
    ''');
    batch.execute('''
      CREATE TABLE annotations (
        id TEXT PRIMARY KEY,
        recording_id TEXT NOT NULL,
        start_ms INTEGER NOT NULL,
        end_ms INTEGER NOT NULL,
        species_slug TEXT NOT NULL,
        confidence INTEGER,
        note TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        sync_status TEXT NOT NULL DEFAULT 'pending',
        server_id TEXT,
        CHECK (end_ms > start_ms),
        FOREIGN KEY (recording_id) REFERENCES recordings(id) ON DELETE CASCADE
      )
    ''');
    batch.execute('''
      CREATE TABLE outbox (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        entity TEXT NOT NULL,
        entity_id TEXT NOT NULL,
        op TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        last_error TEXT,
        synced_at TEXT
      )
    ''');
    batch.execute('CREATE INDEX annotations_recording_idx ON annotations(recording_id)');
    batch.execute('CREATE INDEX outbox_pending_idx ON outbox(synced_at, event_id)');
    await batch.commit(noResult: true);
  }

  Future<void> _onUpgrade(Database db, int oldVersion, int newVersion) async {
    // Migrations go here. Version 1 is the first local prototype schema.
  }

  Future<String> observerId() async {
    final db = await database;
    final rows = await db.query(
      'settings',
      columns: ['value'],
      where: 'key = ?',
      whereArgs: ['observer_id'],
    );
    if (rows.isNotEmpty) return rows.first['value']! as String;

    final id = const Uuid().v4();
    final now = isoNow();
    await db.transaction((txn) async {
      await txn.insert('observers', {
        'id': id,
        'display_name': 'Наблюдатель',
        'created_at': now,
        'updated_at': now,
      });
      await txn.insert('settings', {
        'key': 'observer_id',
        'value': id,
        'updated_at': now,
      });
    });
    return id;
  }

  Future<String> getObserverName() async {
    final db = await database;
    final id = await observerId();
    final rows = await db.query(
      'observers',
      columns: ['display_name'],
      where: 'id = ?',
      whereArgs: [id],
    );
    if (rows.isEmpty) return '';
    return (rows.first['display_name'] as String?) ?? '';
  }

  Future<void> setObserverName(String name) async {
    final db = await database;
    final id = await observerId();
    final now = isoNow();
    await db.transaction((txn) async {
      await txn.update(
        'observers',
        {'display_name': name, 'updated_at': now},
        where: 'id = ?',
        whereArgs: [id],
      );
      await txn.update(
        'settings',
        {'updated_at': now},
        where: 'key = ?',
        whereArgs: ['observer_id'],
      );
    });
  }

  Future<void> _insertWithOutbox(
    String table,
    Map<String, Object?> row, {
    required String entity,
    required String entityId,
    required String op,
  }) async {
    final db = await database;
    await db.transaction((txn) async {
      await txn.insert(table, row);
      await txn.insert('outbox', {
        'entity': entity,
        'entity_id': entityId,
        'op': op,
        'payload_json': jsonEncode(row),
        'created_at': isoNow(),
        'attempts': 0,
      });
    });
  }

  Future<RecordingRow> createRecording({
    required String id,
    required String fileName,
    required String relativePath,
    required int durationMs,
    int? sampleRate,
    int? channels,
    DateTime? recordedAt,
    String note = '',
  }) async {
    final observer = await observerId();
    final now = isoNow();
    final row = RecordingRow(
      id: id,
      fileName: fileName,
      relativePath: relativePath,
      durationMs: durationMs,
      sampleRate: sampleRate,
      channels: channels,
      recordedAt: recordedAt ?? DateTime.now().toUtc(),
      observerId: observer,
      note: note,
      createdAt: now,
      updatedAt: now,
      syncStatus: 'pending',
    );
    await _insertWithOutbox(
      'recordings',
      row.toMap(),
      entity: 'recording',
      entityId: row.id,
      op: 'create',
    );
    return row;
  }

  Future<AnnotationRow> createAnnotation({
    required String recordingId,
    required int startMs,
    required int endMs,
    required String speciesSlug,
    int? confidence,
    String note = '',
  }) async {
    if (endMs <= startMs) {
      throw ArgumentError('end_ms must be greater than start_ms');
    }
    final now = isoNow();
    final row = AnnotationRow(
      id: const Uuid().v4(),
      recordingId: recordingId,
      startMs: startMs,
      endMs: endMs,
      speciesSlug: speciesSlug,
      confidence: confidence,
      note: note,
      createdAt: now,
      updatedAt: now,
      syncStatus: 'pending',
    );
    await _insertWithOutbox(
      'annotations',
      row.toMap(),
      entity: 'annotation',
      entityId: row.id,
      op: 'create',
    );
    return row;
  }

  Future<List<RecordingRow>> listRecordings() async {
    final db = await database;
    final rows = await db.rawQuery('''
      SELECT r.*,
        (SELECT COUNT(*) FROM annotations a WHERE a.recording_id = r.id) AS annotation_count
      FROM recordings r
      ORDER BY r.created_at DESC
    ''');
    return rows.map(RecordingRow.fromMap).toList();
  }

  Future<List<AnnotationRow>> listAnnotations(String recordingId) async {
    final db = await database;
    final rows = await db.query(
      'annotations',
      where: 'recording_id = ?',
      whereArgs: [recordingId],
      orderBy: 'start_ms ASC',
    );
    return rows.map(AnnotationRow.fromMap).toList();
  }

  Future<int> pendingCount() async {
    final db = await database;
    final rows = await db.rawQuery(
      'SELECT COUNT(*) AS n FROM outbox WHERE synced_at IS NULL',
    );
    return (rows.first['n'] as num?)?.toInt() ?? 0;
  }

  Future<int> recordingCount() async {
    final db = await database;
    final rows = await db.rawQuery('SELECT COUNT(*) AS n FROM recordings');
    return (rows.first['n'] as num?)?.toInt() ?? 0;
  }

  Future<int> annotationCount() async {
    final db = await database;
    final rows = await db.rawQuery('SELECT COUNT(*) AS n FROM annotations');
    return (rows.first['n'] as num?)?.toInt() ?? 0;
  }

  Future<List<Map<String, Object?>>> outboxRows({int limit = 50}) async {
    final db = await database;
    return db.query(
      'outbox',
      orderBy: 'event_id DESC',
      limit: limit,
    );
  }

  Future<Map<String, Object?>> exportPayload() async {
    final db = await database;
    final recordings = await db.query('recordings', orderBy: 'created_at ASC');
    final annotations = await db.query('annotations', orderBy: 'created_at ASC');
    final outbox = await db.query('outbox', orderBy: 'event_id ASC');
    return {
      'schema_version': 1,
      'exported_at': isoNow(),
      'note': 'Local export. Files are referenced by relative_path, not embedded.',
      'recordings': recordings,
      'annotations': annotations,
      'outbox': outbox,
    };
  }

  Future<File> exportJson(Directory docsDir) async {
    final payload = await exportPayload();
    final name = 'phoenix_export_${DateTime.now().millisecondsSinceEpoch}.json';
    final file = File(p.join(docsDir.path, name));
    await file.writeAsString(
      const JsonEncoder.withIndent('  ').convert(payload),
      flush: true,
    );
    return file;
  }

  Future<File> resolveRecordingFile(
    Directory docsDir,
    RecordingRow recording,
  ) async {
    final file = File(p.join(docsDir.path, recording.relativePath));
    if (!await file.exists()) {
      throw FileSystemException(
        'Recording file is missing',
        file.path,
      );
    }
    return file;
  }
}
