class RecordingRow {
  final String id;
  final String fileName;
  final String relativePath;
  final int durationMs;
  final int? sampleRate;
  final int? channels;
  final DateTime recordedAt;
  final String observerId;
  final String note;
  final String createdAt;
  final String updatedAt;
  final String syncStatus;
  final String? serverId;
  final String? checksum;
  final int annotationCount;

  const RecordingRow({
    required this.id,
    required this.fileName,
    required this.relativePath,
    required this.durationMs,
    this.sampleRate,
    this.channels,
    required this.recordedAt,
    required this.observerId,
    required this.note,
    required this.createdAt,
    required this.updatedAt,
    required this.syncStatus,
    this.serverId,
    this.checksum,
    this.annotationCount = 0,
  });

  factory RecordingRow.fromMap(Map<String, Object?> map) {
    return RecordingRow(
      id: map['id']! as String,
      fileName: map['file_name']! as String,
      relativePath: map['relative_path']! as String,
      durationMs: (map['duration_ms'] as num?)?.toInt() ?? 0,
      sampleRate: (map['sample_rate'] as num?)?.toInt(),
      channels: (map['channels'] as num?)?.toInt(),
      recordedAt: DateTime.parse(map['recorded_at']! as String),
      observerId: (map['observer_id'] as String?) ?? '',
      note: (map['note'] as String?) ?? '',
      createdAt: map['created_at']! as String,
      updatedAt: map['updated_at']! as String,
      syncStatus: (map['sync_status'] as String?) ?? 'pending',
      serverId: map['server_id'] as String?,
      checksum: map['checksum'] as String?,
      annotationCount: (map['annotation_count'] as num?)?.toInt() ?? 0,
    );
  }

  Map<String, Object?> toMap() => {
        'id': id,
        'file_name': fileName,
        'relative_path': relativePath,
        'duration_ms': durationMs,
        'sample_rate': sampleRate,
        'channels': channels,
        'recorded_at': recordedAt.toUtc().toIso8601String(),
        'observer_id': observerId,
        'note': note,
        'created_at': createdAt,
        'updated_at': updatedAt,
        'sync_status': syncStatus,
        'server_id': serverId,
        'checksum': checksum,
      };
}

class AnnotationRow {
  final String id;
  final String recordingId;
  final int startMs;
  final int endMs;
  final String speciesSlug;
  final int? confidence;
  final String note;
  final String createdAt;
  final String updatedAt;
  final String syncStatus;
  final String? serverId;

  const AnnotationRow({
    required this.id,
    required this.recordingId,
    required this.startMs,
    required this.endMs,
    required this.speciesSlug,
    this.confidence,
    required this.note,
    required this.createdAt,
    required this.updatedAt,
    required this.syncStatus,
    this.serverId,
  });

  factory AnnotationRow.fromMap(Map<String, Object?> map) {
    return AnnotationRow(
      id: map['id']! as String,
      recordingId: map['recording_id']! as String,
      startMs: (map['start_ms'] as num?)?.toInt() ?? 0,
      endMs: (map['end_ms'] as num?)?.toInt() ?? 0,
      speciesSlug: (map['species_slug'] as String?) ?? 'unknown',
      confidence: (map['confidence'] as num?)?.toInt(),
      note: (map['note'] as String?) ?? '',
      createdAt: map['created_at']! as String,
      updatedAt: map['updated_at']! as String,
      syncStatus: (map['sync_status'] as String?) ?? 'pending',
      serverId: map['server_id'] as String?,
    );
  }

  Map<String, Object?> toMap() => {
        'id': id,
        'recording_id': recordingId,
        'start_ms': startMs,
        'end_ms': endMs,
        'species_slug': speciesSlug,
        'confidence': confidence,
        'note': note,
        'created_at': createdAt,
        'updated_at': updatedAt,
        'sync_status': syncStatus,
        'server_id': serverId,
      };
}
