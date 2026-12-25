import 'dart:math';

import 'package:material_ui/material_ui.dart';

class WaveformPainter extends CustomPainter {
  final List<double> peaks;
  final double startRatio;
  final double endRatio;
  final double positionRatio;

  const WaveformPainter({
    required this.peaks,
    required this.startRatio,
    required this.endRatio,
    required this.positionRatio,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final background = Paint()..color = const Color(0xFFE8EEF2);
    canvas.drawRect(Offset.zero & size, background);

    if (peaks.isEmpty) return;

    final barWidth = size.width / peaks.length;
    final selectedPaint = Paint()..color = const Color(0xFF0B6E4F);
    final idlePaint = Paint()..color = const Color(0xFF7D939F);

    for (var i = 0; i < peaks.length; i++) {
      final ratio = i / peaks.length;
      final selected = ratio >= startRatio && ratio <= endRatio;
      final height = (peaks[i] * size.height * 0.82).clamp(2.0, size.height).toDouble();
      final rect = Rect.fromLTWH(
        i * barWidth + 0.5,
        (size.height - height) / 2,
        max(barWidth - 1, 1),
        height,
      );
      canvas.drawRect(rect, selected ? selectedPaint : idlePaint);
    }

    final borderPaint = Paint()
      ..color = const Color(0xFFD35400)
      ..strokeWidth = 2;
    canvas.drawLine(
      Offset(startRatio * size.width, 0),
      Offset(startRatio * size.width, size.height),
      borderPaint,
    );
    canvas.drawLine(
      Offset(endRatio * size.width, 0),
      Offset(endRatio * size.width, size.height),
      borderPaint,
    );

    if (positionRatio > 0 && positionRatio <= 1) {
      final playhead = Paint()
        ..color = const Color(0xFFB00020)
        ..strokeWidth = 2;
      canvas.drawLine(
        Offset(positionRatio * size.width, 0),
        Offset(positionRatio * size.width, size.height),
        playhead,
      );
    }
  }

  @override
  bool shouldRepaint(WaveformPainter oldDelegate) {
    return oldDelegate.peaks != peaks ||
        oldDelegate.startRatio != startRatio ||
        oldDelegate.endRatio != endRatio ||
        oldDelegate.positionRatio != positionRatio;
  }
}
