import 'dart:convert';
import 'dart:isolate';
import 'package:file_picker/file_picker.dart';
import 'package:flutter/services.dart';
import 'analysis_worker.dart';

String encodeReport(AnalysisPayload p, double hz, String format) {
  final rows = [
    for (var i = 0; i < p.beatCount; i++)
      {
        'seconds': p.peaks[i] / p.sampleRate,
        'class': 'NSVF'[p.pred[i]],
        'score': p.scores[i][p.pred[i]],
        'raw': p.proba[i][p.pred[i]],
      },
  ];
  if (format == 'csv') {
    return [
      'seconds,class,uncalibrated_score,raw,quality,source_hz,model,dsp,scope',
      for (final r in rows)
        "${r.values.join(',')},${p.quality['score']},$hz,3.1,3.2,research",
    ].join('\n');
  }
  return jsonEncode({
    'scope': 'Research only. Uncalibrated scores. No F prediction.',
    'model': 'HGB 3.1',
    'dsp': '3.2',
    'source_hz': hz,
    'unit': p.unit,
    'inverted': p.inverted,
    'analysis_hz': p.sampleRate,
    'duration_s': p.signal.length / p.sampleRate,
    'detected': p.detectedPeaks.length,
    'classified': p.beatCount,
    'quality': p.quality,
    'beats': rows,
  });
}

Future<void> saveResearch(
  AnalysisPayload p,
  double hz,
  String format,
  bool fa,
) async {
  late Uint8List bytes;
  if (format == 'pdf') {
    final summary = [
      'BioVanta ECG     /     HGB 3.1     /     DSP 3.2',
      fa ? 'گزارش پژوهشی نوار قلب' : 'Offline research summary',
      '$hz Hz    /    ${(p.signal.length / p.sampleRate).toStringAsFixed(1)} s',
      "${fa ? 'شناسایی' : 'Detected'}   ${p.detectedPeaks.length}     ${fa ? 'طبقه‌بندی' : 'Classified'}   ${p.beatCount}",
      'N   ${p.countOf(0)}     S   ${p.countOf(1)}     V   ${p.countOf(2)}',
      "${fa ? 'کیفیت تخمینی' : 'Quality heuristic'}   ${p.quality['score']} / 100",
      fa
          ? 'صرفاً پژوهشی، امتیازها کالیبره نیستند.'
          : 'Research only. Scores are uncalibrated.',
      fa
          ? 'هشت ثانیه نخست سیگنال فیلترشده'
          : 'First eight seconds of filtered signal',
    ];
    bytes = (await const MethodChannel('biovanta/research')
        .invokeMethod<Uint8List>('pdf', {
          'lines': summary,
          'trace': p.signal.take(8 * p.sampleRate).toList(),
          'rtl': fa,
        }))!;
  } else {
    bytes = await Isolate.run(() => utf8.encode(encodeReport(p, hz, format)));
  }
  await FilePicker.saveFile(
    fileName: 'biovanta-research.$format',
    bytes: bytes,
    mimeType: format == 'csv' ? 'text/csv' : 'application/$format',
  );
}
