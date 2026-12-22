import 'dart:convert';
import 'dart:io';
import 'package:ecg_beat_classifier/data/analysis_worker.dart';
import 'package:ecg_beat_classifier/data/signal_parser.dart';
import 'package:ecg_beat_classifier/data/research_report.dart';
import 'package:ecg_beat_classifier/ecg/analyze.dart';
import 'package:ecg_beat_classifier/ecg/hgb_model.dart';
import 'package:ecg_beat_classifier/ecg/quality.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final cases =
      jsonDecode(File('../export/regression.json').readAsStringSync())
          as Map<String, dynamic>;
  final sample = parseSignalText(
    File('assets/samples/record_100.csv').readAsStringSync(),
  ).values;
  final model = File('assets/ecg_model_v3.json').readAsStringSync();
  final config = File('assets/ecg_config.json').readAsStringSync();
  for (final key in cases.keys) {
    test('Portable parity and local reports · $key', () async {
      final ref = cases[key];
      final hz = (ref['rate'] as num).toDouble();
      final x = <double>[
        for (var i = 0; i < sample.length; i++)
          if ((key != '180hz' || i.isEven) && (key != 'short' || i < 3600))
            switch (key) {
              'flat' => 0.0,
              'drop' => sample[i] * (i >= sample.length ~/ 2 ? 0.2 : 1.0),
              'noise' => sample[i] + ((i * 17 % 37) - 18) * .012,
              _ => sample[i],
            },
      ];
      final p = await analyzeInIsolate(
        raw: x,
        task: AnalysisTask(),
        sourceFs: hz,
        configJson: config,
        modelJson: model,
      );
      expect(p.quality, ref['quality']);
      expect(p.peaks, ref['peaks']);
      expect(p.pred, ref['pred']);
      if (key == 'flat') return;
      final detail = EcgAnalyzer(
        config: EcgConfig.fromJson(jsonDecode(config)),
        model: HgbModel.fromJson(jsonDecode(model)),
      ).analyze(x, hz);
      for (final check in ref['checks']) {
        final int i = check['index'];
        for (var j = 0; j < 84; j++) {
          expect(detail.features[i][j], closeTo(check['features'][j], 1e-10));
        }
        for (final k in check['effects'].keys) {
          expect(p.effects[i][k], closeTo(check['effects'][k], 1e-10));
        }
      }
      for (var i = 0; i < p.beatCount; i++) {
        for (var c = 0; c < 4; c++) {
          expect(p.proba[i][c], closeTo(ref['raw'][i][c], 1e-6));
          expect(p.scores[i][c], closeTo(ref['scores'][i][c], 1e-6));
        }
      }
      expect(
        jsonDecode(encodeReport(p, hz, 'json'))['classified'],
        p.beatCount,
      );
      expect(encodeReport(p, hz, 'csv').split('\n').length, p.beatCount + 1);
    });
  }
  test('Quality refuses missing input', () {
    expect(
      assessQuality(List.filled(720, double.nan), 360)['category'],
      'unusable',
    );
  });
  test("Cancelled analysis never returns stale data", () async {
    final task = AnalysisTask();
    final f = analyzeInIsolate(
      raw: sample,
      sourceFs: 360,
      configJson: config,
      modelJson: model,
      task: task,
    );
    task.cancel();
    await expectLater(f, throwsStateError);
  });
}
