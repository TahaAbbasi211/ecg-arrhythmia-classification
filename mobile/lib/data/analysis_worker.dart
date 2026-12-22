/// Runs the analysis in a background isolate so the UI never freezes.
library;

import 'dart:convert';
import 'dart:isolate';

import '../ecg/analyze.dart';
import '../ecg/constants.dart';
import '../ecg/quality.dart';
import '../ecg/hgb_model.dart';

/// A flat, isolate-friendly result: plain lists only.
class AnalysisPayload {
  AnalysisPayload({
    required this.signal,
    required this.peaks,
    required this.pred,
    required this.proba,
    List<List<double>>? scores,
    required this.sampleRate,
    required this.medianRr,
    required this.heartRate,
    this.quality = const {},
    this.unit = 'millivolt',
    this.inverted = false,
    this.effects = const [],
    this.p1 = 0.0,
    this.p99 = 0.0,
    this.detectedPeaks = const <int>[],
  }) : scores =
           scores ??
           [for (final p in proba) effectiveScores(p, decisionWeights)];

  final Map<String, dynamic> quality;
  final String unit;
  final bool inverted;
  final List<Map<String, double>> effects;
  final List<double> signal;
  final List<int> peaks;
  final List<int> detectedPeaks;
  final List<int> pred;
  final List<List<double>> proba;
  final List<List<double>> scores;
  final int sampleRate;
  final double? medianRr;
  final double? heartRate;

  /// 1st and 99th percentile of the filtered signal. The plot scales its
  /// vertical axis to these, so one spike cannot squash the whole trace.
  final double p1;
  final double p99;

  int get beatCount => pred.length;

  int countOf(int classIndex) => pred.where((p) => p == classIndex).length;
}

class _Request {
  _Request(
    this.raw,
    this.sourceFs,
    this.configJson,
    this.modelJson,
    this.unit,
    this.inverted,
  );
  final String unit;
  final bool inverted;

  final List<double> raw;
  final double sourceFs;
  final String configJson;
  final String modelJson;
}

AnalysisPayload _run(_Request req) {
  // jsonDecode and tree building happen here, off the UI thread.
  final quality = assessQuality(req.raw, req.sourceFs);
  if (req.raw.length * fs / req.sourceFs > 10000000) {
    throw ArgumentError('Check rate or split recording');
  }
  final payload = jsonDecode(req.modelJson) as Map<String, dynamic>;
  final names = (payload['feature_names'] as List).cast<String>();
  final config = EcgConfig.fromJson(
    jsonDecode(req.configJson) as Map<String, dynamic>,
  );
  final model = HgbModel.fromJson(payload);
  if (config.schemaVersion != 3 ||
      model.schemaVersion != 3 ||
      model.featureCount != featureCount ||
      config.featureCount != featureCount ||
      config.sampleRate != fs ||
      config.preSamples != pre ||
      config.postSamples != post ||
      model.classes.join(',') != '0,1,2' ||
      model.nClasses != 4 ||
      names.length != featureCount ||
      model.decisionWeights.join(',') != decisionWeights.join(',') ||
      config.weights.join(',') != decisionWeights.join(',')) {
    throw const FormatException('Incompatible ECG bundle');
  }
  if (quality['category'] == 'unusable') {
    return AnalysisPayload(
      signal: const [],
      peaks: const [],
      pred: const [],
      proba: const [],
      sampleRate: fs,
      medianRr: null,
      heartRate: null,
      quality: quality,
    );
  }
  final result = EcgAnalyzer(
    config: config,
    model: model,
  ).analyze(req.raw, req.sourceFs);
  final effects = <Map<String, double>>[];
  for (var i = 0; i < result.beatCount; i++) {
    final delta = model.explain(result.features[i], result.pred[i]);
    final order = List.generate(delta.length, (j) => j)
      ..sort((a, b) => delta[b].abs().compareTo(delta[a].abs()));
    effects.add({for (final j in order.take(5)) names[j]: delta[j]});
  }
  return AnalysisPayload(
    effects: effects,
    unit: req.unit,
    inverted: req.inverted,
    quality: quality,
    signal: result.signal,
    peaks: result.peaks,
    detectedPeaks: result.detectedPeaks,
    pred: result.pred,
    proba: result.proba,
    scores: result.scores,
    sampleRate: result.sampleRate,
    medianRr: result.medianRr,
    heartRate: result.heartRate,
    p1: result.p1,
    p99: result.p99,
  );
}

/// Single-use handle for cancelling expensive local processing.
class AnalysisTask {
  Isolate? _isolate;
  bool _cancelled = false;
  void cancel() {
    _cancelled = true;
    _isolate?.kill(priority: Isolate.immediate);
  }
}

void _process((_Request, SendPort) input) {
  try {
    final result = _run(input.$1);
    Isolate.exit(input.$2, result);
  } catch (e) {
    input.$2.send(e.toString());
  }
}

Future<AnalysisPayload> analyzeInIsolate({
  required List<double> raw,
  required double sourceFs,
  required String configJson,
  required String modelJson,
  String unit = 'millivolt',
  bool inverted = false,
  AnalysisTask? task,
}) async {
  final request = _Request(
    raw,
    sourceFs,
    configJson,
    modelJson,
    unit,
    inverted,
  );
  if (task == null) return Isolate.run(() => _run(request));
  final messages = ReceivePort();
  try {
    if (task._cancelled) throw StateError('Analysis cancelled');
    final isolate = await Isolate.spawn(
      _process,
      (request, messages.sendPort),
      onExit: messages.sendPort,
      onError: messages.sendPort,
    );
    task._isolate = isolate;
    if (task._cancelled) task.cancel();
    final value = await messages.first;
    if (task._cancelled || value == null) {
      throw StateError('Analysis cancelled');
    }
    if (value is! AnalysisPayload) throw FormatException(value.toString());
    return value;
  } finally {
    task._isolate = null;
    messages.close();
  }
}
