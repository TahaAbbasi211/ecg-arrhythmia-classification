import 'dart:math' as math;
import 'resample.dart';

Map<String, dynamic> assessQuality(List<double> raw, double fs) {
  checkSampleRate(fs);
  final step = math.max(1, (2 * fs).round());
  final flags = <List<dynamic>>[];
  final counts = {'flat': 0, 'clipped': 0, 'rough': 0, 'drift': 0};
  var gap = 0, run = 0, bad = 0;
  var extreme = false;
  for (var start = 0; start < raw.length; start += step) {
    final end = math.min(start + step, raw.length);
    final values = <double>[];
    for (var i = start; i < end; i++) {
      if (raw[i].isFinite) {
        values.add(raw[i]);
        run = 0;
      } else {
        bad++;
        gap = math.max(gap, ++run);
      }
    }
    final issues = <String>[if (values.length != end - start) 'missing'];
    final lo = values.isEmpty ? 0.0 : values.reduce(math.min);
    final hi = values.isEmpty ? 0.0 : values.reduce(math.max);
    if (hi > 1e50 || lo < -1e50) {
      extreme = true;
      issues.add('range');
    } else if (hi == lo) {
      issues.add('flat');
    } else {
      if (values.length >= 20 &&
          values.where((v) => v == lo || v == hi).length / values.length >
              .15) {
        issues.add('clipped');
      }
      var diff = 0.0;
      for (var i = 2; i < values.length; i++) {
        diff += (values[i] - 2 * values[i - 1] + values[i - 2]).abs();
      }
      if (values.length > 2 &&
          diff / (values.length - 2) / (hi - lo) > .05 * math.sqrt(360 / fs)) {
        issues.add('rough');
      }
    }
    if (hi > lo &&
        values.length >= step * .9 &&
        values.length >= 20 &&
        !issues.contains('range')) {
      final n = values.length ~/ 10;
      final means = [
        for (var j = 0; j < 10; j++)
          values.sublist(n * j, n * (j + 1)).reduce((a, b) => a + b) / n,
      ];
      if ((means.reduce(math.max) - means.reduce(math.min)) / (hi - lo) > .55) {
        issues.add('drift');
      }
    }
    if (issues.isNotEmpty) {
      flags.add([start, end, issues]);
      for (final k in counts.keys.toList()) {
        if (issues.contains(k)) {
          counts[k] = counts[k]! + end - start;
        }
      }
    }
  }
  final f = counts.map((k, n) => MapEntry(k, n / math.max(1, raw.length)));
  final missing = raw.isEmpty ? 1.0 : bad / raw.length;
  final risk =
      2 * f['flat']! +
      .5 * f['clipped']! +
      .65 * f['rough']! +
      1.4 * f['drift']! +
      5 * missing;
  final unusable =
      extreme ||
      missing > .05 ||
      gap / fs > .5 ||
      f['flat']! >= .95 ||
      raw.length < 5;
  final score = unusable ? 0 : math.max(0, (100 * (1 - risk)).round());
  final category = unusable
      ? 'unusable'
      : score < 65
      ? 'poor'
      : score < 95 || flags.isNotEmpty
      ? 'acceptable'
      : 'excellent';
  return {
    'version': 1,
    'score': score,
    'category': category,
    'missing': missing,
    'windows': flags,
    ...f,
  };
}
