import 'package:flutter/material.dart';
import '../data/analysis_worker.dart';
import '../data/research_report.dart';
import '../l10n/strings.dart';

String qualityLabel(Map<String, dynamic> q, bool fa) {
  final label = fa
      ? {
          'excellent': 'عالی',
          'acceptable': 'قابل قبول',
          'poor': 'ضعیف',
          'unusable': 'غیرقابل استفاده',
        }[q['category']]
      : q['category'];
  return "${fa ? 'کیفیت تخمینی' : 'Quality heuristic'}  ${q['score']}/100 · $label";
}

class ResearchPanel extends StatelessWidget {
  const ResearchPanel({
    super.key,
    required this.data,
    required this.hz,
    required this.jump,
  });
  final AnalysisPayload data;
  final double hz;
  final ValueChanged<int> jump;

  @override
  Widget build(BuildContext context) {
    final fa = isPersian(context);
    final q = data.quality;
    final flags = (q['windows'] as List?) ?? [];
    final names = fa
        ? {
            'flat': 'خط صاف',
            'rough': 'نویز',
            'clipped': 'برش دامنه',
            'drift': 'رانش',
            'missing': 'نمونه گمشده',
          }
        : <String, String>{};
    return ExpansionTile(
      tilePadding: EdgeInsets.zero,
      title: Text(
        qualityLabel(q, fa),
        style: Theme.of(context).textTheme.titleSmall,
      ),
      subtitle: Text(
        "${fa ? 'بازپخش' : 'Playback'} · $hz Hz · ${data.detectedPeaks.length} ${fa ? 'قله' : 'peaks'} · ${data.beatCount} ${fa ? 'ضربان تحلیل‌شده' : 'classified'}",
      ),
      children: [
        Text(
          fa
              ? 'کیفیت تقریبی است. اتصال الکترود، حرکت و نرخ نمونه‌برداری را بررسی کنید.'
              : 'Heuristic only. Check electrode contact, motion and sample rate.',
        ),
        for (final w in flags.take(4))
          Text(
            "${(w[0] / hz).toStringAsFixed(1)}–${(w[1] / hz).toStringAsFixed(1)} s · ${[for (final k in w[2]) names[k] ?? k].join(', ')}",
          ),
        if (flags.length > 4)
          Text(
            fa
                ? 'همه بازه‌ها در JSON ثبت می‌شوند.'
                : 'All flagged windows are in the JSON report.',
          ),
        TextField(
          keyboardType: TextInputType.text,
          decoration: InputDecoration(
            labelText: fa
                ? 'شماره ضربان یا زمان مثل 12s'
                : 'Beat number or time such as 12s',
            prefixIcon: const Icon(Icons.search),
          ),
          onSubmitted: (v) {
            final value = v.trim();
            final t = value.endsWith('s');
            final n = double.tryParse(
              t ? value.substring(0, value.length - 1) : value,
            );
            if (n == null || !n.isFinite || n < 0) return;
            final i = t
                ? data.peaks.indexWhere((p) => p / data.sampleRate >= n)
                : n.toInt() - 1;
            if (i >= 0 && i < data.beatCount) jump(i);
          },
        ),
        Wrap(
          children: [
            for (final f in ['csv', 'json', 'pdf'])
              TextButton.icon(
                icon: const Icon(Icons.save_alt),
                label: Text(f.toUpperCase()),
                onPressed: () async {
                  try {
                    await saveResearch(data, hz, f, fa);
                  } catch (_) {
                    if (context.mounted) {
                      ScaffoldMessenger.of(context).showSnackBar(
                        SnackBar(
                          content: Text(
                            fa ? 'خطا در ذخیره گزارش' : 'Could not save report',
                          ),
                        ),
                      );
                    }
                  }
                },
              ),
          ],
        ),
      ],
    );
  }
}

class WhyBeat extends StatelessWidget {
  const WhyBeat({super.key, required this.effects});
  final Map<String, double> effects;
  @override
  Widget build(BuildContext context) {
    final fa = isPersian(context);
    final scale = effects.values.fold(
      1e-9,
      (double m, v) => v.abs() > m ? v.abs() : m,
    );
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              fa ? 'چرا این ضربان؟' : 'Why This Beat?',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            Text(
              fa
                  ? 'اثر تقریبی مسیر درخت بر لاجیت کلاس انتخابی. نواحی موج تخمینی هستند.'
                  : 'Approximate tree-path effects on the chosen raw logit. Wave regions are estimates.',
            ),
            for (final e in effects.entries)
              Directionality(
                textDirection: TextDirection.ltr,
                child: Column(
                  children: [
                    const SizedBox(height: 8),
                    Row(
                      children: [
                        Expanded(child: Text(e.key)),
                        Text(
                          '${e.value >= 0 ? "+" : ""}${e.value.toStringAsFixed(3)}',
                        ),
                      ],
                    ),
                    LinearProgressIndicator(
                      value: e.value.abs() / scale,
                      color: e.value >= 0 ? Colors.teal : Colors.deepOrange,
                    ),
                  ],
                ),
              ),
          ],
        ),
      ),
    );
  }
}
