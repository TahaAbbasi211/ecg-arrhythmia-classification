/// Data layer: bundled sample records.
library;

/// A built-in demo record.
class SampleRecord {
  const SampleRecord({
    required this.id,
    required this.title,
    required this.subtitle,
    required this.assetPath,
  });

  final String id;
  final String title;
  final String subtitle;
  final String assetPath;
}

const List<SampleRecord> sampleRecords = [
  SampleRecord(
    id: '200',
    title: 'Record 200',
    subtitle: '60 s · several ventricular beats',
    assetPath: 'assets/samples/record_200.csv',
  ),
  SampleRecord(
    id: '100',
    title: 'Record 100',
    subtitle: '60 s · clean normal rhythm',
    assetPath: 'assets/samples/record_100.csv',
  ),
  SampleRecord(
    id: '233',
    title: 'Record 233',
    subtitle: '60 s · mixed rhythm',
    assetPath: 'assets/samples/record_233.csv',
  ),
];
