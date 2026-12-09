// The usage map that `download_models --auto` reads must pick the files each
// detector configuration loads (PoseDetector.modelFilesFor). The map has no
// gate for `mode`, so it always counts the landmark model; that matches
// modelFilesFor for every mode except PoseMode.boxes, where --auto fetches
// one landmark file the app does not load (conservative, never missing).

import 'package:flutter_test/flutter_test.dart';
import 'package:pose_detection/src/model_loading/core/model_usage_scanner.dart';
import 'package:pose_detection/src/model_loading/pose_detection_model_manifest.dart';
import 'package:pose_detection/src/pose_model_files.dart';
import 'package:pose_detection/src/types.dart';

List<String> _sorted(Iterable<String> files) => files.toList()..sort();

List<String> _scan(String source) {
  final scan = scanModelUsage(poseDetectionModelManifest, {
    'lib/main.dart': source,
  });
  expect(scan.used, isTrue, reason: source);
  return _sorted(scan.files);
}

void main() {
  for (final call in ['PoseDetector.create', 'PoseDetectorCore']) {
    for (final model in PoseLandmarkModel.values) {
      final source =
          'final d = await $call(landmarkModel: PoseLandmarkModel.${model.name});';
      test(source, () {
        expect(_scan(source), _sorted(poseModelFilesFor(landmarkModel: model)));
      });
    }

    test('$call() with the defaults', () {
      expect(_scan('final d = await $call();'), _sorted(poseModelFilesFor()));
    });
  }

  test('PoseDetector() then initialize(landmarkModel: ...) also takes it', () {
    final files = _scan(
      'final d = PoseDetector();\n'
      'await d.initialize(landmarkModel: PoseLandmarkModel.lite);',
    );
    expect(
      files,
      containsAll(poseModelFilesFor(landmarkModel: PoseLandmarkModel.lite)),
    );
  });

  test('boxes mode is a superset of what it loads (no mode gate)', () {
    final files = _scan(
      'final d = await PoseDetector.create(mode: PoseMode.boxes);',
    );
    expect(files, containsAll(poseModelFilesFor(mode: PoseMode.boxes)));
    expect(files, contains(poseDetectorModelFile));
  });

  test('the enum shorthand is read as a constant', () {
    expect(
      _scan('final d = await PoseDetector.create(landmarkModel: .full);'),
      _sorted(poseModelFilesFor(landmarkModel: PoseLandmarkModel.full)),
    );
  });

  test('a non-constant choice takes every file it could need', () {
    final scan = scanModelUsage(poseDetectionModelManifest, {
      'lib/main.dart':
          'final d = await PoseDetector.create(landmarkModel: chosen);',
    });
    expect(
      _sorted(scan.files),
      _sorted({
        for (final model in PoseLandmarkModel.values)
          ...poseModelFilesFor(landmarkModel: model),
      }),
    );
    expect(scan.reasons.join('\n'), contains('is not a constant'));
  });

  test('every model file of the manifest is reachable from the map', () {
    final all = _sorted({
      for (final model in PoseLandmarkModel.values)
        ...poseModelFilesFor(landmarkModel: model),
    });
    expect(_sorted(poseDetectionModelManifest.files.map((f) => f.name)), all);
  });

  test('modelFilesFor loads no landmark model in boxes mode', () {
    expect(poseModelFilesFor(mode: PoseMode.boxes), [poseDetectorModelFile]);
    expect(poseModelFilesFor(), [
      poseDetectorModelFile,
      'pose_landmark_heavy.tflite',
    ]);
  });
}
