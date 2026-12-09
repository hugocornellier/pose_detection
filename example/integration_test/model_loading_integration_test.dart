// Model loading on a device: every PoseModels mode, every error reason an
// app can meet, host fallback, and detection equivalence across modes.
//
// The example app must first bundle its models with
// `dart run pose_detection:download_models` (no flags: --auto, which scans
// lib/ and finds every file the app uses) and list the folder
// `assets/pose_detection/models/` under `flutter: assets:`. CI does both.
//
//   flutter test integration_test/model_loading_integration_test.dart -d macos
//
// `--dart-define=POSE_MODELS_TEST_HOST=<url>` puts one extra host in front of
// the default hosts for the download tests (used only before the models-v3
// release exists). Without it the published defaults are tested.
//
// The web side of the same checks lives in test_harness/model_loading_web.

import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:integration_test/integration_test.dart';
import 'package:pose_detection/pose_detection.dart';

/// The person detector every detection loads. GitHub only.
const String testFile = 'yolox_tiny_person_512_float32.tflite';

/// The landmark model the standard detection loads, also on Hugging Face.
const String otherFile = 'pose_landmark_lite.tflite';

/// A file the standard detection does not load.
const String unusedFile = 'pose_landmark_full.tflite';

/// The models the standard detection loads; mode B bundles exactly these.
final Set<String> detectionModels = PoseDetector.modelFilesFor(
  landmarkModel: PoseLandmarkModel.lite,
).toSet();

/// A host nothing listens on (connection refused at once).
const String unreachableHost = 'http://127.0.0.1:9/models';

/// A real host that answers 404 for every model file.
const String missingFolderHost =
    'https://raw.githubusercontent.com/hugocornellier/pose_detection/'
    'main/no-such-folder';

/// The Hugging Face default host of this package.
final String huggingFaceHost = PoseModels.defaultHosts.firstWhere(
  (host) => host.contains('huggingface.co'),
);

const String _extraHost = String.fromEnvironment('POSE_MODELS_TEST_HOST');

/// The hosts of the download tests: the defaults, after [_extraHost] when
/// it is set.
final List<String>? _downloadHosts = _extraHost.isEmpty
    ? null
    : [_extraHost, ...PoseModels.defaultHosts];

const String _sampleImage = 'assets/samples/pose1.jpg';
const Duration _noHang = Duration(minutes: 3);

/// Runs the standard detection (YOLOX-tiny, then the [landmarkModel]
/// landmarks, on `pose1.jpg`, on the CPU) with [models] (null: the default,
/// [PoseModels.bundled]).
Future<List<Pose>> runDetection(
  PoseModels? models, {
  PoseLandmarkModel landmarkModel = PoseLandmarkModel.lite,
}) async {
  final detector = PoseDetector();
  await detector.initialize(
    landmarkModel: landmarkModel,
    performanceConfig: PerformanceConfig.disabled,
    models: models,
  );
  try {
    final data = await rootBundle.load(_sampleImage);
    return await detector.detect(data.buffer.asUint8List());
  } finally {
    await detector.dispose();
  }
}

/// Fails unless [actual] and [expected] are the same detection result.
///
/// The same model bytes on the same backend give the same result, so the
/// tolerances only absorb float rounding: 0.5 px for boxes and landmarks,
/// 1e-3 for scores.
void expectEquivalent(List<Pose> actual, List<Pose>? expected, String mode) {
  expect(expected, isNotNull, reason: '$mode: no mode A result');
  final e = expected!;
  expect(actual.length, e.length, reason: '$mode: detection count');
  for (var i = 0; i < actual.length; i++) {
    final why = '$mode: person $i';
    final a = actual[i];
    expect(a.score, closeTo(e[i].score, 1e-3), reason: '$why score');
    final ab = a.boundingBox;
    final eb = e[i].boundingBox;
    expect(ab.left, closeTo(eb.left, 0.5), reason: '$why left');
    expect(ab.top, closeTo(eb.top, 0.5), reason: '$why top');
    expect(ab.right, closeTo(eb.right, 0.5), reason: '$why right');
    expect(ab.bottom, closeTo(eb.bottom, 0.5), reason: '$why bottom');
    expect(a.landmarks.length, e[i].landmarks.length, reason: why);
    for (var k = 0; k < a.landmarks.length; k++) {
      final al = a.landmarks[k];
      final el = e[i].landmarks[k];
      expect(al.x, closeTo(el.x, 0.5), reason: '$why landmark $k x');
      expect(al.y, closeTo(el.y, 0.5), reason: '$why landmark $k y');
    }
  }
}

/// The expectations pose_detector_integration_test.dart holds for
/// `pose1.jpg`: one person, with the 33 BlazePose landmarks.
void expectBaseline(List<Pose> poses) {
  expect(poses, hasLength(1), reason: 'pose1.jpg: one person');
  for (final pose in poses) {
    expect(pose.score, greaterThanOrEqualTo(0.5));
    final box = pose.boundingBox;
    expect(box.right, greaterThan(box.left));
    expect(box.bottom, greaterThan(box.top));
    expect(pose.landmarks, hasLength(33));
  }
}

/// Fails unless [bytes] are exactly the published [name].
void expectVerified(String name, Uint8List bytes) {
  final entry = PoseModels.files.firstWhere((f) => f.name == name);
  expect(bytes.length, entry.sizeBytes, reason: name);
  expect(sha256.convert(bytes).toString(), entry.sha256, reason: name);
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  List<Pose>? bundledResult;

  Future<void> clearDownloads() => PoseModels.download().clearCache();

  group('A: models bundled by download_models --auto', () {
    test('every file the app uses is bundled and verified', () async {
      final models = PoseModels.bundled();
      final names = PoseModels.files.map((f) => f.name).toList();
      // The example lets the user pick every landmark model, so --auto
      // bundles all four files.
      expect(await models.missing(names), isEmpty);
      for (final name in names) {
        expectVerified(name, await models.load(name).timeout(_noHang));
      }
    });

    test('detection works with the bundled models', () async {
      bundledResult = await runDetection(PoseModels.bundled()).timeout(_noHang);
      expectBaseline(bundledResult!);
    });

    test('the default (no models argument) is the bundled mode', () async {
      final result = await runDetection(null).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'default');
    });

    test('boxes mode loads only the person detector', () async {
      final requested = <String>[];
      final bundled = PoseModels.bundled();
      final models = PoseModels.custom((name) {
        requested.add(name);
        return bundled.load(name);
      });
      final detector = PoseDetector();
      await detector
          .initialize(mode: PoseMode.boxes, models: models)
          .timeout(_noHang);
      await detector.dispose();
      expect(requested, [testFile]);
    });
  });

  group('B: only the chosen models bundled (--models)', () {
    test('detection works with only its own models bundled', () async {
      final bundle = _SubsetBundle(detectionModels);
      final result = await runDetection(
        PoseModels.bundled(bundle: bundle),
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'B');
      expect(bundle.served.toSet(), detectionModels);
    });

    test('an unbundled model fails with notBundled and the fix', () async {
      final models = PoseModels.bundled(bundle: _SubsetBundle(detectionModels));
      expect(await models.missing([unusedFile, testFile]), [unusedFile]);
      final error = await _failure(models.load(unusedFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.file, unusedFile);
      expect(
        error.message,
        contains('dart run pose_detection:download_models --models '),
      );
      expect(error.message, contains('- assets/pose_detection/models/'));
    });

    test('the real asset bundle reports a missing folder clearly', () async {
      final models = PoseModels.bundled(
        directory: 'assets/pose_detection/not_bundled',
      );
      expect(await models.isAvailable(testFile), isFalse);
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(
        error.message,
        contains('--out assets/pose_detection/not_bundled'),
      );
    });
  });

  group('C: models downloaded at runtime', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('download with progress, cache, remove and clearCache', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = PoseModels.download(
        hosts: _downloadHosts,
        httpClient: client,
      );
      final names = [testFile, otherFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events, isNotEmpty);
      expect(events.last.fraction, 1.0);
      expect(events.last.bytes, events.last.totalBytes);
      for (var i = 1; i < events.length; i++) {
        expect(
          events[i].fraction,
          greaterThanOrEqualTo(events[i - 1].fraction),
          reason: 'progress never goes back',
        );
      }
      expect(events.map((e) => e.file).toSet(), names.toSet());
      expect(await models.missing(names), isEmpty);
      final requests = client.requests;
      expect(requests, 2);

      // Served from the cache: a client that throws is never used.
      final offline = PoseModels.download(httpClient: _ThrowingClient());
      expectVerified(testFile, await offline.load(testFile));
      expectVerified(otherFile, await offline.load(otherFile));

      // Nothing left to download: one final event at 1.0, no request.
      final again = <ModelDownloadProgress>[];
      await models.download(names, onProgress: again.add);
      expect(again.single.fraction, 1.0);
      expect(client.requests, requests);

      await models.remove(testFile);
      expect(await models.isAvailable(testFile), isFalse);
      expect(await models.isAvailable(otherFile), isTrue);
      await models.clearCache();
      expect(await models.isAvailable(otherFile), isFalse);
    });

    test('concurrent loads of one file share one download', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = PoseModels.download(
        hosts: _downloadHosts,
        httpClient: client,
      );
      final results = await Future.wait([
        models.load(testFile),
        models.load(testFile),
        models.load(testFile),
      ]).timeout(_noHang);
      expect(client.requests, 1);
      for (final bytes in results) {
        expectVerified(testFile, bytes);
      }
    });

    test('detection works with downloads into a fresh cache', () async {
      final result = await runDetection(
        PoseModels.download(hosts: _downloadHosts),
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'C');
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('one bundled, one downloaded, one excluded (notAllowed)', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = PoseModels.bundledThenDownload(
        bundle: _SubsetBundle({testFile}),
        hosts: _downloadHosts,
        allowedModels: {otherFile},
        httpClient: client,
      );

      expectVerified(testFile, await models.load(testFile));
      expect(client.requests, 0, reason: 'bundled: no download');

      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      expect(client.requests, 1, reason: 'downloaded');

      final error = await _failure(models.load(unusedFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, unusedFile);
      expect(error.message, contains('excluded'));
      expect(client.requests, 1, reason: 'excluded: no network');

      // The full landmark model is excluded, so a detector that needs it
      // fails the same way.
      final detection = await _failure(
        runDetection(models, landmarkModel: PoseLandmarkModel.full),
      );
      expect(detection.reason, ModelErrorReason.notAllowed);
      expect(client.requests, 1, reason: 'excluded: still no network');
    });
  });

  group('custom loader', () {
    test('detection uses exactly the bytes the app supplies', () async {
      final requested = <String>[];
      final bundled = PoseModels.bundled();
      final models = PoseModels.custom((name) {
        requested.add(name);
        return bundled.load(name);
      });
      final result = await runDetection(models).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'custom');
      expect(requested.toSet(), detectionModels);
    });

    test('a failing custom loader surfaces its own error', () async {
      final models = PoseModels.custom(
        (name) => Future.error(StateError('custom loader failed for $name')),
      );
      await expectLater(
        runDetection(models).timeout(_noHang),
        throwsA(predicate((Object e) => '$e'.contains('custom loader failed'))),
      );
    });
  });

  group('errors and host fallback', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('wrong bytes from a custom host fail with checksumMismatch', () async {
      final wrong = MockClient(
        (request) async => http.Response.bytes(List.filled(1000, 7), 200),
      );
      final models = PoseModels.download(
        hosts: const ['https://models.example.com/pose'],
        attemptsPerHost: 2,
        httpClient: wrong,
      );
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.checksumMismatch);
      expect(error.file, testFile);
      expect(error.attempts, hasLength(2));
      expect(
        error.attempts.map((a) => a.reason),
        everyElement(ModelErrorReason.checksumMismatch),
      );
      expect(error.message, contains('models.example.com'));
      expect(await models.isAvailable(testFile), isFalse, reason: 'not cached');
    });

    test('an unreachable first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = PoseModels.download(
        hosts: [unreachableHost, huggingFaceHost],
        attemptsPerHost: 1,
        httpClient: client,
      );
      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      expect(client.urls, hasLength(2));
      expect(client.urls.first.host, '127.0.0.1');
      expect(client.urls.last.host, 'huggingface.co');
    });

    test('a 404 on the first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = PoseModels.download(
        hosts: [missingFolderHost, huggingFaceHost],
        httpClient: client,
      );
      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      // A 404 is not retried: one request per host.
      expect(client.urls, hasLength(2));
      expect(client.urls.first.host, 'raw.githubusercontent.com');
      expect(client.urls.last.host, 'huggingface.co');
    });

    test('a file no configured host carries fails with notFound', () async {
      // The YOLOX-tiny file is on GitHub only.
      final models = PoseModels.download(hosts: [huggingFaceHost]);
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.notFound);
      expect(error.file, testFile);
    });
  });
}

/// The [PoseModelException] [future] fails with, without hanging.
Future<PoseModelException> _failure(Future<Object?> future) async {
  final Object? error = await future
      .timeout(_noHang)
      .then<Object?>((_) => null, onError: (Object e) => e);
  expect(error, isA<PoseModelException>());
  return error! as PoseModelException;
}

/// The app's real asset bundle, limited to [models] of the default asset
/// folder: other model files behave as if they were not bundled. It has no
/// asset manifest, so the provider checks each file by loading it.
class _SubsetBundle extends CachingAssetBundle {
  _SubsetBundle(this.models);

  static const String _folder = 'assets/pose_detection/models/';

  final Set<String> models;
  final List<String> served = [];

  @override
  Future<ByteData> load(String key) async {
    if (key.startsWith(_folder)) {
      final name = key.substring(_folder.length);
      if (models.contains(name)) {
        served.add(name);
        return rootBundle.load(key);
      }
    }
    throw FlutterError('Unable to load asset: "$key".');
  }
}

/// A real HTTP client that records the URLs it requests.
class _CountingClient extends http.BaseClient {
  final http.Client _inner = http.Client();
  final List<Uri> urls = [];

  int get requests => urls.length;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) {
    urls.add(request.url);
    return _inner.send(request);
  }

  @override
  void close() => _inner.close();
}

/// A client that fails every request, to prove a load used no network.
class _ThrowingClient extends http.BaseClient {
  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) =>
      throw StateError('network used for ${request.url}');
}
