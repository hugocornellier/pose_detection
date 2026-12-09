// Model loading in a real browser: the web side of
// example/integration_test/model_loading_integration_test.dart (the example
// app is FFI-only). Every mode, every error reason an app can meet, host
// fallback, CORS on the default web hosts (raw.githubusercontent.com and
// Hugging Face), and the web PoseDetector on the models it loads.
//
// First bundle one file (mode B, `--models`):
//   dart run pose_detection:download_models --models yolox_tiny_person_512_float32.tflite
// then run it with chromedriver on port 4444:
//   flutter drive --profile --driver=test_driver/integration_test.dart \
//     --target=integration_test/model_loading_web_test.dart \
//     -d web-server --browser-name=chrome
//
// `--dart-define=POSE_MODELS_TEST_HOST=<url>` puts one extra host in front of
// the default hosts for the download tests (used only before the models-v3
// release exists). Without it the published defaults are tested.

import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:integration_test/integration_test.dart';
import 'package:pose_detection/pose_detection.dart';

/// The one file the harness bundles (GitHub only).
const String bundledFile = 'yolox_tiny_person_512_float32.tflite';

/// A file it downloads (on GitHub and Hugging Face).
const String downloadFile = 'pose_landmark_lite.tflite';

/// A file it never allows.
const String excludedFile = 'pose_landmark_full.tflite';

/// A host nothing listens on (connection refused at once).
const String unreachableHost = 'http://127.0.0.1:9/models';

/// A real host that answers 404 (with CORS) for every model file.
const String missingFolderHost =
    'https://raw.githubusercontent.com/hugocornellier/pose_detection/'
    'main/no-such-folder';

/// The Hugging Face default host of the package.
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

void expectVerified(String name, Uint8List bytes) {
  final entry = PoseModels.files.firstWhere((f) => f.name == name);
  expect(bytes.length, entry.sizeBytes, reason: name);
  expect(sha256.convert(bytes).toString(), entry.sha256, reason: name);
}

/// Runs the web detector on `pose1.jpg` with [models], on the CPU (wasm).
Future<List<Pose>> runDetection(
  PoseModels models, {
  PoseMode mode = PoseMode.boxesAndLandmarks,
}) async {
  final detector = await PoseDetector.create(
    mode: mode,
    landmarkModel: PoseLandmarkModel.lite,
    models: models,
    liteRtAccelerator: 'wasm',
  ).timeout(_noHang);
  try {
    final data = await rootBundle.load(_sampleImage);
    return await detector.detect(data.buffer.asUint8List()).timeout(_noHang);
  } finally {
    await detector.dispose();
  }
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  Future<void> clearDownloads() => PoseModels.download().clearCache();

  test('runs in a browser', () {
    expect(kIsWeb, isTrue);
    // GitHub release downloads send no CORS headers, so the web hosts are
    // raw.githubusercontent.com and Hugging Face.
    expect(
      PoseModels.defaultHosts.where((h) => h.contains('/releases/download/')),
      isEmpty,
    );
  });

  group('B: one file bundled with download_models --models', () {
    test('the bundled file loads and is verified', () async {
      final models = PoseModels.bundled();
      expect(await models.missing([bundledFile, downloadFile]), [downloadFile]);
      expectVerified(bundledFile, await models.load(bundledFile));
    });

    test('an unbundled file fails with notBundled and the fix', () async {
      final error = await _failure(PoseModels.bundled().load(downloadFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.file, downloadFile);
      expect(
        error.message,
        contains(
          'dart run pose_detection:download_models --models $downloadFile',
        ),
      );
    });

    test('a missing asset folder fails with notBundled', () async {
      final models = PoseModels.bundled(
        directory: 'assets/pose_detection/not_bundled',
      );
      expect(await models.isAvailable(bundledFile), isFalse);
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(
        error.message,
        contains('--out assets/pose_detection/not_bundled'),
      );
    });

    test('boxes mode runs on the bundled person detector alone', () async {
      final poses = await runDetection(
        PoseModels.bundled(),
        mode: PoseMode.boxes,
      );
      expect(poses, hasLength(1), reason: 'pose1.jpg: one person');
      expect(poses.single.score, greaterThanOrEqualTo(0.5));
      expect(poses.single.landmarks, isEmpty);
    });
  });

  group('C: downloaded at runtime from the default web hosts', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('download with progress, cache, remove and clearCache', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = PoseModels.download(
        hosts: _downloadHosts,
        httpClient: client,
      );
      final names = [bundledFile, downloadFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events.last.fraction, 1.0);
      expect(events.last.bytes, events.last.totalBytes);
      for (var i = 1; i < events.length; i++) {
        expect(
          events[i].fraction,
          greaterThanOrEqualTo(events[i - 1].fraction),
        );
      }
      // The first default web host: raw.githubusercontent.com, with CORS.
      expect(client.urls.map((u) => u.host).toSet(), {
        'raw.githubusercontent.com',
      });
      expect(await models.missing(names), isEmpty);

      // Served from the browser cache: a client that throws is never used.
      final offline = PoseModels.download(httpClient: _ThrowingClient());
      expectVerified(bundledFile, await offline.load(bundledFile));
      expectVerified(downloadFile, await offline.load(downloadFile));

      await models.remove(bundledFile);
      expect(await models.isAvailable(bundledFile), isFalse);
      expect(await models.isAvailable(downloadFile), isTrue);
      await models.clearCache();
      expect(await models.isAvailable(downloadFile), isFalse);
    });

    test('concurrent loads of one file share one download', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = PoseModels.download(
        hosts: _downloadHosts,
        httpClient: client,
      );
      final results = await Future.wait([
        models.load(bundledFile),
        models.load(bundledFile),
      ]).timeout(_noHang);
      expect(client.requests, 1);
      for (final bytes in results) {
        expectVerified(bundledFile, bytes);
      }
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('one bundled, one downloaded, one excluded (notAllowed)', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = PoseModels.bundledThenDownload(
        hosts: _downloadHosts,
        allowedModels: {downloadFile},
        httpClient: client,
      );
      expectVerified(bundledFile, await models.load(bundledFile));
      expect(client.requests, 0, reason: 'bundled: no download');
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.requests, 1, reason: 'downloaded');
      final error = await _failure(models.load(excludedFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, excludedFile);
      expect(client.requests, 1, reason: 'excluded: no network');
    });

    test('landmarks run on a bundled and a downloaded model', () async {
      final poses = await runDetection(
        PoseModels.bundledThenDownload(hosts: _downloadHosts),
      );
      expect(poses, hasLength(1), reason: 'pose1.jpg: one person');
      expect(poses.single.landmarks, hasLength(33));
    });
  });

  test('custom loader: the bytes the app supplies', () async {
    final bundled = PoseModels.bundled();
    final requested = <String>[];
    final models = PoseModels.custom((name) {
      requested.add(name);
      return bundled.load(name);
    });
    expectVerified(bundledFile, await models.load(bundledFile));
    expect(requested, [bundledFile]);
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
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.checksumMismatch);
      expect(error.attempts, hasLength(2));
      expect(error.message, contains('models.example.com'));
    });

    test('Hugging Face alone serves its file (CORS)', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = PoseModels.download(
        hosts: [huggingFaceHost],
        httpClient: client,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.urls.single.host, 'huggingface.co');
    });

    test('an unreachable first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = PoseModels.download(
        hosts: [unreachableHost, huggingFaceHost],
        attemptsPerHost: 1,
        httpClient: client,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.urls.map((u) => u.host), ['127.0.0.1', 'huggingface.co']);
    });

    test('a 404 on the first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = PoseModels.download(
        hosts: [missingFolderHost, huggingFaceHost],
        httpClient: client,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.urls.map((u) => u.host), [
        'raw.githubusercontent.com',
        'huggingface.co',
      ]);
    });

    test('a file no configured host carries fails with notFound', () async {
      // The YOLOX-tiny file is on GitHub only.
      final models = PoseModels.download(hosts: [huggingFaceHost]);
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.notFound);
    });

    test('an unreachable host alone fails with offline and the fix', () async {
      final models = PoseModels.download(
        hosts: const [unreachableHost],
        attemptsPerHost: 1,
      );
      final error = await _failure(models.load(downloadFile));
      expect(error.reason, ModelErrorReason.offline);
      expect(error.message, contains('CORS'));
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
