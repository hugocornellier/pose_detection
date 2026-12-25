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

// sha256Hex is the package's own SHA-256, not part of its public API.
// ignore_for_file: implementation_imports

import 'dart:js_interop';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_litert/model_loading.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:pose_detection/pose_detection.dart';
import 'package:web/web.dart' as web;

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
  expect(sha256Hex(bytes), entry.sha256, reason: name);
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
      final fetcher = _CountingFetcher();
      final models = PoseModels.download(
        hosts: _downloadHosts,
        fetcher: fetcher,
      );
      final names = [bundledFile, downloadFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events.last.fraction, 1.0);
      expect(events.last.bytes, events.last.totalBytes);
      // fetch's body is read with a stream reader: progress moves while
      // each file arrives.
      for (final name in names) {
        final partial = events.where(
          (e) => e.file == name && e.fileBytes < e.fileTotal,
        );
        expect(partial.length, greaterThan(1), reason: '$name progress');
      }
      // The web cache is Cache Storage, not a folder.
      expect(await models.debugCacheDirectory(bundledFile), isNull);
      for (var i = 1; i < events.length; i++) {
        expect(
          events[i].fraction,
          greaterThanOrEqualTo(events[i - 1].fraction),
        );
      }
      // The first default web host: raw.githubusercontent.com, with CORS.
      expect(fetcher.urls.map((u) => u.host).toSet(), {
        'raw.githubusercontent.com',
      });
      expect(await models.missing(names), isEmpty);

      // Served from the browser cache: a fetcher that throws is never used.
      final offline = PoseModels.download(fetcher: _ThrowingFetcher());
      expectVerified(bundledFile, await offline.load(bundledFile));
      expectVerified(downloadFile, await offline.load(downloadFile));

      await models.remove(bundledFile);
      expect(await models.isAvailable(bundledFile), isFalse);
      expect(await models.isAvailable(downloadFile), isTrue);
      // clearCache removes only the package's model entries: another entry
      // in the same Cache Storage cache stays.
      final version = PoseModels.files.first.version;
      final cache = await web.window.caches
          .open('pose_detection-$version')
          .toDart;
      const foreignKey = 'https://model-cache.invalid/app_entry.txt';
      await cache.put(foreignKey.toJS, web.Response('kept'.toJS)).toDart;
      await models.clearCache();
      expect(await models.isAvailable(downloadFile), isFalse);
      expect(await cache.match(foreignKey.toJS).toDart, isNotNull);
      await cache.delete(foreignKey.toJS).toDart;
    });

    test('concurrent loads of one file share one download', () async {
      final fetcher = _CountingFetcher();
      final models = PoseModels.download(
        hosts: _downloadHosts,
        fetcher: fetcher,
      );
      final results = await Future.wait([
        models.load(bundledFile),
        models.load(bundledFile),
      ]).timeout(_noHang);
      expect(fetcher.requests, 1);
      for (final bytes in results) {
        expectVerified(bundledFile, bytes);
      }
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('one bundled, one downloaded, one excluded (notAllowed)', () async {
      final fetcher = _CountingFetcher();
      final models = PoseModels.bundledThenDownload(
        hosts: _downloadHosts,
        allowedModels: {downloadFile},
        fetcher: fetcher,
      );
      expectVerified(bundledFile, await models.load(bundledFile));
      expect(fetcher.requests, 0, reason: 'bundled: no download');
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(fetcher.requests, 1, reason: 'downloaded');
      final error = await _failure(models.load(excludedFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, excludedFile);
      expect(fetcher.requests, 1, reason: 'excluded: no network');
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
      final models = PoseModels.download(
        hosts: const ['https://models.example.com/pose'],
        attemptsPerHost: 2,
        fetcher: _WrongBytesFetcher(),
      );
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.checksumMismatch);
      expect(error.attempts, hasLength(2));
      expect(error.message, contains('models.example.com'));
    });

    test('Hugging Face alone serves its file (CORS)', () async {
      final fetcher = _CountingFetcher();
      final models = PoseModels.download(
        hosts: [huggingFaceHost],
        fetcher: fetcher,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(fetcher.urls.single.host, 'huggingface.co');
    });

    test('an unreachable first host falls back to Hugging Face', () async {
      final fetcher = _CountingFetcher();
      final models = PoseModels.download(
        hosts: [unreachableHost, huggingFaceHost],
        attemptsPerHost: 1,
        fetcher: fetcher,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(fetcher.urls.map((u) => u.host), ['127.0.0.1', 'huggingface.co']);
    });

    test('a 404 on the first host falls back to Hugging Face', () async {
      final fetcher = _CountingFetcher();
      final models = PoseModels.download(
        hosts: [missingFolderHost, huggingFaceHost],
        fetcher: fetcher,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(fetcher.urls.map((u) => u.host), [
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

/// The built-in fetcher, recording the URL of each download.
///
/// The loader asks a host again after a failure that may go away (a network
/// error, a timeout, HTTP 408, 429 or 5xx), and the real hosts have those now
/// and then. Such a retry is still the same download, so it is not recorded
/// again. Any other repeated request is, a second one after a 404 included.
class _CountingFetcher extends ModelFetcher {
  final ModelFetcher _inner = ModelFetcher.platform();
  final List<Uri> urls = [];
  final Set<Uri> _mayRetry = {};

  int get requests => urls.length;

  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    if (!_mayRetry.remove(uri)) urls.add(uri);
    final ModelFetchResponse response;
    try {
      response = await _inner.get(uri);
    } catch (_) {
      _mayRetry.add(uri);
      rethrow;
    }
    final status = response.statusCode;
    if (status == 408 || status == 429 || status >= 500) _mayRetry.add(uri);
    return ModelFetchResponse(
      statusCode: status,
      contentLength: response.contentLength,
      body: response.body.handleError((Object error, StackTrace stack) {
        _mayRetry.add(uri);
        Error.throwWithStackTrace(error, stack);
      }),
    );
  }
}

/// A fetcher that fails every request, to prove a load used no network.
class _ThrowingFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) =>
      throw StateError('network used for $uri');
}

/// A fetcher that answers every request with 1000 wrong bytes.
class _WrongBytesFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) async => ModelFetchResponse(
    statusCode: 200,
    contentLength: 1000,
    body: Stream.value(List.filled(1000, 7)),
  );
}
