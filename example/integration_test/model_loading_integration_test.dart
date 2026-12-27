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

// sha256Hex is the package's own SHA-256, not part of its public API.
// ignore_for_file: implementation_imports

import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_litert/model_loading.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:path_provider/path_provider.dart';
import 'package:pose_detection/pose_detection.dart';

/// The person detector every detection loads.
const String testFile = 'yolox_tiny_person_512_float32.tflite';

/// The landmark model the standard detection loads.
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

/// The default hosts with Hugging Face first. The others are asked when it
/// does not answer.
final List<String> huggingFaceFirst = {
  huggingFaceHost,
  ...PoseModels.defaultHosts,
}.toList();

const String _extraHost = String.fromEnvironment('POSE_MODELS_TEST_HOST');

/// The hosts of the download tests: the defaults, after [_extraHost] when
/// it is set.
final List<String>? _downloadHosts = _extraHost.isEmpty
    ? null
    : [_extraHost, ...PoseModels.defaultHosts];

const String _sampleImage = 'assets/samples/pose1.jpg';
const Duration _noHang = Duration(minutes: 3);

/// For the tests that download: the default of 30 seconds is too short when a
/// host is slow or has to be asked again.
const Timeout _networkTimeout = Timeout(Duration(minutes: 5));

/// Tries per host when the real hosts serve the files, with a minute of waits
/// in all: they can fail for longer than the default 3 tries last.
const int _attempts = 7;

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
  expect(sha256Hex(bytes), entry.sha256, reason: name);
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
      final fetcher = _CountingFetcher();
      final models = PoseModels.download(
        attemptsPerHost: _attempts,
        hosts: _downloadHosts,
        fetcher: fetcher,
      );
      final names = [testFile, otherFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events, isNotEmpty);
      expect(events.last.fraction, 1.0);
      // The body is streamed: progress moves while each file arrives.
      for (final name in names) {
        final partial = events.where(
          (e) => e.file == name && e.fileBytes < e.fileTotal,
        );
        expect(partial.length, greaterThan(1), reason: '$name progress');
      }
      expect(events.last.bytes, events.last.totalBytes);
      expect(
        _timesBack(events),
        lessThanOrEqualTo(fetcher.requests - names.length),
        reason: 'progress goes back only for a retry',
      );
      expect(events.map((e) => e.file).toSet(), names.toSet());
      expect(await models.missing(names), isEmpty);
      final folder = (await models.debugCacheDirectory(testFile))!;
      for (final name in names) {
        expect(
          File('$folder${Platform.pathSeparator}$name').lengthSync(),
          PoseModels.files.firstWhere((f) => f.name == name).sizeBytes,
          reason: '$name stored in the default folder',
        );
      }
      expect(fetcher.downloads, unorderedEquals(names));
      final requests = fetcher.requests;

      // Served from the cache: a fetcher that throws is never used.
      final offline = PoseModels.download(fetcher: _ThrowingFetcher());
      expectVerified(testFile, await offline.load(testFile));
      expectVerified(otherFile, await offline.load(otherFile));

      // Nothing left to download: one final event at 1.0, no request.
      final again = <ModelDownloadProgress>[];
      await models.download(names, onProgress: again.add);
      expect(again.single.fraction, 1.0);
      expect(fetcher.requests, requests);

      await models.remove(testFile);
      expect(await models.isAvailable(testFile), isFalse);
      expect(await models.isAvailable(otherFile), isTrue);
      // clearCache removes the package's model files and partial downloads
      // of them, and nothing else in the folder.
      final foreign = File('$folder${Platform.pathSeparator}app_file.txt')
        ..writeAsStringSync('kept');
      final part = File(
        '$folder${Platform.pathSeparator}$testFile.4242.9f3a.part',
      )..writeAsBytesSync([0]);
      await models.clearCache();
      expect(await models.isAvailable(otherFile), isFalse);
      expect(
        File('$folder${Platform.pathSeparator}$otherFile').existsSync(),
        isFalse,
      );
      expect(part.existsSync(), isFalse, reason: 'partial download removed');
      expect(foreign.readAsStringSync(), 'kept', reason: 'other file kept');
      foreign.deleteSync();
    }, timeout: _networkTimeout);

    test('clearCache keeps the app files of a cacheDirectory folder', () async {
      // An app folder passed as is, with the app's own files in it.
      final appFolder = await Directory.systemTemp.createTemp('app_folder_');
      addTearDown(() => appFolder.delete(recursive: true));
      String inFolder(String name) =>
          '${appFolder.path}${Platform.pathSeparator}$name';
      File(inFolder('notes.txt')).writeAsStringSync('the app own file');
      Directory(inFolder('photos')).createSync();
      File(
        '${inFolder('photos')}${Platform.pathSeparator}$testFile',
      ).writeAsBytesSync([7]);

      final fetcher = _CountingFetcher();
      final models = PoseModels.download(
        attemptsPerHost: _attempts,
        hosts: _downloadHosts,
        cacheDirectory: appFolder.path,
        fetcher: fetcher,
      );
      await models.download([testFile]).timeout(_noHang);
      expect(File(inFolder(testFile)).existsSync(), isTrue);
      await models.clearCache();
      expect(await models.isAvailable(testFile), isFalse);
      expect(File(inFolder(testFile)).existsSync(), isFalse);
      expect(
        File(inFolder('notes.txt')).readAsStringSync(),
        'the app own file',
      );
      expect(
        File(
          '${inFolder('photos')}${Platform.pathSeparator}$testFile',
        ).readAsBytesSync(),
        [7],
      );
      // Downloads work again after clearCache.
      expectVerified(testFile, await models.load(testFile).timeout(_noHang));
      expect(fetcher.downloads, [testFile, testFile]);
    }, timeout: _networkTimeout);

    test('concurrent loads of one file share one download', () async {
      final fetcher = _CountingFetcher();
      final models = PoseModels.download(
        attemptsPerHost: _attempts,
        hosts: _downloadHosts,
        fetcher: fetcher,
      );
      final results = await Future.wait([
        models.load(testFile),
        models.load(testFile),
        models.load(testFile),
      ]).timeout(_noHang);
      expect(fetcher.downloads, [testFile]);
      for (final bytes in results) {
        expectVerified(testFile, bytes);
      }
    }, timeout: _networkTimeout);

    test('detection works with downloads into a fresh cache', () async {
      final result = await runDetection(
        PoseModels.download(attemptsPerHost: _attempts, hosts: _downloadHosts),
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'C');
    }, timeout: _networkTimeout);
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('one bundled, one downloaded, one excluded (notAllowed)', () async {
      final fetcher = _CountingFetcher();
      final models = PoseModels.bundledThenDownload(
        attemptsPerHost: _attempts,
        bundle: _SubsetBundle({testFile}),
        hosts: _downloadHosts,
        allowedModels: {otherFile},
        fetcher: fetcher,
      );

      expectVerified(testFile, await models.load(testFile));
      expect(fetcher.requests, 0, reason: 'bundled: no download');

      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      expect(fetcher.downloads, [otherFile], reason: 'downloaded');
      final requests = fetcher.requests;

      final error = await _failure(models.load(unusedFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, unusedFile);
      expect(error.message, contains('excluded'));
      expect(fetcher.requests, requests, reason: 'excluded: no network');

      // The full landmark model is excluded, so a detector that needs it
      // fails the same way.
      final detection = await _failure(
        runDetection(models, landmarkModel: PoseLandmarkModel.full),
      );
      expect(detection.reason, ModelErrorReason.notAllowed);
      expect(fetcher.requests, requests, reason: 'excluded: still no network');
    }, timeout: _networkTimeout);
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

  group('app folder', () {
    test('the default cache folder of this platform', () async {
      final sep = Platform.pathSeparator;
      final tail = '${sep}pose_detection${sep}models-v3';
      final support = (await getApplicationSupportDirectory()).path;
      // Printed first, so a failing folder lookup still shows the inputs.
      // ignore: avoid_print
      print(
        'APP FOLDER ${Platform.operatingSystem} inputs: '
        'path_provider=$support systemTemp=${Directory.systemTemp.path} '
        'exe=${Platform.resolvedExecutable} '
        'environment=${Platform.environment.length} variables',
      );
      final folder = await PoseModels.download().debugCacheDirectory(testFile);
      final again = await PoseModels.bundledThenDownload().debugCacheDirectory(
        otherFile,
      );
      // ignore: avoid_print
      print(
        'APP FOLDER ${Platform.operatingSystem}: core=$folder '
        'path_provider=$support systemTemp=${Directory.systemTemp.path} '
        'exe=${Platform.resolvedExecutable}',
      );
      expect(folder, isNotNull);
      expect(again, folder, reason: 'the same in two providers');
      expect(await PoseModels.bundled().debugCacheDirectory(testFile), isNull);
      final env = Platform.environment;
      final String expected;
      if (Platform.isAndroid || Platform.isIOS || Platform.isMacOS) {
        // On macOS this is ~/Library/Application Support/<bundle id>, the
        // id read from the app's Info.plist.
        expected = support;
      } else if (Platform.isWindows) {
        expected = '${env['LOCALAPPDATA']}\\pose_detection_example';
      } else {
        final xdg = env['XDG_DATA_HOME'];
        final base = xdg != null && xdg.startsWith('/')
            ? xdg
            : '${env['HOME']}/.local/share';
        expected = '$base/pose_detection_example';
      }
      expect(folder, '$expected$tail');
      if (Platform.isMacOS) {
        expect(support, endsWith('/com.example.faceDetectorFlutterExample'));
      }

      // Writable: the cache can create the folder and a file in it.
      await Directory(folder!).create(recursive: true);
      final probe = File('$folder${sep}write_probe.txt');
      await probe.writeAsString('ok', flush: true);
      expect(await probe.readAsString(), 'ok');
      await probe.delete();
    });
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
      final fetcher = _CountingFetcher();
      final models = PoseModels.download(
        hosts: [unreachableHost, ...huggingFaceFirst],
        fetcher: fetcher,
      );
      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      expect(fetcher.hosts.take(2), ['127.0.0.1', 'huggingface.co']);
      expect(fetcher.downloads, [otherFile]);
      expect(fetcher.notFound, isEmpty);
    }, timeout: _networkTimeout);

    test('a 404 on the first host falls back to Hugging Face', () async {
      final fetcher = _CountingFetcher();
      final models = PoseModels.download(
        hosts: [missingFolderHost, ...huggingFaceFirst],
        fetcher: fetcher,
      );
      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      expect(fetcher.hosts.take(2), [
        'raw.githubusercontent.com',
        'huggingface.co',
      ]);
      expect(fetcher.downloads, [otherFile]);
      // The first host's only 404, unless it failed in another way.
      expect(
        fetcher.notFound.map((u) => u.host),
        anyOf(isEmpty, ['raw.githubusercontent.com']),
      );
    }, timeout: _networkTimeout);

    test('a file no configured host carries fails with notFound', () async {
      final models = PoseModels.download(
        attemptsPerHost: _attempts,
        hosts: ['$huggingFaceHost/no-such-folder'],
      );
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.notFound);
      expect(error.file, testFile);
    }, timeout: _networkTimeout);
  });

  // The real hosts do this now and then. Fake hosts do it in every run, so
  // the checks of the download tests above are known to hold when it happens.
  group('hosts that fail for a moment', () {
    const hosts = ['https://first.example.com', 'https://second.example.com'];
    final retryDelay = ModelProvider.debugRetryDelay;
    late Map<String, Uint8List> files;

    setUp(() async {
      ModelProvider.debugRetryDelay = const Duration(milliseconds: 1);
      files = {otherFile: await PoseModels.bundled().load(otherFile)};
      await clearDownloads();
    });
    tearDown(() async {
      ModelProvider.debugRetryDelay = retryDelay;
      await clearDownloads();
    });

    for (final fault in _Fault.values) {
      for (final recovers in [true, false]) {
        final what = recovers ? 'once' : 'until the next host serves the file';

        test('${fault.name} $what: still one download', () async {
          _CountingFetcher newFetcher() => _CountingFetcher(
            _FakeHosts(
              files,
              fault: fault,
              fails: (uri, attempt) =>
                  uri.host == 'first.example.com' &&
                  (attempt == 1 || !recovers),
            ),
          );
          // A second try at the first host, or three there and one at the
          // second host.
          final requests = recovers ? 2 : 4;

          var fetcher = newFetcher();
          var models = PoseModels.download(hosts: hosts, fetcher: fetcher);
          final events = <ModelDownloadProgress>[];
          await models
              .download([otherFile], onProgress: events.add)
              .timeout(_noHang);
          expect(events.last.fraction, 1.0);
          expect(_timesBack(events), lessThan(requests));
          expect(fetcher.downloads, [otherFile]);
          expect(fetcher.requests, requests);

          await clearDownloads();
          fetcher = newFetcher();
          models = PoseModels.download(hosts: hosts, fetcher: fetcher);
          final results = await Future.wait([
            models.load(otherFile),
            models.load(otherFile),
          ]).timeout(_noHang);
          expect(fetcher.downloads, [otherFile]);
          expect(fetcher.requests, requests);
          for (final bytes in results) {
            expectVerified(otherFile, bytes);
          }
        }, timeout: _networkTimeout);
      }

      test('${fault.name} once for a file the host does not have', () async {
        final models = PoseModels.download(
          hosts: [hosts.first],
          fetcher: _FakeHosts(
            {},
            fault: fault,
            fails: (uri, attempt) => attempt == 1,
          ),
        );
        final error = await _failure(models.load(otherFile));
        expect(error.file, otherFile);
        expect(error.attempts, hasLength(2));
        expect(error.attempts.last.reason, ModelErrorReason.notFound);
      });
    }

    test('a file no host has fails with notFound', () async {
      final fetcher = _CountingFetcher(_FakeHosts({}));
      final models = PoseModels.download(hosts: hosts, fetcher: fetcher);
      final error = await _failure(models.load(otherFile));
      expect(error.reason, ModelErrorReason.notFound);
      expect(error.file, otherFile);
      expect(fetcher.requests, 2, reason: 'a 404 is not retried');
    });

    test('a 404 on the first host: the second is asked at once', () async {
      final fetcher = _CountingFetcher(
        _FakeHosts(files, emptyHost: 'first.example.com'),
      );
      final models = PoseModels.download(hosts: hosts, fetcher: fetcher);
      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      expect(fetcher.hosts, ['first.example.com', 'second.example.com']);
      expect(fetcher.requests, 2, reason: 'a 404 is not retried');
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

/// The built-in fetcher (or another one), recording what the loader asks for
/// and what arrives.
///
/// The real hosts fail for a moment now and then. The loader then asks again,
/// or asks the next host, so one download can take several requests. The tests
/// therefore count [downloads], and use [requests] to show that nothing more
/// was asked for.
class _CountingFetcher extends ModelFetcher {
  _CountingFetcher([ModelFetcher? inner])
    : _inner = inner ?? ModelFetcher.platform();

  final ModelFetcher _inner;

  /// Every request, in order.
  final List<Uri> urls = [];

  /// The name of each file that arrived whole, once per download.
  final List<String> downloads = [];

  /// The requests answered with a 404.
  final List<Uri> notFound = [];

  int get requests => urls.length;

  /// The hosts, in the order they were first asked.
  List<String> get hosts => {for (final uri in urls) uri.host}.toList();

  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    urls.add(uri);
    final response = await _inner.get(uri);
    if (response.statusCode == 404) notFound.add(uri);
    if (response.statusCode != 200) return response;
    final name = uri.pathSegments.last;
    final size = PoseModels.files.firstWhere((f) => f.name == name).sizeBytes;
    var received = 0;
    return ModelFetchResponse(
      statusCode: response.statusCode,
      contentLength: response.contentLength,
      body: response.body.map((chunk) {
        final before = received;
        received += chunk.length;
        if (before < size && received >= size) downloads.add(name);
        return chunk;
      }),
    );
  }
}

/// How often the progress in [events] goes back: only a retry may do that, as
/// it starts the file again.
int _timesBack(List<ModelDownloadProgress> events) {
  var times = 0;
  for (var i = 1; i < events.length; i++) {
    if (events[i].fraction < events[i - 1].fraction) times++;
  }
  return times;
}

/// What can go wrong at a host for a moment.
enum _Fault { http429, http500, http503, droppedConnection, cutBody, timeout }

/// Fake hosts that serve [files] and answer 404 for any other file, except
/// that each request [fails] picks ends in [fault].
class _FakeHosts extends ModelFetcher {
  _FakeHosts(
    this.files, {
    this.fault = _Fault.http500,
    this.fails = _neverFails,
    this.emptyHost,
  });

  final Map<String, Uint8List> files;
  final _Fault fault;
  final bool Function(Uri uri, int attempt) fails;

  /// A host that has none of the files.
  final String? emptyHost;

  final Map<Uri, int> _requests = {};

  static bool _neverFails(Uri uri, int attempt) => false;

  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    final attempt = _requests[uri] = (_requests[uri] ?? 0) + 1;
    final bytes = uri.host == emptyHost ? null : files[uri.pathSegments.last];
    if (!fails(uri, attempt)) {
      return bytes == null ? _status(404) : _file(bytes);
    }
    return switch (fault) {
      _Fault.http429 => _status(429),
      _Fault.http500 => _status(500),
      _Fault.http503 => _status(503),
      _Fault.droppedConnection => throw Exception('connection dropped'),
      _Fault.cutBody => _file(bytes ?? Uint8List(1000), cut: true),
      _Fault.timeout => throw TimeoutException('no answer'),
    };
  }

  static ModelFetchResponse _status(int code) =>
      ModelFetchResponse(statusCode: code, body: const Stream.empty());

  static ModelFetchResponse _file(Uint8List bytes, {bool cut = false}) =>
      ModelFetchResponse(
        statusCode: 200,
        contentLength: bytes.length,
        body: _chunks(bytes, cut: cut),
      );

  static Stream<List<int>> _chunks(
    Uint8List bytes, {
    required bool cut,
  }) async* {
    final quarter = bytes.length ~/ 4;
    yield Uint8List.sublistView(bytes, 0, quarter);
    yield Uint8List.sublistView(bytes, quarter, 2 * quarter);
    if (cut) throw Exception('connection dropped');
    yield Uint8List.sublistView(bytes, 2 * quarter);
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
