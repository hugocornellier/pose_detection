<h1 align="center">pose_detection</h1>
 
<p align="center">
<a href="https://flutter.dev"><img src="https://img.shields.io/badge/Platform-Flutter-02569B?logo=flutter" alt="Platform"></a>
<a href="https://dart.dev"><img src="https://img.shields.io/badge/language-Dart-blue" alt="Language: Dart"></a>
<br>
<a href="https://pub.dev/packages/pose_detection"><img src="https://img.shields.io/pub/v/pose_detection?label=pub.dev&labelColor=333940&logo=dart" alt="Pub Version"></a>
<a href="https://pub.dev/packages/pose_detection/score"><img src="https://img.shields.io/pub/points/pose_detection?color=2E8B57&label=pub%20points" alt="pub points"></a>
<a href="https://github.com/hugocornellier/pose_detection/actions/workflows/build.yml"><img src="https://github.com/hugocornellier/pose_detection/actions/workflows/build.yml/badge.svg" alt="CI"></a>
<a href="https://github.com/hugocornellier/pose_detection/actions/workflows/integration.yml"><img src="https://github.com/hugocornellier/pose_detection/actions/workflows/integration.yml/badge.svg" alt="Tests"></a>
<a href="https://github.com/hugocornellier/pose_detection/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-007A88.svg?logo=apache" alt="License"></a>
</p>

Flutter plugin for on-device, multi-person pose detection and landmark estimation using TensorFlow Lite. Uses Megvii's [YOLOX-tiny](https://github.com/Megvii-BaseDetection/YOLOX) for person detection and Google's [BlazePose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) for 33-keypoint landmark extraction. Both are Apache 2.0, like the package code; see [Model sources and licences](#model-sources-and-licences).
The model files are bundled with your app or downloaded once and cached; see
[Getting the models](#getting-the-models).

<p align="center">
  <img src="assets/screenshots/demo.webp" alt="On-device pose detection tracking a soccer player, built with pose_detection" width="420">
  <br>
  <sub><i style="color: #888;">On-device pose detection and 33-point landmark tracking, rendered from <code>sample_videos/soccer_street.mp4</code>.</i></sub>
</p>

## Quick Start

```dart
import 'dart:io';
import 'dart:typed_data';
import 'package:pose_detection/pose_detection.dart';

Future main() async {
  // One-step construction and initialization. Reads the models your app
  // bundled with `dart run pose_detection:download_models`; see
  // "Getting the models".
  final PoseDetector detector = await PoseDetector.create(
    mode: PoseMode.boxesAndLandmarks,
    landmarkModel: PoseLandmarkModel.heavy,
  );

  // Load and detect from image bytes
  final Uint8List imageBytes = await File('image.jpg').readAsBytes();
  final List<Pose> results = await detector.detect(imageBytes);

  // Access results
  for (final Pose pose in results) {
    final BoundingBox bbox = pose.boundingBox;
    print('Bounding box: (${bbox.left}, ${bbox.top}) → (${bbox.right}, ${bbox.bottom})');
    print('Size: ${bbox.width} x ${bbox.height}, center: (${bbox.center.x}, ${bbox.center.y})');

    if (pose.hasLandmarks) {
      // Iterate over landmarks
      for (final PoseLandmark lm in pose.landmarks) {
        print('${lm.type}: (${lm.x.toStringAsFixed(1)}, ${lm.y.toStringAsFixed(1)}) vis=${lm.visibility.toStringAsFixed(2)}');
      }

      // Access landmarks individually
      // See "Pose Landmark Types" section in README for full list of landmarks
      final PoseLandmark? leftKnee = pose.getLandmark(PoseLandmarkType.leftKnee);
      if (leftKnee != null) {
        print('Left knee visibility: ${leftKnee.visibility.toStringAsFixed(2)}');
      }
    }
  }

  // Clean up
  await detector.dispose();
}
```

Alternatively, construct and initialize separately if you need to configure between steps:

```dart
final PoseDetector detector = PoseDetector();
await detector.initialize(
  mode: PoseMode.boxesAndLandmarks,
  landmarkModel: PoseLandmarkModel.heavy,
);
```

Refer to the [sample code](https://pub.dev/packages/pose_detection/example) on the pub.dev example tab for a more in-depth example.

## Getting the models

The package ships no model files. By default your app bundles the models it
uses at build time, and `initialize()` reads them from the app's assets with no
network at runtime. Runtime downloads are opt-in.

| File | Size | Needed for | Licence |
|------|------|------------|---------|
| `yolox_tiny_person_512_float32.tflite` | 20.3 MB | person detector, every mode | Apache 2.0 (Megvii YOLOX) |
| `pose_landmark_lite.tflite` | 2.8 MB | `PoseLandmarkModel.lite` | Apache 2.0 (Google MediaPipe) |
| `pose_landmark_full.tflite` | 6.4 MB | `PoseLandmarkModel.full` | Apache 2.0 (Google MediaPipe) |
| `pose_landmark_heavy.tflite` | 27.7 MB | `PoseLandmarkModel.heavy` (the default) | Apache 2.0 (Google MediaPipe) |

`initialize()` loads only what the detector's configuration needs: the person
detector, plus the landmark model you pick unless `mode` is `PoseMode.boxes`.
`PoseDetector.modelFilesFor(mode: ..., landmarkModel: ...)` returns that list,
and `dart run pose_detection:download_models --list` prints the table with
SHA-256 sums.

The files come from the
[`models-v3` release](https://github.com/hugocornellier/pose_detection/releases/tag/models-v3),
with the BlazePose files also on
[Hugging Face](https://huggingface.co/hugocornellier/pose_detection-models)
as a backup host. Every file is checked against its SHA-256, whichever host
served it.

**A. Bundled, chosen for you (the default)**

From your app's root folder:

```bash
dart run pose_detection:download_models
```

The command scans your `lib/` for the pose_detection API you use
(`PoseDetector`, `PoseLandmarkModel.lite`, `mode: PoseMode.boxes`, ...), prints
what it found and why, downloads only those files into
`assets/pose_detection/models/` and adds that folder to your `pubspec.yaml`
assets (`--no-pubspec` to skip). When a choice is not a constant (for example
`landmarkModel: userChoice`), it bundles every model that choice could need.
Then:

```dart
final detector = await PoseDetector.create(); // = models: PoseModels.bundled()
```

Run the command again whenever you change which models your code uses.

**B. Bundled, chosen by you**

```bash
dart run pose_detection:download_models --models yolox_tiny_person_512_float32.tflite,pose_landmark_lite.tflite
# or every file:
dart run pose_detection:download_models --all
```

The runtime code is the same as A. Asking for a model that was not bundled
throws a `PoseModelException` with reason `notBundled`, whose message gives
the exact command and `pubspec.yaml` line that add it.

**C. Downloaded at runtime**

No build step. The files are downloaded on first use (or when you call
`download`), checked and cached in the app's data folder (browser storage on the web;
see [Where downloads are stored](#where-downloads-are-stored)):

```dart
final models = PoseModels.download();
final files = PoseDetector.modelFilesFor(landmarkModel: PoseLandmarkModel.full);
if ((await models.missing(files)).isNotEmpty) {
  await models.download(files, onProgress: (p) {
    print('${p.file}: ${(p.fraction * 100).round()}%'); // reaches 1.0
  });
}
final detector = await PoseDetector.create(
  landmarkModel: PoseLandmarkModel.full,
  models: models,
);
// models.isAvailable(file), models.remove(file), models.clearCache()
```

Every option of `PoseModels.download()` (your own hosts, retries, timeout, cache
folder, your own HTTP client) is in
[Runtime download options](#runtime-download-options).

**D. Some bundled, some downloaded, the rest excluded**

Bundle the person detector and the lite landmark model (the `--models` line of
B, or A with only `PoseLandmarkModel.lite` in your code), download the heavy
model only if the user asks for it, and never fetch anything else:

```dart
final models = PoseModels.bundledThenDownload(
  allowedModels: {'pose_landmark_heavy.tflite'},
);
final detector = await PoseDetector.create(
  landmarkModel: PoseLandmarkModel.heavy,
  models: models,
);
```

Bundled files are read from the assets; files in `allowedModels` are
downloaded as in C. Anything else fails at once with reason `notAllowed`,
without touching the network.

**Your own source**

```dart
final models = PoseModels.custom((file) => myStorage.read(file));
final detector = await PoseDetector.create(models: models);
```

The function gets a file name from the table above and returns its bytes
(your own server with authentication, an expansion file, ...). The bytes
are used as returned: there is no SHA-256 check and no cache, `missing()`
is always empty and `download()` downloads nothing.

### The `download_models` command

`dart run pose_detection:download_models` puts model files into your app's assets, so the
app bundles them and needs no network for them. Run it in your app's root
folder (the one with `pubspec.yaml` and `lib/`). It is plain Dart: it runs on
your computer, never inside the app.

| Flag | What it does |
|------|--------------|
| (none) | The same as `--auto`. |
| `--auto` | Scans `lib/` for the pose_detection API your code uses and bundles only the files that code needs. Prints every decision and the reason for it. |
| `--models <file>,<file>` | Bundles exactly these files (names from `--list`). Can be repeated. |
| `--all` | Bundles every model file. |
| `--list` | Prints every file with its size, what it is for, its SHA-256 and its hosts. Downloads nothing. |
| `--out <dir>` | Puts the files in `<dir>` instead of `assets/pose_detection/models/`. `<dir>` must be inside the app. Load the files with `PoseModels.bundled(directory: '<dir>')`. |
| `--host <url>` | Downloads from this host instead of the default hosts. Repeat it for more hosts; they are tried in order. A default host's URL keeps its meaning (see [`hosts`](#hosts)). |
| `--force` | Downloads again even when a verified copy is already there. |
| `--no-pubspec` | Leaves `pubspec.yaml` alone and prints the lines to add. |
| `-h`, `--help` | Prints the help. |

Pass only one of `--auto`, `--models` and `--all`.

**How `--auto` decides.** The command reads every `.dart` file under `lib/`.
Comments and the text inside strings do not count. It is a text scan, not a
compiler, and when it cannot tell which value an argument has, it bundles
every file that argument could need and says so:

1. If neither `PoseDetector` nor `PoseDetectorCore` appears nowhere, it bundles nothing and exits with code 1.
2. For each call of it (`PoseDetector(...)`, `PoseDetector.create(...)`,
   `PoseDetector.modelFilesFor(...)`, ...), it reads the named arguments in the
   table below. A missing argument means its default. A constant (`true`,
   `false`, `EnumType.value` or `.value`) bundles that value's files. Any
   other expression (a variable, a condition) bundles the files of every
   value. If the class is only mentioned and never called, the defaults are
   used once.
3. The names in the last rows add their files wherever they appear outside
   those arguments (for example a model passed through a variable).

| Code in your `lib/` | Files it bundles |
|---|---|
| Any use of `PoseDetector` or `PoseDetectorCore` | `yolox_tiny_person_512_float32.tflite` |
| `landmarkModel: PoseLandmarkModel.lite` | `pose_landmark_lite.tflite` |
| `landmarkModel: PoseLandmarkModel.full` | `pose_landmark_full.tflite` |
| `landmarkModel: PoseLandmarkModel.heavy` (also when the argument is left out) | `pose_landmark_heavy.tflite` |
| `PoseLandmarkModel.lite` anywhere else in `lib/` | `pose_landmark_lite.tflite` |
| `PoseLandmarkModel.full` anywhere else in `lib/` | `pose_landmark_full.tflite` |
| `PoseLandmarkModel.heavy` anywhere else in `lib/` | `pose_landmark_heavy.tflite` |
| `PoseLandmarkModel.values` anywhere else in `lib/` | `pose_landmark_lite.tflite`, `pose_landmark_full.tflite`, `pose_landmark_heavy.tflite` |

The scanner does not read `mode:`, so `mode: PoseMode.boxes` still bundles
the landmark model. Use `--models yolox_tiny_person_512_float32.tflite`
for a boxes-only app.

After downloading, `--auto` names the files in the package's folder (or the
`--out` folder) that your code no longer needs, so you can delete them to make
the app smaller. It never deletes anything itself. To bundle less than
`--auto` chooses, use `--models`.

**Checks and retries.** Every download is checked against its SHA-256. A file
that is already in the folder with the right SHA-256 is skipped (`--force`
downloads it again); a file with a wrong SHA-256 is downloaded again. Each
host gets 3 attempts, with waits of 1 s and then 2 s, for network errors,
timeouts (30 s), HTTP 408, 429 and 5xx, and wrong bytes. Any other HTTP status
(for example 403 or 404) moves to the next host at once. The command has no
flags for the attempts or the timeout.

**Exit codes.** `0` when every file is ready; `1` when a file failed, when
there is no `lib/` folder, or when `--auto` found no use; `64` for invalid
arguments (an unknown flag or file name, more than one of `--auto`, `--models`
and `--all`, or an `--out` that names the app's root folder).

**`pubspec.yaml`.** The command adds each folder it wrote to under
`flutter:` `assets:`, unless it is already listed:

```yaml
flutter:
  assets:
    - assets/pose_detection/models/
```

Flutter does not include subfolders of a listed folder, so the folder itself
must be listed. Rebuild the app after running the command: a hot reload does
not add assets. If `--out` names a folder outside the current folder, the
command prints a note and does not edit `pubspec.yaml`.

### Runtime download options

`PoseModels.download()` and `PoseModels.bundledThenDownload()` take the same options.
Every one is optional:

```dart
final models = PoseModels.download(
  hosts: ['https://models.example.com/pose_detection', ...PoseModels.defaultHosts],
  allowedModels: {'pose_landmark_heavy.tflite'},
  cacheDirectory: '/path/to/a/folder/of/its/own',
  attemptsPerHost: 3,
  timeout: const Duration(seconds: 30),
  fetcher: ModelFetcher.platform(),
);
```

| Option | Default | What it does |
|--------|---------|--------------|
| `hosts` | `PoseModels.defaultHosts` | The hosts to download from, in order. Replaces the default hosts. |
| `allowedModels` | every file | The only files this provider ever downloads. Any other file fails with reason `notAllowed`, without touching the network. A name that is not a file of the package throws `ArgumentError` at once. |
| `cacheDirectory` | the app's data folder | Where downloaded files are stored (see [Where downloads are stored](#where-downloads-are-stored)). Ignored on the web. |
| `attemptsPerHost` | `3` | Attempts at each host before the next one. Must be at least 1. |
| `timeout` | 30 seconds | How long to wait for a host to answer, and for the next part of a file once it is arriving. Must be more than zero. |
| `fetcher` | `ModelFetcher.platform(timeout: timeout)` | Performs every HTTP GET. Replaces the `httpClient` option of earlier versions. |
| `directory`, `bundle` | each file's asset folder, `rootBundle` | `bundledThenDownload` only: where the bundled files are, as in `PoseModels.bundled()`. |

A bad `attemptsPerHost` or `timeout` throws `ArgumentError` when the provider
is created.

#### hosts

A host is a base URL: the file name is added to it, so
`https://models.example.com/pose_detection` serves
`https://models.example.com/pose_detection/pose_landmark_heavy.tflite`. Your own host can carry any
subset of the files: every file is checked against its SHA-256, whichever host
served it. Spread `PoseModels.defaultHosts` after your own to keep the defaults as
fallbacks.

The default hosts are the package's GitHub release and its Hugging Face mirror.
On the web, GitHub release downloads send no CORS headers, so the web default is
the same files on `raw.githubusercontent.com` at the release tag:

| Platform | `defaultHosts`, in order |
|---|---|
| Android, iOS, macOS, Windows, Linux | `https://github.com/hugocornellier/pose_detection/releases/download/models-v3`<br>`https://huggingface.co/hugocornellier/pose_detection-models/resolve/00cc56371e88343aba445645ceab50577fd54d0b` |
| Web | `https://raw.githubusercontent.com/hugocornellier/pose_detection/models-v3/assets/models`<br>`https://huggingface.co/hugocornellier/pose_detection-models/resolve/00cc56371e88343aba445645ceab50577fd54d0b` |

Not every file is on Hugging Face: `yolox_tiny_person_512_float32.tflite` is on GitHub only, and Hugging Face is skipped for it.

A default host's URL in `hosts` stands for its kind (GitHub or Hugging Face),
not for that exact URL: for each file it means that file's own host of that
kind, and on the web the GitHub release URL means the `raw.githubusercontent.com`
one. A file the kind does not carry skips it. Trailing slashes
are ignored and the same URL is tried only once. With `hosts: []` nothing is
downloaded and every file fails with reason `notFound`.

#### Retries

Each host gets `attemptsPerHost` attempts (by default 3, with waits of 1 s and
then 2 s) for network errors, timeouts, HTTP 408, 429 and 5xx, and wrong bytes
(a SHA-256 that does not match, including a file cut short). Any other HTTP
status (for example 403 or 404) moves to the next host at once. When every
host has failed, loading throws a `PoseModelException` (see [Errors](#errors)).

#### fetcher

On Android, iOS, macOS, Windows and Linux, downloads use `dart:io`'s
`HttpClient`, which follows redirects and uses the `http_proxy`,
`https_proxy` and `no_proxy` environment variables but not the system's proxy
settings. On the web they use the browser's `fetch`. To use your own HTTP stack
(a proxy, authentication headers, a test double), pass a `fetcher:`, a
`ModelFetcher` whose `get(uri)` returns a `ModelFetchResponse` (the status
code, the content length if known, and the body as a byte stream):

```dart
class MyFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    final response = await myHttp.get(uri); // your client
    return ModelFetchResponse(
      statusCode: response.statusCode,
      contentLength: response.contentLength,
      body: response.byteStream,
    );
  }
}

final models = PoseModels.download(fetcher: MyFetcher());
```

`get` must follow redirects itself and return every status code as it is. It
throws only when there is no answer at all (no network, a DNS or TLS error, a
refused connection). The provider does the retries, the timeout and the
SHA-256 check. To add something to the default fetcher, wrap it:

```dart
class LoggingFetcher extends ModelFetcher {
  final ModelFetcher _inner = ModelFetcher.platform();

  @override
  Future<ModelFetchResponse> get(Uri uri) {
    print('GET $uri');
    return _inner.get(uri);
  }
}
```

### Checking, downloading and removing files

```dart
final models = PoseModels.download();
final files = PoseDetector.modelFilesFor(landmarkModel: PoseLandmarkModel.heavy);

final missing = await models.missing(files); // never uses the network
if (missing.isNotEmpty) {
  await models.download(files, onProgress: (p) {
    print('${p.file} (${p.fileIndex + 1} of ${p.fileCount}): '
        '${(p.fraction * 100).round()}% of all files');
  });
}
final detector = await PoseDetector.create(models: models);

final cached = await models.isAvailable('pose_landmark_heavy.tflite');
await models.remove('pose_landmark_heavy.tflite'); // one cached file
await models.clearCache(); // this package's own cached model files only
```

| Member | What it does |
|--------|--------------|
| `PoseDetector.modelFilesFor(...)` | The files a detector configuration needs. Takes the same configuration arguments as the detector. |
| `models.missing(files)` | The files among `files` that are neither bundled nor cached, so loading them would download them (or fail, with `PoseModels.bundled()`). Never uses the network. Always empty for `PoseModels.custom()`. |
| `models.download(files, onProgress: ...)` | Downloads and caches the missing files, without loading them into a detector. Every file is checked first: with `PoseModels.bundled()` a missing file fails with `notBundled`, and a file not in `allowedModels` fails with `notAllowed`, before anything is downloaded. |
| `models.isAvailable(file)` | Whether `file` can be loaded without the network: bundled, or cached with the right SHA-256 (a cached copy with a wrong SHA-256 is deleted). Always true for `PoseModels.custom()`. |
| `models.remove(file)` | Deletes the cached copy of `file`. Does nothing for `PoseModels.bundled()` and `PoseModels.custom()`; bundled files are never removed. |
| `models.clearCache()` | Deletes the cached copies of this package's own model files, and partial downloads of them. Nothing else is ever deleted (another file in a `cacheDirectory:` folder stays). Does nothing for `PoseModels.bundled()` and `PoseModels.custom()`. |
| `models.load(file)` | The bytes of `file`, from wherever this provider gets them. Detectors call it; you rarely need to. |
| `PoseModels.files` | Every model file of the package (`ModelFile`: `name`, `sizeBytes`, `sha256`, `description`, ...). |
| `PoseModels.defaultHosts` | The default hosts for the current platform (see [hosts](#hosts)). |

Every method throws `ArgumentError` for a name that is not a file of the
package.

`onProgress` receives a `ModelDownloadProgress` while each file arrives:

| Field | Meaning |
|-------|---------|
| `file` | The file being downloaded. |
| `fileIndex` | Its position among the files being downloaded, from 0. |
| `fileCount` | How many files are being downloaded (files already available are not counted). |
| `fileBytes`, `fileTotal` | Bytes of this file received so far, and its size. |
| `bytes`, `totalBytes` | Bytes of all files received so far, and their total size. |
| `fraction` | `bytes / totalBytes`, from 0.0 to 1.0, over all files. |

The last event always has a `fraction` of 1.0 when the download succeeds. When
nothing is missing there is a single event, with `fileCount` 0 and a `fraction`
of 1.0.

### Where downloads are stored

Downloaded files are stored in `<app folder>/<package>/<release tag>/`, here
`<app folder>/pose_detection/models-v3/`, where the app folder is:

| Platform | App folder |
|----------|------------|
| Android | The app's `files` folder (`/data/user/<user>/<application id>/files`), the folder `path_provider`'s `getApplicationSupportDirectory()` returns. |
| iOS | `Library/Application Support` in the app's container, as `getApplicationSupportDirectory()`. |
| macOS | `~/Library/Application Support/<bundle id>` (inside the app's container when it is sandboxed), as `getApplicationSupportDirectory()`. |
| Windows | `%LOCALAPPDATA%\<executable name>` |
| Linux | `$XDG_DATA_HOME/<executable name>`, or `~/.local/share/<executable name>` when `XDG_DATA_HOME` is not set to an absolute path. |
| Web | No folder: the browser's Cache Storage, in a cache named `pose_detection-models-v3`. |

- `cacheDirectory:` wins over all of these on native platforms: every
  downloaded file then goes straight into that folder, with no subfolders.
  It can be any folder of the app: `clearCache()` deletes only this package's
  own model files there (and partial downloads of them), never another file.
- On Android, if the app's folder cannot be found, files go to a folder under
  the temporary folder, and the app's log says so once.
- On the web, if Cache Storage is not available (an insecure origin, some
  private modes) or is full, files are kept in memory until the page is closed.
- If the folder cannot be found or written (for example `LOCALAPPDATA` or
  `HOME` is not set), loading fails with reason `cacheWriteFailed`; pass a
  writable `cacheDirectory:`.
- A file is written to a temporary name and then renamed, so a crash never
  leaves half a file. A cached file is checked against its SHA-256 each time it
  is read; a bad copy is deleted and downloaded again.
- Bundled files are never copied into the cache.

### Errors

Every model loading failure is a `PoseModelException` (a subclass of
`ModelException`) with:

- `file`: the file that could not be loaded;
- `reason`: a `ModelErrorReason` (table below);
- `attempts`: every attempt in order (the bundle check, the `allowedModels`
  check, then each download), each a `ModelAttempt` with `host` (`GitHub`,
  `Hugging Face`, a host name, `bundle` or `cache`), `uri`, `reason`,
  `statusCode` and `detail`;
- `message`: a first line that sums up every attempt (for example
  `GitHub 3x offline; Hugging Face 3x offline`), then what to do.

```dart
try {
  final detector = await PoseDetector.create(models: PoseModels.download());
} on PoseModelException catch (e) {
  print('${e.file}: ${e.reason}');
  for (final attempt in e.attempts) {
    print(attempt); // host (url): what went wrong
  }
  print(e.message);
}
```

`PoseModelException` extends `ModelException`, which this package also exports.
`ModelException`, `ModelErrorReason`, `ModelFile` and the other shared names
come from the model loading core in flutter_litert (see
[Model loading types for packages](https://pub.dev/packages/flutter_litert#model-loading-types-for-packages)),
so they are the same types in every detection package built on flutter_litert
4.5.0 or later, and an app that imports two of them needs no prefix. A
detection package that still carries its own copy of the core (an earlier
release) has its own types, and an app that uses these names with it imports
one of the packages with a prefix
(`import 'package:animal_detection/animal_detection.dart' as animal;`).

| `reason` | When | What to do |
|----------|------|------------|
| `notBundled` | `PoseModels.bundled()` and the file is not in the app's assets. | Run the command the message gives (`dart run pose_detection:download_models --models <file>`), check that `pubspec.yaml` lists the folder, and rebuild the app. Or download the file at run time (C or D). |
| `notAllowed` | The file is not in `allowedModels`. Nothing was downloaded. | Add it to `allowedModels`, bundle it, or use a configuration that does not need it. |
| `offline` | No host could be reached at all. | Check that the device is online. Android release builds need the `INTERNET` permission and sandboxed macOS apps the `network.client` entitlement (see [Platform notes](#platform-notes-for-runtime-downloads)). On the web, check that every host sends CORS headers. |
| `timeout` | No host answered in time, or a download stalled for longer than `timeout` (some hosts may have been unreachable). | Check the connection, or pass a longer `timeout:`. |
| `notFound` | Every host answered 404 (or `hosts` had none that carries the file). | Check that each of your hosts serves `<host>/<file>`, or spread `PoseModels.defaultHosts` into `hosts`. |
| `httpError` | The hosts answered with other errors (such as 403 or 503, or a mix of errors). | Try again later; `attempts` shows each answer. |
| `checksumMismatch` | A host sent bytes that do not match the SHA-256 (a wrong or stale mirror, a captive portal, a file cut short). | Check your own hosts' files; on a public network, sign in to it first. |
| `cacheWriteFailed` | The file was downloaded and verified but could not be stored. | Free some storage, or pass a writable `cacheDirectory:`. |

Other errors:

| Exception | When |
|-----------|------|
| `ArgumentError` | A name that is not a file of the package (in `allowedModels`, `load`, `missing`, `download`, `isAvailable` or `remove`), or `attemptsPerHost` below 1 or a `timeout` that is not positive. |
| `StateError` | A detection call before `initialize()` (or `create()`), or, on native platforms, `initialize()` called twice without `dispose()` (the web detector reinitializes instead). |

### Platform notes for runtime downloads

These apply to C and D only; bundled models need nothing.

- **Android:** release builds need
  `<uses-permission android:name="android.permission.INTERNET"/>` in
  `android/app/src/main/AndroidManifest.xml` (debug builds have it already).
- **macOS:** a sandboxed app needs
  `<key>com.apple.security.network.client</key><true/>` in both
  `macos/Runner/DebugProfile.entitlements` and `macos/Runner/Release.entitlements`.
- **iOS, Linux, Windows:** nothing to add.
- **Web:** hosts must send CORS headers. The web default hosts
  (`raw.githubusercontent.com` and Hugging Face) do; GitHub release downloads
  (`github.com/.../releases/download/...`) do not, so a GitHub release URL in
  `hosts` is turned into its `raw.githubusercontent.com` form for the package's
  own files. Downloads are cached in the browser's Cache Storage.

Without network access a download fails with reason `offline` (or `timeout`).
Bundle the models (A or B) for apps that must work offline.

### No extra dependencies

Model loading adds no packages to your app: no `http`, no `crypto` and no
`path_provider`. The SHA-256 check is built in, downloads use `dart:io`'s
`HttpClient` (the browser's `fetch` on the web), and the cache folder is found
without a plugin. `download_models` is plain Dart and runs with the Flutter SDK
alone.

## Pose Detection Modes

This package supports two operation modes that determine what data is returned:

| Mode                            | Description                                 | Output                        |
| ------------------------------- | ------------------------------------------- | ----------------------------- |
| **boxesAndLandmarks** (default) | Full two-stage detection (YOLOX-tiny + BlazePose) | Bounding boxes + 33 landmarks |
| **boxes**                       | Fast detector-only detection (YOLOX-tiny)         | Bounding boxes only           |

### Use boxes-only mode for faster detection

When you only need to detect where people are (without body landmarks), use `PoseMode.boxes` for better performance:

```dart
final PoseDetector detector = PoseDetector();
await detector.initialize(
  mode: PoseMode.boxes,  // Skip landmark detection
);

final List<Pose> results = await detector.detect(imageBytes);
for (final Pose pose in results) {
  print('Person detected at: ${pose.boundingBox}');
  print('Detection confidence: ${pose.score.toStringAsFixed(2)}');
  // pose.hasLandmarks will be false
}
```

## Bounding Boxes

The boundingBox property returns a BoundingBox object representing the pose bounding box in
absolute pixel coordinates. The BoundingBox provides convenient access to corner points,
dimensions (width and height), and the center point.

### Accessing Corners

```dart
final BoundingBox boundingBox = pose.boundingBox;

// Access individual corners by name (each is a Point with x and y)
final Point topLeft     = boundingBox.topLeft;       // Top-left corner
final Point topRight    = boundingBox.topRight;      // Top-right corner
final Point bottomRight = boundingBox.bottomRight;   // Bottom-right corner
final Point bottomLeft  = boundingBox.bottomLeft;    // Bottom-left corner

// Access coordinates
print('Top-left: (${topLeft.x}, ${topLeft.y})');
```

### Additional Bounding Box Parameters

```dart
final BoundingBox boundingBox = pose.boundingBox;

// Access dimensions and center
final double width  = boundingBox.width;     // Width in pixels
final double height = boundingBox.height;    // Height in pixels
final Point center = boundingBox.center;  // Center point

// Access coordinates
print('Size: ${width} x ${height}');
print('Center: (${center.x}, ${center.y})');

// Access all corners as a list (order: top-left, top-right, bottom-right, bottom-left)
final List<Point> allCorners = boundingBox.corners;
```

## Pose Landmark Models

Choose the model that fits your performance needs:

| Model | Speed | Accuracy |
|-------|-------|----------|
| **lite** | Fastest | Good |
| **full** | Balanced | Better |
| **heavy** | Slowest | Best |

All three are Google MediaPipe BlazePose GHUM 3D models (Apache 2.0); see
[Model sources and licences](#model-sources-and-licences).

## Pose Landmark Types

Every pose contains up to 33 landmarks that align with the BlazePose specification:

- nose
- leftEyeInner
- leftEye
- leftEyeOuter
- rightEyeInner
- rightEye
- rightEyeOuter
- leftEar
- rightEar
- mouthLeft
- mouthRight
- leftShoulder
- rightShoulder
- leftElbow
- rightElbow
- leftWrist
- rightWrist
- leftPinky
- rightPinky
- leftIndex
- rightIndex
- leftThumb
- rightThumb
- leftHip
- rightHip
- leftKnee
- rightKnee
- leftAnkle
- rightAnkle
- leftHeel
- rightHeel
- leftFootIndex
- rightFootIndex

```dart
// Example: how to access specific landmarks
// PoseLandmarkType can be any of the 33 landmarks listed above.
final PoseLandmark? leftHip = pose.getLandmark(PoseLandmarkType.leftHip);
if (leftHip != null && leftHip.visibility > 0.5) {
    // Pixel coordinates in original image space
    print('Left hip position: (${leftHip.x}, ${leftHip.y})');

    // Depth information (relative z-coordinate)
    print('Left hip depth: ${leftHip.z}');
}
```

### Drawing Skeleton Connections

The package provides `poseLandmarkConnections`, a predefined list of landmark pairs that form the body skeleton. Use this to draw skeleton overlays:

```dart
import 'package:flutter/material.dart';
import 'package:pose_detection/pose_detection.dart';

class PoseOverlayPainter extends CustomPainter {
  final Pose pose;

  PoseOverlayPainter(this.pose);

  @override
  void paint(Canvas canvas, Size size) {
    final Paint paint = Paint()
      ..color = Colors.green
      ..strokeWidth = 3
      ..strokeCap = StrokeCap.round;

    // Draw all skeleton connections
    for (final connection in poseLandmarkConnections) {
      final PoseLandmark? start = pose.getLandmark(connection[0]);
      final PoseLandmark? end = pose.getLandmark(connection[1]);

      // Only draw if both landmarks are visible
      if (start != null && end != null &&
          start.visibility > 0.5 && end.visibility > 0.5) {
        canvas.drawLine(
          Offset(start.x, start.y),
          Offset(end.x, end.y),
          paint,
        );
      }
    }

    // Draw landmark points
    for (final landmark in pose.landmarks) {
      if (landmark.visibility > 0.5) {
        canvas.drawCircle(
          Offset(landmark.x, landmark.y),
          5,
          Paint()..color = Colors.red,
        );
      }
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}
```

The `poseLandmarkConnections` constant contains 27 connections organized by body region:
- **Face**: Eyes to nose, eyes to ears, mouth
- **Torso**: Shoulders and hips forming the core
- **Arms**: Shoulders → elbows → wrists → fingers (left and right)
- **Legs**: Hips → knees → ankles → feet (left and right)

<p align="center">
  <img src="assets/screenshots/ex1.png" alt="Multi-person pose detection with bounding boxes and skeleton overlay" width="600">
</p>

### Built-in Overlay Painters

The package ships two ready-to-use `CustomPainter` implementations:

| Class | Use case |
|---|---|
| `MultiOverlayPainter` | Still images: scales detection coordinates to fit the widget |
| `CameraPoseOverlayPainter` | Live camera preview: handles coordinate mapping and optional front-camera horizontal mirroring |

```dart
// Still image overlay
CustomPaint(
  foregroundPainter: MultiOverlayPainter(results: poses),
  child: Image.memory(imageBytes),
)

// Live camera overlay (front camera, mirrored)
CustomPaint(
  foregroundPainter: CameraPoseOverlayPainter(
    poses: poses,
    cameraSize: Size(cameraWidth.toDouble(), cameraHeight.toDouble()),
    mirrorHorizontally: isFrontCamera,
  ),
  child: CameraPreview(controller),
)
```

## Segmentation Mask

<!--
  Before/after in two rows (dancer, then group). Each row pairs the SAME photo
  (identical aspect ratio), so both images take the same width and render at
  equal size, side by side on mobile and desktop. Size with percentage width=
  (NOT height=): pub.dev's stylesheet forces `img{height:auto}`, so a height=
  is discarded and the pair would wrap onto separate lines. 45% + 45% keeps them
  side by side at every width. Images live under assets/screenshots (pubignored)
  and render via pub.dev's relative-path rewrite to the repo.
-->
<p align="center">
  <img src="assets/screenshots/mask_before_dancer.jpg" alt="Original photo of a single subject, no mask" width="45%" align="middle">
  &nbsp;&nbsp;&nbsp;
  <img src="assets/screenshots/mask_after_dancer.jpg" alt="Same photo with an on-device BlazePose person segmentation mask, produced by pose_detection" width="45%" align="middle">
</p>
<p align="center">
  <img src="assets/screenshots/mask_before_group.jpg" alt="Original photo of three people, no mask" width="45%" align="middle">
  &nbsp;&nbsp;&nbsp;
  <img src="assets/screenshots/mask_after_group.jpg" alt="Same photo with a per-person segmentation mask on each of the three people, produced by pose_detection" width="45%" align="middle">
</p>
<p align="center">
  <sub><i style="color: #888;">Before / after: original photo (left) and on-device person segmentation (right), enabled with <code>enableSegmentation: true</code>. Each detected person gets their own mask. Photos via Wikimedia Commons (fire dancer by Myfirmann, CC BY-SA 4.0; group portrait, public domain); masks added.</i></sub>
</p>

Alongside the 33 landmarks, the BlazePose model also emits a coarse
person-vs-background segmentation mask. The model computes it on every landmark
inference regardless, so returning it adds no inference cost, only the mask
copy. It is opt-in and off by default.

Enable it at initialization with `enableSegmentation: true` (requires
`PoseMode.boxesAndLandmarks`):

```dart
final PoseDetector detector = await PoseDetector.create(
  mode: PoseMode.boxesAndLandmarks,
  enableSegmentation: true,
);

final List<Pose> poses = await detector.detect(imageBytes);
for (final Pose pose in poses) {
  final SegmentationMask? mask = pose.segmentationMask;
  if (mask != null) {
    // Person probability [0, 1] at an original-image pixel:
    final double p = mask.confidenceAt(pose.boundingBox.center.x, pose.boundingBox.center.y);
    print('center person probability: ${p.toStringAsFixed(2)}');
  }
}
```

Each detected person carries its own mask. The buffer is at model resolution
(`width` x `height`, 256x256) and covers the square image region described by
`imageLeft`, `imageTop`, `imageWidth`, and `imageHeight` (in original-image
pixels). `confidenceAt(x, y)` maps an original-image pixel to that buffer and
returns 0 outside the region.

### Rendering the mask

`toRgbaBytes()` expands the mask into a tinted RGBA buffer (alpha = person
probability) ready for `dart:ui`'s `decodeImageFromPixels`:

```dart
import 'dart:async';
import 'dart:ui' as ui;

Future<ui.Image> maskToImage(SegmentationMask mask) {
  final completer = Completer<ui.Image>();
  ui.decodeImageFromPixels(
    mask.toRgbaBytes(r: 0, g: 200, b: 255),
    mask.width,
    mask.height,
    ui.PixelFormat.rgba8888,
    completer.complete,
  );
  return completer.future;
}

// In a CustomPainter, blit it into the mask's image-space region:
canvas.drawImageRect(
  image,
  Rect.fromLTWH(0, 0, mask.width.toDouble(), mask.height.toDouble()),
  Rect.fromLTWH(mask.imageLeft, mask.imageTop, mask.imageWidth, mask.imageHeight),
  Paint()..color = const Color(0x80FFFFFF), // global opacity
);
```

**Notes and limitations:**

- **Coarse silhouette.** BlazePose's mask is a soft person outline, good for
  background blur or tinting, not a crisp cutout matte.
- **Per-person crop.** Each mask only covers that person's padded crop region,
  which may extend past the image edges.
- **Platform support.** Populated on native platforms (iOS, Android, macOS,
  Windows, Linux). On web the flag is accepted for API parity but
  `segmentationMask` stays `null`.
- **Requires landmarks.** Only produced under `PoseMode.boxesAndLandmarks` for
  poses that pass `minLandmarkScore`; it is always `null` in `PoseMode.boxes`.

## Live Camera Detection

For real-time pose detection from a camera feed, use `detectFromCameraImage`. All processing runs off the UI thread.

> **Desktop (Windows / macOS / Linux):** The default `camera` package does not include a streaming implementation for desktop platforms. You must also add [`camera_desktop`](https://pub.dev/packages/camera_desktop) to your `pubspec.yaml`, otherwise `startImageStream` throws `UnimplementedError: onStreamedFrameAvailable() is not implemented`.
> ```yaml
> dependencies:
>   camera: ^0.12.0
>   camera_desktop: ^3.0.0   # required for Windows, macOS, and Linux streaming
> ```
>
> The frame's byte order (BGRA or RGBA) is read from `CameraImage.format.raw`, so camera_desktop 1.x, 2.x and 3.x all work without an `isBgra` argument.

```dart
import 'package:camera/camera.dart';
import 'package:pose_detection/pose_detection.dart';

final detector = await PoseDetector.create(
  landmarkModel: PoseLandmarkModel.lite, // lite model for higher FPS
);

final cameras = await availableCameras();
final camera = CameraController(
  cameras.first,
  ResolutionPreset.medium,
  enableAudio: false,
  imageFormatGroup: ImageFormatGroup.yuv420, // prevents JPEG fallback on Android; ignored on desktop
);
await camera.initialize();

camera.startImageStream((CameraImage image) async {
  final poses = await detector.detectFromCameraImage(
    image,
    // rotation: rotationForFrame(...), // recommended on Android/iOS
    maxDim: 640,
  );
  // Process poses...
});
```

Tips:
- Pass `rotation:` on Android/iOS so the detector sees upright frames. Use `rotationForFrame(...)` to compute the correct value from sensor orientation and device orientation. On desktop frames are always upright so omit it.
- Pass `maxDim: 640` to downscale frames before inference. Recommended: full-res frames waste bandwidth since the model input is much smaller.
- Use `PoseLandmarkModel.lite` for fastest real-time performance.
- Mirror the overlay on the front camera to match `CameraPreview`'s auto-mirrored texture.
- For advanced use, `prepareCameraFrame(...)` + `detectFromCameraFrame(...)` is the lower-level two-step API.

### Production pipeline

The snippet above is the minimum. A real live-camera screen also needs to drop
frames it cannot keep up with, track orientation as the device rotates, and map
results onto a preview that is cropped and possibly mirrored. `flutter_litert`
ships all of that, and this package's example app wires it together:

```dart
import 'package:flutter_litert/flutter_litert.dart';

final _throttle = FrameThrottle();   // drop frames while one is in flight
final _fps = FpsCounter();

void _onFrame(CameraImage image) {
  _throttle.run(() async {
    final rotation = rotationForFrame(
      width: image.width,
      height: image.height,
      sensorOrientation: camera.sensorOrientation,
      isFrontCamera: camera.lensDirection == CameraLensDirection.front,
      deviceOrientation: controller.value.deviceOrientation,
    );

    // The coordinate space results come back in. Map the overlay against
    // THIS, not the raw CameraImage size.
    final size = detectionSize(
      width: image.width, height: image.height,
      rotation: rotation, maxDim: 640,
    );

    final poses = await detector.detectFromCameraImage(
      image,
      rotation: rotation,
      maxDim: 640,
    );

    if (_fps.tick() && mounted) setState(() => fps = _fps.fps);
    if (mounted) setState(() { this.poses = poses; imageSize = size; });
  });
}
```

And in the overlay painter, one transform handles cover-fit cropping and
front-camera mirroring:

```dart
final t = CoverFitTransform.cover(
  sourceWidth: imageSize.width,
  sourceHeight: imageSize.height,
  viewWidth: size.width,
  viewHeight: size.height,
  mirror: isFrontCamera,
);
canvas.drawCircle(t.map(p.x, p.y), t.scaleLength(3), paint);
```

Without `FrameThrottle`, inference queues behind the stream and the overlay
drifts steadily further behind reality while the frame rate still looks healthy.

### The example app is the reference implementation

The [example app](https://pub.dev/packages/pose_detection/example) ships a complete, working live-camera screen
and is the best place to see these pieces used together in real code:

- frame throttling and FPS reporting
- orientation handling across all four device orientations
- front/back camera switching with correct mirroring
- cover-fit overlay mapping via `CoverFitTransform`
- running inference off the UI thread in a detection isolate

`face_detection_tflite`, `pose_detection`, `hand_detection`, and
`object_detection` all follow the same structure, so the pattern transfers
directly between them. See the
[Live camera](https://pub.dev/packages/flutter_litert#live-camera) section of
`flutter_litert` for the underlying helpers.

## Video Detection

In addition to still images and live camera feeds, `pose_detection` supports frame-by-frame inference on video files. The example app includes a fully working `VideoFileScreen` that shows the end-to-end flow:

1. **Open the video** with `cv.VideoCapture.fromFile(path)` (powered by [opencv_dart](https://pub.dev/packages/opencv_dart)).
2. **Read frames in a loop** with `cap.read()`, passing each `cv.Mat` directly to `detector.detectFromMat(frame)`.
3. **Draw results** onto the same `Mat` (bounding boxes + skeleton overlay).
4. **Write the annotated frame** to an output file with `cv.VideoWriter`, preserving the original FPS and resolution.
5. **Play back the result** in-app with the `video_player` package.

```dart
final cap = cv.VideoCapture.fromFile(path);
final fps = cap.get(cv.CAP_PROP_FPS);
final width = cap.get(cv.CAP_PROP_FRAME_WIDTH).toInt();
final height = cap.get(cv.CAP_PROP_FRAME_HEIGHT).toInt();

final writer = cv.VideoWriter.fromFile(outPath, 'avc1', fps, (width, height));

cv.Mat? frame;
while (true) {
  final (ok, mat) = cap.read(m: frame);
  frame = mat;
  if (!ok || frame.isEmpty) break;

  final List<Pose> poses = await detector.detectFromMat(frame);
  // draw poses on frame...
  writer.write(frame);
}

cap.release();
writer.release();
```

When the OS video backend has the `avc1` writer available, the output is an H.264 MP4 with the pose overlay baked in. See `VideoFileScreen` in the [example app](https://pub.dev/packages/pose_detection/example) for the full implementation including progress tracking, cancellation, temporal smoothing, and playback.

**Notes:**
- Video processing is CPU-bound and runs off the UI thread via the detector's isolate. The UI stays responsive.
- Use `PoseLandmarkModel.lite` or `PoseLandmarkModel.full` for a better speed/accuracy tradeoff when processing long videos.
- On Linux, GStreamer plugins are required to open MP4 files: `sudo apt install gstreamer1.0-libav gstreamer1.0-plugins-good gstreamer1.0-plugins-bad`.

## Background Processing

On native platforms, inference runs automatically in a background isolate: the UI thread is never blocked during detection or landmark extraction. On Flutter Web, inference runs asynchronously through the browser JavaScript/WebGPU/WASM runtime. No special configuration is needed; `PoseDetector` handles the platform-specific execution path internally.

## Advanced Usage

### Multi-person detection

The detector automatically handles multiple people in a single image:

```dart
final List<Pose> results = await detector.detect(imageBytes);
print('Detected ${results.length} people');

for (int i = 0; i < results.length; i++) {
  final Pose pose = results[i];
  print('Person ${i + 1}:');
  print('Bounding box: ${pose.boundingBox}');
  print('Confidence: ${pose.score.toStringAsFixed(2)}');
  print('Landmarks: ${pose.landmarks.length}');
}
```

**Interpreter Pool:** The detector maintains a pool of TensorFlow Lite interpreter instances for landmark extraction. Each interpreter adds ~10MB memory overhead.

```dart
final detector = PoseDetector();
await detector.initialize(
  interpreterPoolSize: 3,  // Number of interpreter instances
);
```

- **Default pool size**: 1
- When any hardware acceleration is active (auto, XNNPACK, or GPU), pool size is automatically forced to 1 to prevent thread contention

### Detect from a file path

`detectFromFilepath` reads the file and delegates to `detect`. Native-only (uses `dart:io`).

```dart
final List<Pose> poses = await detector.detectFromFilepath('/path/to/image.jpg');
```

### Detect from raw pixel bytes (zero-copy)

`detectFromMatBytes` accepts raw pixel data without constructing a `cv.Mat` first. Bytes are transferred to the background isolate via `TransferableTypedData` with no copy. Useful when you already have decoded pixel data from another source.

```dart
final List<Pose> poses = await detector.detectFromMatBytes(
  pixelBytes,          // Raw BGR pixel data
  width: imageWidth,
  height: imageHeight,
  matType: 16,         // CV_8UC3 (default)
);
```

## Web (Flutter Web)

This package supports Flutter Web using the same package import:

```dart
import 'package:pose_detection/pose_detection.dart';
```

Two web runtimes are available, selectable per `PoseDetector`:

1. **LiteRT.js with WebGPU delegate (default).** Google's official web runtime via `flutter_litert >= 2.5.2`. ~18x faster in real measurements (446 ms -> 25 ms / call on the heavy BlazePose model with mixed single/multi-person images). Auto-loaded from CDN on first use, no `web/index.html` changes required. Prefers WebGPU; falls back to WASM automatically on unsupported browsers.
2. **`tflite-js` (CPU/WASM, legacy).** Pass `useLiteRt: false` to opt into the previous default. No additional CDN scripts beyond those already loaded.

The main difference from native is how you load images:

- The Quick Start example above uses `dart:io` (`File(...)`), which is not available on web.
- On web, load an image as `Uint8List` (for example from a file picker, drag-and-drop, or network response) and call `detect(imageBytes)`.
- `detectFromMat(...)`, `detectFromMatBytes(...)`, `detectFromCameraFrame(...)`, `detectFromCameraImage(...)`, and `detectFromFilepath(...)` are unsupported on web and throw `UnsupportedError`. Use `detect(imageBytes)` instead.
- `interpreterPoolSize` and `performanceConfig` are accepted for API compatibility but are ignored on web.
- Models: A and B (bundled assets) work the same on the web. For runtime downloads use `PoseModels.download()`; its web default hosts (`raw.githubusercontent.com` and Hugging Face) send CORS headers, and the files are cached in browser storage.

```dart
final detector = await PoseDetector.create(
  mode: PoseMode.boxesAndLandmarks,
  landmarkModel: PoseLandmarkModel.heavy,
);

final List<Pose> poses = await detector.detect(imageBytes);

await detector.dispose();
```

### Web (LiteRT.js + WebGPU, default)

No extra configuration needed. LiteRT.js is the default runtime:

```dart
final detector = await PoseDetector.create(
  mode: PoseMode.boxesAndLandmarks,
  landmarkModel: PoseLandmarkModel.heavy,
  // liteRtAccelerator defaults to 'auto': prefers WebGPU, falls back to WASM.
);
```

`liteRtAccelerator` accepts:

| Value | Behavior |
|---|---|
| `'auto'` (default) | Try WebGPU; if compile fails (no `navigator.gpu`, or unsupported ops) fall back to WASM. |
| `'webgpu'` | Request WebGPU; falls back to WASM if WebGPU compile fails. |
| `'wasm'` | Use SIMD-optimized WASM. Use this to opt out of GPU even when available. |

The WASM fallback is still substantially faster than the legacy `tflite-js` path because LiteRT.js's WASM is SIMD-optimized.

To opt into the legacy tflite-js path, pass `useLiteRt: false`.

If you need to self-host the runtime (offline, strict CSP, or to pin a specific build), call `flutter_litert`'s `configureLiteRtLoader(moduleUrl: ..., wasmUrl: ...)` before any `PoseDetector.create`, or set `autoLoad: false` and load it from your own `<script>` tag instead.

### Benchmarks

Heavy BlazePose model on macOS Chrome 147, 5 images, 10 timed iterations each, averaged over 2 runs (see `runWebBenchmark.sh`):

| Image | Detections | Legacy tflite-js | LiteRT.js webgpu | Speedup |
|---|---|---|---|---|
| pose1 | 1 | 357 ms | 20 ms | 17.8× |
| pose2 | 1 | 357 ms | 18 ms | 19.9× |
| pose3 | 2 | 430 ms | 23 ms | 18.7× |
| pose4 | 6 | 726 ms | 46 ms | 15.9× |
| pose5 | 1 | 360 ms | 17 ms | 20.7× |
| **mean** | | **446 ms** | **25 ms** | **~18×** |

Detection counts are identical between the two runtimes on every image.

### Separate `example_web` app

The repository keeps the browser demo in `example_web/` (separate from `example/`) because the web sample uses browser-specific APIs (HTML file picker + canvas overlay) and UI flow. The demo uses the default `'auto'` accelerator (WebGPU with WASM fallback). Copy from <a href="https://github.com/hugocornellier/pose_detection/blob/main/example_web/lib/main.dart" target="_blank">example_web/lib/main.dart</a> as a starting point.

Run the web demo locally:

```bash
cd example_web
flutter pub get
flutter run -d chrome
```

Build for web:

```bash
cd example_web
flutter build web
```

## Requirements

- Dart 3.10+ and Flutter 3.47.5+ (`dartcv4 2.3.3` needs `meta 1.19.0`, which
  older `flutter_test` pins rule out).
- Android `minSdk` 24 and iOS 15.0 or newer, which `flutter_litert` 4.x needs.
  Both are Flutter's defaults for new apps.
- iOS builds on Xcode 27 need an iOS 15 deployment target. Set the Runner
  target (and `platform :ios` in `ios/Podfile`) to 15.0 or newer, add the block
  below to your app's `pubspec.yaml`, then run `flutter clean`:

  ```yaml
  hooks:
    user_defines:
      dartcv4:
        ios:
          deployment_target: '15.0'
  ```

  This has to live in the app: Dart only reads hook user-defines from the root
  package, so `pose_detection` cannot set it for you.

## Performance

### Hardware Acceleration

`PoseDetector` runs on one of two inference engines, selected at init:

- **Interpreter** (default). Classic TFLite. CPU via XNNPACK on every platform. GPU only via the platform delegates below, which are deprecated and platform-limited.
- **CompiledModel** (opt-in: `useCompiledModel: true`). LiteRT Next. Auto-selects GPU/NPU with automatic CPU fallback on every platform, and it is faster on CPU too (parity-checked: roughly 1.4x to 3.5x vs the plain Interpreter, at or above XNNPACK on most models).

| Platform | Interpreter GPU (default engine) | CompiledModel GPU (`useCompiledModel: true`) |
|----------|:---:|:---:|
| Android | ❌ CPU only (XNNPACK)* | ✅ |
| iOS / macOS | ✅ Metal* | ✅ |
| **Windows / Linux** | ❌ CPU only (XNNPACK) | ✅ |
| Web | WebGPU via `liteRtAccelerator` | (n/a) |

> \*flutter_litert 4.0.0 removed the Android Interpreter GPU delegate (`GpuDelegateV2`), because LiteRT 2.x has none, so on Android `PerformanceConfig.gpu()` runs XNNPACK and the GPU is reached through CompiledModel. The Metal delegate on iOS and macOS is unchanged. **On Windows and Linux, GPU is available only through CompiledModel**, because the Interpreter has no desktop GPU delegate.

```dart
// Default (Interpreter): CPU everywhere; GPU on Apple only.
final detector = await PoseDetector.create();

// CompiledModel: GPU/NPU where available, automatic CPU fallback.
// This is the only GPU path on Windows and Linux.
final detector = await PoseDetector.create(useCompiledModel: true);
```

### Accelerator selection (CompiledModel)

When `useCompiledModel: true`, two optional parameters control the LiteRT Next backend. They have no effect on the default Interpreter engine.

- `accelerators` (`Set<Accelerator>`, default `{Accelerator.gpu, Accelerator.cpu}`). The accelerators the backend may use. The runtime picks the fastest available and falls back through the set. If none initialize it throws, so include `Accelerator.cpu` to guarantee a fallback. The default requests GPU with CPU fallback.
- `precision` (`Precision`, default `Precision.fp16`). Numeric precision for the compiled graph. `Precision.fp32` trades speed for accuracy.

```dart
// CPU only, using CompiledModel's fast CPU runtime.
await PoseDetector.create(
  useCompiledModel: true,
  accelerators: {Accelerator.cpu},
);

// GPU only. Throws if the GPU backend cannot initialize.
await PoseDetector.create(
  useCompiledModel: true,
  accelerators: {Accelerator.gpu},
);

// NPU first, CPU fallback, at fp32 precision.
await PoseDetector.create(
  useCompiledModel: true,
  accelerators: {Accelerator.npu, Accelerator.cpu},
  precision: Precision.fp32,
);
```

`Accelerator` and `Precision` are exported from the package.

### Advanced Performance Configuration

`performanceConfig` tunes the **Interpreter** engine only. It has no effect when `useCompiledModel: true`.

```dart
// Auto mode (default), optimal for each platform
final detector = await PoseDetector.create();

// Force XNNPACK (all native platforms)
final detector = await PoseDetector.create(
  performanceConfig: PerformanceConfig.xnnpack(numThreads: 4),
);

// Force the Interpreter GPU delegate (Metal on Apple; XNNPACK on Android since flutter_litert 4.0.0; prefer CompiledModel)
final detector = await PoseDetector.create(
  performanceConfig: PerformanceConfig.gpu(),
);

// CPU-only (maximum compatibility)
final detector = await PoseDetector.create(
  performanceConfig: PerformanceConfig.disabled,
);
```
## Model sources and licences

The Dart code in this package is Apache 2.0 (see [`LICENSE`](LICENSE)). The model files are separate works, listed here file by file. All four are Apache 2.0 as well.

| File | What it does | Original source (exact version) | Maker | Code licence | Weights licence | Training data and its terms | Commercial use | Our modifications | SHA-256 (first 16) |
|---|---|---|---|---|---|---|---|---|---|
| `pose_landmark_lite.tflite` | 33 body landmarks + segmentation, lite (BlazePose GHUM 3D) | Member `pose_landmarks_detector.tflite` of https://storage.googleapis.com/mediapipe-models/pose_landmarker/ `pose_landmarker_lite.task` (float16, version 1) | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 ([BlazePose GHUM 3D model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf)) | Described in Google's model card | Yes (Apache-2.0 conditions) | Extracted from the `.task` zip as stored and renamed; bytes unchanged | `ad6cfd3c903eb31a` |
| `pose_landmark_full.tflite` | Same, full | Member `pose_landmarks_detector.tflite` of `pose_landmarker_full.task` (float16, version 1), same location | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 (same card) | Described in Google's model card | Yes (Apache-2.0 conditions) | Extracted as stored and renamed; bytes unchanged | `82be6d591b9dad7d` |
| `pose_landmark_heavy.tflite` | Same, heavy | Member `pose_landmarks_detector.tflite` of `pose_landmarker_heavy.task` (float16, version 1), same location | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 (same card) | Described in Google's model card | Yes (Apache-2.0 conditions) | Extracted as stored and renamed; bytes unchanged | `a0fe0e6cbaeb36b6` |
| `yolox_tiny_person_512_float32.tflite` | Person detector (YOLOX-tiny, run at 512x512; the package keeps the person class) | `yolox_tiny.onnx` from https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx (SHA-256 `427cc366d34e27ff`) | Megvii Inc. | Apache-2.0 | Apache-2.0 (published by the project, whose repository is Apache-2.0) | COCO train2017 ([terms](https://cocodataset.org/#termsofuse): annotations CC BY 4.0, images under their Flickr licences) | Yes (Apache-2.0 conditions) | Converted from ONNX to TensorFlow Lite float32 with onnx2tf 2.6.9 and TensorFlow 2.22.0; input size changed from 416x416 to 512x512; the input conversion (RGB 0-1 to the BGR 0-255 the original expects) and the box decoding folded into the graph; output reduced to the person class, laid out as `[1, 84, 5376]` (box, person score, 79 zero channels). Not retrained | `7a0f0400b938dacf` |

### What your app must do

- **All four files (Apache-2.0):** give your users a copy of the Apache License 2.0 and keep the attributions to Google LLC / MediaPipe and Megvii / YOLOX, including the modification notice for the converted YOLOX-tiny file (Apache-2.0 section 4(b)). The package's [`NOTICE`](NOTICE) holds all of it. The first model load registers that text with Flutter's `LicenseRegistry` (as "pose_detection models"), so `showLicensePage` and `LicensePage` already list it; apps with their own licences screen should show `NOTICE` there.
- **COCO:** the person detector was trained on COCO; the COCO annotations are CC BY 4.0 and the images remain under their own Flickr licences. This package ships no COCO images.

### Where the files are hosted

This package ships no model files on pub.dev. Each file is published unchanged as an asset of the [`models-v3` GitHub release](https://github.com/hugocornellier/pose_detection/releases/tag/models-v3), together with `LICENSE` and `NOTICE`. The three BlazePose files are also mirrored on Hugging Face at [hugocornellier/pose_detection-models](https://huggingface.co/hugocornellier/pose_detection-models), pinned to commit `00cc56371e88343aba445645ceab50577fd54d0b`. On the web, where GitHub release downloads send no CORS headers, the files come from `raw.githubusercontent.com` at the `models-v3` tag, then Hugging Face. Whichever host a file comes from, the downloader and `dart run pose_detection:download_models` check it against the SHA-256 in this package's built-in table.

### Only the models you use

An app gets only the models its code uses. `dart run pose_detection:download_models` with no flags (`--auto`) scans your app's `lib/` code and bundles only those files; `--models a,b` and `--all` choose explicitly. At runtime, `initialize()` loads only the person detector and, unless `mode` is `PoseMode.boxes`, the landmark model you configured (lite, full or heavy).

## Migration Guide

### 4.0.1

pose_detection no longer depends on `http`, `crypto` or `path_provider`
(see [No extra dependencies](#no-extra-dependencies)). Two changes can
affect your code:

- The `httpClient:` option of `PoseModels.download()` and
  `PoseModels.bundledThenDownload()` is replaced by `fetcher:` (see
  [fetcher](#fetcher)).
- On Windows and Linux the download cache moved (see
  [Where downloads are stored](#where-downloads-are-stored)). Files cached
  by 4.0.0 are downloaded once more; the old folder is left on disk.

### 4.0.0 breaking changes

#### Models are no longer inside the package

Pick how your app gets them (see [Getting the models](#getting-the-models)). To keep 3.x behaviour (everything offline, inside the app), run this once in your app's root folder and keep your code as it is:

```bash
dart run pose_detection:download_models
```

To download at runtime instead, pass `models:` to `create` or `initialize`:

```dart
final detector = await PoseDetector.create(
  landmarkModel: PoseLandmarkModel.lite,
  models: PoseModels.download(),
);
```

#### New person detector

The person detector is now YOLOX-tiny (`yolox_tiny_person_512_float32.tflite`, Apache 2.0); it replaces `yolov8n_float32.tflite`. The API is unchanged. The `detectorConf` default is now 0.64 (was 0.5): at 0.64 YOLOX-tiny keeps yolov8n's precision with the same person recall on COCO val2017 (0.518, yolov8n 0.516) and the same pose keypoint AP. Its box AP is lower (0.497, yolov8n 0.535), so boxes can be a little looser. `detectorIou` (0.45) and `maxDetections` (10) are unchanged. Boxes and scores differ slightly from 3.x, and so can the landmarks computed from them. If you passed `detectorConf: 0.5` yourself, consider 0.64.

### 3.0.0 breaking changes

#### Configuration moved from constructor to `initialize()`

Configuration parameters are no longer accepted by `PoseDetector(...)`. Use the no-argument constructor plus `initialize(...)`, or keep using `PoseDetector.create(...)` for one-step construction.

```dart
// Before (2.x)
final detector = PoseDetector(
  mode: PoseMode.boxesAndLandmarks,
  landmarkModel: PoseLandmarkModel.heavy,
);

// After (3.0)
final detector = PoseDetector();
await detector.initialize(
  mode: PoseMode.boxesAndLandmarks,
  landmarkModel: PoseLandmarkModel.heavy,
);

// Or one step
final detector = await PoseDetector.create(
  mode: PoseMode.boxesAndLandmarks,
  landmarkModel: PoseLandmarkModel.heavy,
);
```

#### `detectFromMat` signature changed

The `imageWidth` and `imageHeight` named arguments have been removed. Dimensions are now read directly from the Mat.

```dart
// Before (2.x)
final poses = await detector.detectFromMat(
  mat,
  imageWidth: mat.cols,
  imageHeight: mat.rows,
);

// After (3.0)
final poses = await detector.detectFromMat(mat);
```

#### Native `detect(...)` decode failures now throw

On native platforms, undecodable image bytes now throw `FormatException` instead of returning an empty list. Wrap `detect(...)` in a `try/catch` if your 2.x call site depended on silent failure. On web, decode failure still returns an empty list because browser image decode failure does not throw through this API.

```dart
try {
  final poses = await detector.detect(imageBytes);
  // Process poses...
} on FormatException {
  // Handle invalid or unsupported image bytes.
}
```

### Platform note: repeated `initialize()` calls

Native detectors throw `StateError` if `initialize()` is called twice without `dispose()`. The web detector disposes existing models and reinitializes.
