## Unreleased

* `yolox_tiny_person_512_float32.tflite` is now also on Hugging Face, so every
  model file has a backup host: a download no longer fails when GitHub is
  unreachable. The file and its SHA-256 are unchanged. No API change.

## 4.0.3

* Requires dartcv4 2.3.3 or newer, which fixes a rare random crash in OpenCV
  calls such as resize (memory freed too early, opencv_dart issue #464).
* Apps whose `pubspec.lock` holds an older dartcv4 get the fix with
  `flutter pub upgrade`. No API change.

## 4.0.2

* Uses the model loading core in flutter_litert 4.5.0; the package's own copy
  is removed. No breaking change.
* Large model files download better: on native platforms a download streams
  to a file on disk instead of memory, and a cut download resumes where it
  stopped, also after the app is closed and opened again.
* New, optional: `headerTimeout:` and `onCacheWriteFailed:` on
  `PoseModels.download()` and `PoseModels.bundledThenDownload()`, and
  `loadFile` and `importFile` (see "Model loading types for packages" in
  flutter_litert's README).
* `ModelException`, `ModelErrorReason`, `ModelFile` and the other shared
  model loading names now come from flutter_litert, so an app that imports
  two detection packages built on flutter_litert 4.5.0 no longer needs a
  prefix for them.
* Depends on `flutter_litert` ^4.5.0.
* Example: camera_desktop 3.0.0. Windows camera overlays are no longer
  mirrored a second time, since 3.0.0 mirrors Windows frames like macOS and
  Linux. The live camera keeps asking for BGRA frames on desktop.

## 4.0.1

* No more `crypto`, `http` or `path_provider` dependency. The SHA-256 check
  is built in, downloads use `dart:io`'s `HttpClient` on native platforms and
  the browser's `fetch` on the web, and the cache folder is found without a
  plugin.
* Breaking for code that passed `httpClient:` to `PoseModels.download()`
  or `PoseModels.bundledThenDownload()`: it is replaced by `fetcher:`, a
  `ModelFetcher` (one GET returning the status code, the content length and
  the body as a byte stream). Wrap your own HTTP client in a `ModelFetcher`
  to keep using it; see "fetcher" in the README.
* The download cache moved on Windows and Linux (on Android, iOS and macOS
  it is the same folder as before): Windows
  `%LOCALAPPDATA%\<executable name>`, Linux `$XDG_DATA_HOME` or
  `~/.local/share` plus the executable name, each followed by
  `pose_detection/models-v3`. Files cached by 4.0.0 there are downloaded
  once more; the old folder is left on disk.
* Download progress now updates while each file arrives on the web too.
* `clearCache()` now removes only the package's own model files (before, it
  removed every file in the cache folder, including a folder passed as
  `cacheDirectory`).
* The README documents every model loading option: the `download_models`
  flags and how `--auto` decides, every `PoseModels.download()` option, the cache
  folder on each platform, every error reason with what to do, and the
  platform notes.
* Depends on `flutter_litert` ^4.4.0.

## 4.0.0

4.0.0 removes the AGPL-3.0 yolov8n model; every model is now Apache-2.0.
The package also no longer ships its model files (the pub archive drops
about 50 MB). By default an app bundles the models its code uses at build
time with one command, and `initialize()` reads them with no network at
runtime. Runtime downloads, mixes and custom sources are opt-in. See
"Getting the models" in the README.

### Breaking

* The `.tflite` files are no longer package assets. Run
  `dart run pose_detection:download_models` in your app: it finds the models
  your code uses, downloads them into `assets/pose_detection/models/`
  (SHA-256 checked) and adds that folder to your `pubspec.yaml`. Without it,
  `initialize()` throws a `PoseModelException` (`notBundled`) that gives the
  exact command.
* New person detector: YOLOX-tiny (`yolox_tiny_person_512_float32.tflite`,
  20.3 MB, Megvii, Apache-2.0) replaces `yolov8n_float32.tflite` (Ultralytics
  YOLOv8n, 12.9 MB). The API is unchanged. The `detectorConf` default is now
  0.64 (was 0.5), where YOLOX-tiny matches yolov8n's precision with the same
  person recall (COCO val2017: 0.518 vs 0.516) and the same pose keypoint
  AP; its box AP is lower (0.497 vs 0.535). `detectorIou` (0.45) and
  `maxDetections` (10) are unchanged. Boxes and scores differ slightly, and so
  can the landmarks computed from them. The detector takes about 1.2x the
  time of yolov8n on a CPU.
* `PoseDetector.initializeFromBuffers(yoloBytes: ...)` now expects the
  YOLOX-tiny file; yolov8n bytes no longer work. `landmarkBytes` is optional
  in `PoseMode.boxes` (and still required otherwise).
* `PoseMode.boxes` no longer loads a landmark model.

### Added

* `PoseModels`, the one way the detector gets its model files, passed as
  `models:` to `PoseDetector.create()` and `initialize()`:
  * `PoseModels.bundled({directory, bundle})` (default): app assets only,
    never the network.
  * `PoseModels.download({hosts, allowedModels, cacheDirectory,
    attemptsPerHost, timeout, httpClient})`: downloads, verifies and caches
    files, trying each host in order with retries (1 s, then 2 s, doubling).
    Default hosts: the GitHub `models-v3` release, then a Hugging Face mirror
    for the BlazePose files (on the web: `raw.githubusercontent.com`, then
    Hugging Face, both with CORS).
  * `PoseModels.bundledThenDownload({...})`: bundled files first, then the
    files in `allowedModels` downloaded; anything else fails with
    `notAllowed`, without network.
  * `PoseModels.custom(load)`: bytes from your own source.
  * Instance methods `load`, `missing`, `download(files, onProgress:)`
    (overall progress, its last event always reaches a fraction of 1.0),
    `isAvailable`, `remove`, `clearCache`; statics `PoseModels.files` (name,
    size, SHA-256, description) and `PoseModels.defaultHosts`.
* `PoseModelException` with `reason` (`ModelErrorReason`: `notBundled`,
  `notAllowed`, `offline`, `timeout`, `notFound`, `httpError`,
  `checksumMismatch`, `cacheWriteFailed`), `file`, `attempts` and a message
  whose first line sums up every attempt and then says what to fix.
* `ModelDownloadProgress` (file, file index and count, file and total bytes,
  `fraction`).
* `dart run pose_detection:download_models`: with no flags it scans your
  `lib/` for the pose_detection API you use and bundles only those models,
  printing why (a non-constant choice bundles every model it could need).
  Flags: `--models a,b`, `--all`, `--list`, `--out`, `--force`, `--host <url>`
  (repeatable), `--no-pubspec`.
* `PoseDetector.modelFilesFor(mode:, landmarkModel:)`: the files a
  configuration loads.
* The first model load registers the model notices with Flutter's
  `LicenseRegistry` ("pose_detection models"), so `LicensePage` lists them.

### Licences

* **The person detector is now `yolox_tiny_person_512_float32.tflite`
  (YOLOX-tiny, Megvii, Apache-2.0).** It replaces `yolov8n_float32.tflite`,
  Ultralytics YOLOv8n, which is licensed under AGPL-3.0 (earlier versions
  showed only an Apache 2.0 badge and never said so). If you shipped an
  earlier version, your app included an AGPL-3.0 model; upgrading removes
  it. The YOLOX-tiny file is a conversion of Megvii's `yolox_tiny.onnx`
  (release 0.1.1rc0) to TensorFlow Lite float32 at 512x512, reduced to the
  person class, not retrained; `NOTICE` has the exact steps.
* **Model licences are now documented file by file.** The README has a new
  "Model sources and licences" section, and the package now has a `NOTICE`
  file and `LICENSES/Apache-2.0.txt`. Apps that bundle or download the models
  should show that `NOTICE` in their licences screen.
* The BlazePose landmark models remain Apache-2.0 (Google MediaPipe).

### Migration from 3.x

* Run `dart run pose_detection:download_models` once in your app (again
  whenever you change which models your code uses). Your detector code stays
  the same:

  ```dart
  final detector = await PoseDetector.create(); // reads the bundled models
  ```

* Or download at runtime instead of bundling:

  ```dart
  final detector = await PoseDetector.create(
    landmarkModel: PoseLandmarkModel.lite,
    models: PoseModels.download(),
  );
  ```

  Release builds on Android need the `INTERNET` permission, sandboxed macOS
  apps the `com.apple.security.network.client` entitlement.
* Apps that load the files themselves (`initializeFromBuffers`): get the
  YOLOX-tiny file with `dart run pose_detection:download_models --models
  yolox_tiny_person_512_float32.tflite` or from the `models-v3` release.

## 3.9.2

* Ready for Flutter 3.50: the package analyzes clean again now that
  Flutter deprecates `package:flutter/material.dart`, so pub.dev keeps its
  static analysis points.
* Removed the plugin's unused Android Gradle project. Android has always
  used the Dart plugin class, so the Gradle project was never built. This
  clears pub.dev's "Legacy Kotlin configuration" note.
* The example app builds on Flutter 3.50 (Gradle 9.5.0, AGP 9.3.1,
  Kotlin 2.4.20).
* The example app's Linux build configures with CMake 4 again: its plugin
  tests use googletest 1.14.0.
* Depend on `flutter_litert ^4.1.1` (was `^3.9.2`). This package's API is
  unchanged, but flutter_litert 4.x needs Android `minSdk` 24 and iOS 15.0,
  Flutter's defaults for new apps.
* Android: flutter_litert 4.0.0 removed the Interpreter GPU delegate, so
  `PerformanceConfig.gpu()` runs XNNPACK there. Use `useCompiledModel: true`
  for the GPU on Android. The README's acceleration notes now say so.
* No API changes.

## 3.9.1

* `detectFromCameraImage` now reads a desktop frame's byte order from
  `CameraImage.format.raw` instead of assuming BGRA only on macOS, so camera
  streams decode correctly on camera_desktop 2.0.0 (BGRA on every desktop
  platform) as well as 1.x (RGBA on Linux and Windows). Linux and Windows
  frames from camera_desktop 2.0.0 were previously decoded with red and blue
  swapped. Other `format.raw` values keep the old default, and an explicit
  `isBgra` still wins, so drop any `isBgra: Platform.isMacOS` you pass.
* Depend on `flutter_litert ^3.9.2`, which provides the frame-based default.
* The example app depends on `camera_desktop ^2.0.0`.
* No API changes.

## 3.9.0

* Depend on `flutter_litert ^3.9.1`, which updates Android's CompiledModel
  runtime to LiteRT Next 2.2.0 and the web runtime to LiteRT.js 2.5.3.
* The example app depends on `camera_desktop ^1.2.2`.
* No API changes.

## 3.8.0

* Depend on `flutter_litert ^3.9.0`, `opencv_dart ^2.2.2`, `dartcv4 ^2.3.1`, and
  `meta ^1.19.0`. The direct `dartcv4` constraint exists only so resolution can
  never keep a `dartcv4` release whose iOS CMake hook hardcodes a 12.0
  deployment target, which Xcode 27 rejects; no Dart source imports it.
* Also require `hooks ^2.0.0`. The `dartcv4 2.3.1` link hook uses the hooks 2.x
  `LinkInput` API but still accepts hooks 1.x, so a lockfile that kept hooks
  1.x failed every profile and release build with a `recordedUses` compile
  error. The floor makes `pub get` move `hooks` forward (and with it
  `code_assets` and `objective_c`). No Dart source imports it either.
* Raise the Flutter floor to 3.47.5. Earlier Flutter releases pin `meta 1.18.0`
  through `flutter_test`, which cannot coexist with `dartcv4 2.3.1`.
* Building for iOS with Xcode 27 needs an iOS 15 deployment target. Set the
  Runner target (and `platform :ios` in the Podfile) to 15.0 or newer and add
  this to the app's `pubspec.yaml`; hook user-defines are only honoured from
  the root package, so a dependency cannot supply it for you:

  ```yaml
  hooks:
    user_defines:
      dartcv4:
        ios:
          deployment_target: '15.0'
  ```

  Run `flutter clean` afterwards so the cached OpenCV build is regenerated.
* The example no longer overrides `dartcv4` with a patched fork; `dartcv4 2.3.1`
  takes the macOS deployment target from the Runner.
* No API changes. Verified with the hosted `flutter_litert 3.9.0` on macOS 27,
  Xcode 27, and the iOS 27 simulator.

## 3.7.0

* **Default precision is now `Precision.fp32` instead of `fp16`.** This changes
  numeric output. `flutter_litert` 3.8.0 changed its own default for the same
  reason: across 29 published detection models measured on five GPUs, fp16
  matched a plain-CPU reference for only about a fifth of them, while fp32
  matched every model that compiled. These graphs emit pixel-space coordinates
  and landmark positions, and fp16 carries about three decimal digits of
  mantissa, so the error lands directly on output geometry. The cost is real and
  worth stating plainly: fp32 is a median 29.9% slower on GPU across those five
  GPUs, with Apple M4 the lone exception at 6.5% faster. Pass
  `precision: Precision.fp16` explicitly to restore the previous behaviour,
  ideally per model and validated on your target GPU.
* Pose models had the worst fp16 accuracy of any family measured:
  `pose_landmark_lite` missed CPU-reference parity by 159x the tolerance on
  Adreno 740 and `pose_landmark_full` by 75-85x on every other GPU tested. The
  new fp32 default is therefore especially significant here.
* Pin `flutter_litert` to `^3.8.0`.
* Rename the example app's engine badge from `CM` / `XNN` to
  `CM` / `Interpreter`. `XNNPACK` is only the delegate the `Interpreter` path
  uses on desktop and Android; on iOS that path runs the Metal delegate, so an
  `XNN` label was wrong there. The badge switches between the two
  `flutter_litert` engine classes, `CompiledModel` and `Interpreter`, so it now
  names those. The button is fixed-width so swapping labels does not shift the
  surrounding controls. Example-only change; no library code is affected.

## 3.6.0

* iOS now runs the YOLO person detector on the Metal GPU on the default
  CompiledModel path, cutting live-camera latency roughly 4x on device
  (measured on iPhone: ~100ms to ~22ms per frame, with detection keeping
  pace with the 24 fps camera stream). The CPU pin dated from v2.0.6, when
  the old TFLite Metal GPU delegate produced inconsistent detection counts
  (10 vs 2 on the same image); the LiteRT Next Metal accelerator used by
  the CompiledModel path shows stable counts at fp16 on device. The
  interpreter path keeps its XNNPACK override on iOS because it still uses
  the old delegate.
* CompiledModel GPU-to-CPU fallbacks are no longer silent: the YOLO and
  landmark models log the fallback error and the compiled accelerator set
  in debug builds (`[pose-accel]` lines).
* Fix (example): `PoseSmoother` rebuilt each `Pose` to write filtered landmark
  coordinates but omitted `segmentationMask` from the constructor call, so
  enabling smoothing silently dropped masks. The example app never enables
  segmentation so nothing surfaced it, but the smoother reads as
  general-purpose and example code exists to be copied. Adds `example/test`
  with a regression test that fails without the fix, plus coverage for the
  null-mask case, the unfiltered scalar fields, and the disabled no-op path.
* Deprecate `CameraPoseOverlayPainter` in favour of `CameraPoseOverlay`. The
  painter scales x and y independently, so it only maps correctly when the
  paint box already matches the detection image's aspect ratio; over a
  cover-fitted preview it stretches the overlay. The widget performs the same
  job through a cover fit. Deprecated rather than changed, since altering its
  mapping would move overlays for downstream users who sized their box to match.
* Adopt the shared `flutter_litert` 3.6.0 helpers in place of local copies:
  `aggregateActiveAccelerator` for the multi-runner accelerator aggregation
  (this package already had the correct any-WebGPU behaviour, so this is
  de-duplication rather than a fix), `compiledModelFromBufferAuto` for the
  `{gpu, cpu}` branch at both CompiledModel call sites, and `iouLTRB` for
  track matching.
* Remove the `web_image_utils` re-export shim and import from `flutter_litert`
  directly.
* Update flutter_litert -> 3.6.0.
* Expand the README live camera section with the full production pipeline
  (frame throttling, orientation handling, cover-fit overlay mapping).

## 3.5.3

* Fix landmark confidence decoding for the lite, full, and heavy BlazePose
  models. Their overall score tensor is already produced by a TFLite
  `LOGISTIC` op, so it is now used directly instead of passing through a
  second sigmoid. The default `minLandmarkScore: 0.5` gate can once again
  reject blank or low-confidence crops.
* Return the bundled YOLOv8 person's actual class probability as `Pose.score`.
  The detector now uses flutter_litert's explicit probability mode rather than
  compensating for its legacy logit decoder by transforming the threshold.
  Filtering is unchanged, while reported confidence is calibrated correctly.
* Bump the pose pipeline cache key because identical inputs can now produce
  different landmark inclusion and confidence output.
* Update flutter_litert -> 3.5.1.

## 3.5.2

* Update flutter_litert -> 3.5.0

## 3.5.1

* Web: the `auto` accelerator now resolves through flutter_litert's capability probe (`resolveWebAccelerator`): WebGPU is selected only on Chromium with a real hardware adapter, and everything else starts on WASM. Fixes Firefox 152, whose WebGPU compiles and runs cleanly but far slower than WASM SIMD, so the error-driven fallback could never catch it.
* Web: after an `auto` init lands on WebGPU, a timed warmup on the YOLO stage (`WebGpuFallback.maybeSwapIfWebGpuSlow`) swaps all runners to WASM when the median run exceeds the budget.
* Web: Safari initializes again; flutter_litert now serves LiteRT.js from its wasm directory default, so Safari receives the compat build instead of failing to parse the relaxed-SIMD build (`relaxed simd instructions not supported`).
* Update flutter_litert -> 3.4.1 (also brings the web `CompiledModel` WebGPU compile watchdog: a compile attempt that never settles falls back to WASM instead of hanging).
* example_web: mirror backend + fps into the page title and add `?screen=camera|video|still` deep links for automated validation.

## 3.5.0

* Add opt-in person **segmentation masks**. Initialize with `enableSegmentation: true` (under `PoseMode.boxesAndLandmarks`) to receive a coarse BlazePose person mask per detected pose via `Pose.segmentationMask`. The landmark model already computes this mask on every inference, so returning it adds no inference cost. New `SegmentationMask` type exposes `confidenceAt(x, y)` sampling and `toRgbaBytes()` for rendering. Off by default; populated on native platforms only (web accepts the flag for API parity but leaves the mask `null`).
* Fix the YOLOv8 person detector emitting phantom detections. The bundled model outputs class probabilities, not raw logits, but the shared decoder applies a sigmoid to every score, so background anchors near 0 cleared the confidence gate as `sigmoid(0) = 0.5`. That produced thousands of low-confidence boxes that NMS then collapsed into a random one-to-four detections. The detector now cancels the extra activation so the threshold compares against the model's actual probability.

## 3.4.0

* Update flutter_litert -> 3.2.0
* Import native-only flutter_litert APIs via `package:flutter_litert/native.dart` so they resolve under static analysis (flutter_litert 3.2.0 moved `InterpreterFactory`, `InterpreterPool`, and `IsolateWorkerBase` behind the native conditional export). No runtime or API change.

## 3.3.0

* Update flutter_litert -> 3.1.1
* Add optional LiteRT Next `CompiledModel` inference (GPU with automatic CPU fallback); enable with `useCompiledModel: true`. The default engine remains the Interpreter, so existing code is unchanged.
* Add a flat YOLO decoder and adopt the shared flutter_litert helpers (flat YOLO decode, GPU fallback, camera frame decode plan).

## 3.2.1

* Update flutter_litert -> 2.8.3

## 3.2.0

* Update flutter_litert -> 2.8.0
* Complete Swift Package Manager migration: example apps build via SPM without CocoaPods

## 3.1.5

* Remove unused Darwin podspecs for Dart-only iOS/macOS plugin registration.

## 3.1.4

* Update flutter_litert -> 2.5.8

## 3.1.3

* Update flutter_litert -> 2.5.5

## 3.1.2

* Update flutter_litert to 2.5.3 and camera_desktop to 1.1.4

## 3.1.1

* Update documentation and dartdocs

## 3.1.0

**Web:** LiteRT.js (WebGPU + WASM fallback) is now the default web runtime.
  * `useLiteRt` now defaults to `true` so no opt-in is required. Pass `useLiteRt: false` to use the legacy tflite-js path. `liteRtAccelerator` (`String`, default `'auto'`) controls the backend: `'auto'` and `'webgpu'` request WebGPU with WASM fallback when WebGPU compile fails, while `'wasm'` opts out of GPU. On browsers without WebGPU support, `'auto'` falls back to WASM transparently. Both runtimes load from CDN on first use with no `web/index.html` changes required; see `configureLiteRtLoader` in `flutter_litert` for self-hosting options.
* Update flutter_litert -> 2.5.2

## 3.0.2

* Update flutter_litert -> 2.5.0

## 3.0.1

* Update flutter_litert -> 2.4.1

## 3.0.0

**Breaking:**
* `PoseDetector` configuration moves from the constructor to `initialize()`. `PoseDetector({mode: ..., landmarkModel: ..., ...})` → `PoseDetector()` + `await detector.initialize(mode: ..., landmarkModel: ..., ...)`. Matches `FaceDetector`'s shape. `PoseDetector.create({...})` continues to accept the same named params unchanged.
* `PoseDetector.detectFromMat` signature changed. `detectFromMat(cv.Mat, {required int imageWidth, required int imageHeight})` is now `detectFromMat(cv.Mat)`. Dimensions are read from the Mat directly. Existing callers must drop the `imageWidth` and `imageHeight` named arguments.
* `detect(...)` no longer swallows exceptions. Undecodable native image bytes now throw `FormatException` (matching `FaceDetector` and `HandDetector` behaviour) rather than silently returning an empty list. Wrap `detect(...)` in a `try/catch` if your callsite depended on the previous silent-failure behaviour. On web, decode failure still returns an empty list because browser image decode failure does not throw through this API.

* On native platforms, inference now runs in a dedicated background isolate, keeping the UI thread free. Previously, native inference ran on the calling thread.
* Add `PoseDetector.create({...})` one-step factory (mirrors `FaceDetector.create` and `HandDetector.create`).
* Add `detectFromFilepath(String path)`: reads the file and delegates to `detect`.
* Add `detectFromMatBytes(Uint8List, {required int width, required int height, int matType})` zero-copy fast path via `TransferableTypedData`.
* Add `initializeFromBuffers({required Uint8List yoloBytes, required Uint8List landmarkBytes})` for callers that load model bytes independently of Flutter's asset system.
* Add `isReady` getter as an alias for `isInitialized`.
* Add a top-level Live Camera Detection section to the README, modelled on `face_detection_tflite`'s `packYuv420` + native `cv.cvtColor` pattern, and remove the orphan `assets/models/pose_detection.tflite` left over from the pre-YOLOv8n scaffold.
* Expand `flutter_litert` re-exports through the `pose_detection` barrel to match `face_detection_tflite`: tensor helpers (`createNHWCTensor4D`, `fillNHWC4D`, `allocTensorShape`, `flattenDynamicTensor`), math helpers (`sigmoid`, `sigmoidClipped`, `clamp01`, `clip`), letterbox helpers (`computeLetterboxParams`, `LetterboxParams`), BGR→RGB byte helpers (`bgrBytesToRgbFloat32`, `bgrBytesToSignedFloat32`), and `PerformanceMode`. Consumers no longer need a direct `flutter_litert` import for these.

## 2.1.1

* Add public `PoseDetector.modelVersion` and `PoseDetector.modelVersionFor(...)` APIs for downstream cache invalidation.

## 2.1.0

* Fix live camera in the example app on Android (previously detections were sideways and unreliable):
  * Apply rotation to raw landscape camera frames before detection so the pose detector sees upright people. `_rotationFlagForFrame` handles all four device orientations (portrait up/down, landscape left/right) via a combined `sensorOrientation` + `DeviceOrientation` formula.
  * Mirror the overlay on Android front camera to match `CameraPreview`'s auto-mirrored preview texture.
  * Replace the per-pixel Dart YUV loop with `flutter_litert`'s shared `packYuv420` helper + native `cv.cvtColor` on mobile (iOS NV12, Android NV21 / I420).
  * Replace the per-pixel Dart BGRA→BGR / RGBA→BGR loop with native `cv.cvtColor` on desktop (macOS / Linux).
* Align example app live-camera layout with `face_detection_tflite`: Material+Row top bar (replaces AppBar), flip-camera button, FPS + detection-time display, rotating top bar in landscape with safe-area padding, and a settings popup housing pose-specific controls (landmark-model chips: Lite / Full / Heavy).
* Re-export `packYuv420`, `YuvPlane`, `YuvLayout`, and `PackedYuv` from `flutter_litert` through the `pose_detection` barrel.
* Update `flutter_litert` to `^2.2.0`.

## 2.0.10

* Update flutter_litert -> 2.1.0

## 2.0.9

* Update flutter_litert to 2.0.13

## 2.0.8

* Update flutter_litert -> 2.0.12

## 2.0.7

* Update flutter_litert 2.0.10 -> 2.0.11

## 2.0.6

* Fixed Metal GPU delegate producing inconsistent detection counts on iOS

## 2.0.5

* Update documentation

## 2.0.4

* Update flutter_litert 2.0.8 -> 2.0.10

## 2.0.3

* Enable auto hardware acceleration by default (XNNPACK on all native platforms, Metal GPU on iOS)
* Update flutter_litert 2.0.6 -> 2.0.8

## 2.0.2

* Update flutter_litert 2.0.5 -> 2.0.6 

## 2.0.1

* Fix Xcode build warnings by declaring PrivacyInfo.xcprivacy as a resource bundle in iOS and macOS podspecs

## 2.0.0

**Breaking:** `Point` now uses `double` coordinates. `BoundingBox` is now a 4-corner Point-based type.

* Use shared `Point` and `BoundingBox` from `flutter_litert` 2.0.0
* `toPixel()` now returns full-precision `double` coordinates (was truncating to `int`)
* Extract `PersonDetectorBase` shared between native and web detectors
* Simplify model classes and detector implementations
* Remove integration tests from unit test suite
* Remove dead test helpers (`test_config.dart`)

## 1.0.7

* Update `camera_desktop` 1.0.1 -> 1.0.3

## 1.0.6

* Update `flutter_litert` -> 1.2.0
* Refactor to use `flutter_litert` shared utilities (`InterpreterFactory`, `InterpreterPool`, `PerformanceConfig`)

## 1.0.5

* Update `opencv_dart` 2.1.0 -> 2.2.1
* Update `flutter_litert` 1.0.2 -> 1.0.3

## 1.0.4

* Update `flutter_litert` 1.0.1 -> 1.0.2

## 1.0.3

* Update documentation

## 1.0.2

* Update `flutter_litert` to 1.0.1, `camera` to 0.12.0

## 1.0.1

* Update `flutter_litert` to 0.2.2

## 1.0.0

* Initial release
* Person detection using YOLOv8
* Pose landmark detection with MediaPipe Pose
* Support for lite, full, and heavy models
* Box-only and full landmark detection modes
