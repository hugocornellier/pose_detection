import 'package:flutter/foundation.dart';

import 'model_loading/pose_detection_models.dart';
import 'types.dart';

/// YOLOX-tiny person detector (512x512 input, Apache-2.0).
const String poseDetectorModelFile = 'yolox_tiny_person_512_float32.tflite';

/// File name of the BlazePose landmark model for [model].
String poseLandmarkModelFile(PoseLandmarkModel model) =>
    'pose_landmark_${model.name}.tflite';

/// Model files a detector with these settings loads, in load order: the
/// person detector, then the landmark model unless [mode] is
/// [PoseMode.boxes].
List<String> poseModelFilesFor({
  PoseMode mode = PoseMode.boxesAndLandmarks,
  PoseLandmarkModel landmarkModel = PoseLandmarkModel.heavy,
}) => [
  poseDetectorModelFile,
  if (mode != PoseMode.boxes) poseLandmarkModelFile(landmarkModel),
];

/// Loads [files] from [provider] concurrently, in the order given.
///
/// The first call also adds the model notices to Flutter's licence page.
Future<List<Uint8List>> loadPoseModelFiles(
  PoseModels provider,
  List<String> files,
) {
  _registerModelLicenses();
  return Future.wait([for (final file in files) provider.load(file)]);
}

bool _modelLicensesRegistered = false;

/// Adds [poseModelNotice] to Flutter's licence page, once. Flutter collects
/// only each package's LICENSE file, and the model notices live in NOTICE.
void _registerModelLicenses() {
  if (_modelLicensesRegistered) return;
  _modelLicensesRegistered = true;
  LicenseRegistry.addLicense(
    () => Stream<LicenseEntry>.value(
      const LicenseEntryWithLineBreaks([
        'pose_detection models',
      ], poseModelNotice),
    ),
  );
}

/// The text of the package's NOTICE file (the model sources and licences).
/// A unit test checks that the two stay equal.
const String poseModelNotice = r'''pose_detection
Copyright 2026 Hugo Cornellier

The Dart source code of this package is licensed under the Apache License,
Version 2.0. See LICENSE.

The model files this package uses are not part of the pub.dev package. They are
published as assets of the models-v3 release
(https://github.com/hugocornellier/pose_detection/releases/tag/models-v3).
The BlazePose files are also mirrored at
https://huggingface.co/hugocornellier/pose_detection-models
(commit 00cc56371e88343aba445645ceab50577fd54d0b). Every model file is
licensed under the Apache License, Version 2.0 (LICENSES/Apache-2.0.txt,
https://www.apache.org/licenses/LICENSE-2.0). Apps that bundle or download
them must keep the notices below.

--------------------------------------------------------------------------------
GOOGLE MEDIAPIPE MODELS (Apache License, Version 2.0)
--------------------------------------------------------------------------------

pose_landmark_full.tflite, pose_landmark_heavy.tflite, pose_landmark_lite.tflite

    Created by Google LLC as part of MediaPipe
    (https://github.com/google-ai-edge/mediapipe) and redistributed unmodified
    under the Apache License, Version 2.0. Each is the member
    pose_landmarks_detector.tflite of the official
    pose_landmarker_{full,heavy,lite}.task (float16, version 1) bundle at
    https://storage.googleapis.com/mediapipe-models/pose_landmarker/,
    extracted as stored and renamed; the bytes are exactly Google's. The
    MediaPipe source repository carries no NOTICE file of its own.

--------------------------------------------------------------------------------
MEGVII YOLOX-TINY PERSON DETECTOR (Apache License, Version 2.0)
--------------------------------------------------------------------------------

yolox_tiny_person_512_float32.tflite

    A converted and modified form of the YOLOX-tiny (COCO) model from Megvii
    YOLOX (https://github.com/Megvii-BaseDetection/YOLOX).
    Copyright (c) Megvii Inc. All rights reserved. Licensed under the
    Apache License, Version 2.0.
    Source weights (SHA-256
    427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7):
    https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx

    Modification notice (Apache License 2.0, section 4(b)): changed by Hugo
    Cornellier on 2026-12-09. The graph was converted from ONNX to TensorFlow
    Lite (float32) with onnx2tf 2.6.9 and TensorFlow 2.22.0; the input size
    was changed from 416x416 to 512x512; the input conversion (RGB 0-1 to the
    BGR 0-255 order the original model expects) and the box decoding were
    folded into the graph; the output was reduced to the COCO "person" class
    and laid out as [1, 84, 5376] (cx, cy, w, h normalized to the input size,
    the person score, then 79 zero channels). The weights were not
    retrained.

    Training data: COCO train2017. The COCO annotations are licensed under a
    Creative Commons Attribution 4.0 License, (c) COCO Consortium
    (https://cocodataset.org/#termsofuse). The images belong to their Flickr
    owners and are subject to the Flickr terms of use.
''';
