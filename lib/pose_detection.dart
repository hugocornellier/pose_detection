/// On-device pose detection and landmark estimation using TensorFlow Lite.
///
/// This library provides a Flutter plugin for real-time human pose detection.
/// It detects persons in images with a YOLOX-tiny person detector and
/// extracts 33 body landmarks (keypoints) for each detected person with
/// Google's MediaPipe BlazePose models.
///
/// **Quick Start:**
/// ```dart
/// import 'package:pose_detection/pose_detection.dart';
///
/// // One-step construction
/// final detector = await PoseDetector.create();
///
/// // Or two-step, if you need to configure between construction and init
/// final detector = PoseDetector();
/// await detector.initialize();
///
/// final poses = await detector.detect(imageBytes);
/// for (final pose in poses) {
///   print('Person detected at ${pose.boundingBox}');
///   if (pose.hasLandmarks) {
///     final nose = pose.getLandmark(PoseLandmarkType.nose);
///     print('Nose position: (${nose?.x}, ${nose?.y})');
///   }
/// }
///
/// await detector.dispose();
/// ```
///
/// **Main Classes:**
/// - [PoseDetector]: Main API for pose detection (background isolate on native; async browser runtime on web)
/// - [Pose]: Detected person with bounding box and optional 33 landmarks
/// - [PoseLandmark]: Single body keypoint with 3D coordinates and visibility
/// - [PoseLandmarkType]: Enum of 33 body parts (nose, shoulders, knees, etc.)
/// - [BoundingBox]: Axis-aligned rectangle for person location
/// - [PoseModels]: Where the model files come from (bundled at build time,
///   downloaded at runtime, or your own source)
///
/// **Detection Modes:**
/// - [PoseMode.boxes]: Fast detection returning only bounding boxes
/// - [PoseMode.boxesAndLandmarks]: Full pipeline with 33 landmarks per person
///
/// **Model Variants:**
/// - [PoseLandmarkModel.lite]: Fastest, good accuracy
/// - [PoseLandmarkModel.full]: Balanced speed/accuracy
/// - [PoseLandmarkModel.heavy]: Slowest, best accuracy (default)
library;

export 'src/types.dart';
export 'src/detector/pose_detector.dart' show PoseDetector;
export 'src/model_loading/pose_detection_model_loading.dart';
export 'src/dart_registration.dart';
export 'src/ui/pose_overlay.dart';
export 'src/ui/demo_controls.dart';
export 'src/ui/timing_widgets.dart';

export 'src/exports/opencv_exports.dart';

export 'package:flutter_litert/flutter_litert.dart'
    show
        Accelerator,
        Precision,
        PerformanceMode,
        PerformanceConfig,
        createNHWCTensor4D,
        fillNHWC4D,
        allocTensorShape,
        flattenDynamicTensor,
        sigmoid,
        sigmoidClipped,
        clamp01,
        clip,
        computeLetterboxParams,
        LetterboxParams,
        bgrBytesToRgbFloat32,
        bgrBytesToSignedFloat32,
        Point,
        BoundingBox,
        packYuv420,
        YuvPlane,
        YuvLayout,
        PackedYuv,
        CameraPlane,
        CameraFrame,
        CameraFrameConversion,
        CameraFrameRotation,
        prepareCameraFrame,
        prepareCameraFrameFromImage,
        rotationForFrame,
        detectionSize,
        coverFitScaleOffset,
        barQuarterTurns,
        FpsCounter,
        drawLandmarkMarker,
        drawSkeletonConnections,
        drawBoundingBoxOutline;
