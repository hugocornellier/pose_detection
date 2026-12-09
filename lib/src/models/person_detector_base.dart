// ignore_for_file: public_member_api_docs

import 'dart:typed_data';
import 'package:meta/meta.dart';
import 'package:flutter_litert/flutter_litert.dart';

abstract class PersonDetectorBase {
  @protected
  dynamic interpreter;
  @protected
  bool isInitializedFlag = false;
  @protected
  late int inW;
  @protected
  late int inH;
  @protected
  final outShapes = <List<int>>[];
  @protected
  Float32List? inputBuffer;
  @protected
  Map<int, Object>? cachedOutputs;

  bool get isInitialized => isInitializedFlag;

  @visibleForTesting
  List<Map<String, dynamic>> decodeOutputsForTest(List<dynamic> outputs) {
    return decodeAndSplitOutputs(outputs);
  }

  /// Layout of the single detector output `[1, d1, d2]`: channel-major when
  /// the smaller dim is 84/85 (80-class COCO heads, like the bundled
  /// `[1, 84, 5376]` YOLOX-tiny output), else anchor-major (`[1, N, C]`).
  /// Matches flutter_litert's decodeDetectionOutputs.
  @protected
  ({int channels, int anchors, bool channelMajor}) outputLayout() {
    final List<int> shape = outShapes[0];
    final int d1 = shape[shape.length - 2];
    final int d2 = shape[shape.length - 1];
    if (d1 < d2 && (d1 == 84 || d1 == 85)) {
      return (channels: d1, anchors: d2, channelMajor: true);
    }
    return (channels: d2, anchors: d1, channelMajor: false);
  }

  @protected
  void disposeBase() {
    interpreter?.close();
    interpreter = null;
    cachedOutputs = null;
    isInitializedFlag = false;
  }
}
