@TestOn('vm')
library;

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:pose_detection/src/pose_model_files.dart';

// The model notices registered on Flutter's licence page must be exactly the
// NOTICE file at the repo root.
void main() {
  test('poseModelNotice equals the NOTICE file', () {
    final notice = File('NOTICE').readAsStringSync();
    expect(poseModelNotice, notice);
  });
}
