# model_loading_web

Web test harness for pose_detection's model loading. It checks, in a real
browser, every mode and error that the native integration test
(example/integration_test/model_loading_integration_test.dart) checks, that
the default web hosts (raw.githubusercontent.com and Hugging Face) send CORS
headers, and that the web PoseDetector runs on the models it loads. The
example app uses FFI (OpenCV, camera) and does not build for the web.

```sh
dart run pose_detection:download_models --models yolox_tiny_person_512_float32.tflite
chromedriver --port=4444 &
flutter drive --profile --driver=test_driver/integration_test.dart \
  --target=integration_test/model_loading_web_test.dart \
  -d web-server --browser-name=chrome
```

It is excluded from the published package (.pubignore).
