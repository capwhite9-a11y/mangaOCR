# Keep ONNX Runtime reflection bridge targets when host app enables R8/ProGuard.
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
