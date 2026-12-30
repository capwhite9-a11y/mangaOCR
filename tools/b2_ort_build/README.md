# B2 漫画 OCR 模型与 ARM64 运行时

## 安装运行时

已有 AAR 时，在项目根目录执行以下命令。只支持 arm64-v8a。

```powershell
New-Item -ItemType Directory -Force app/libs
Copy-Item C:\artifacts\ort-comic-arm64.aar app/libs/ort-comic-arm64.aar
```

若应用尚未包含本地 AAR，在 `app/build.gradle.kts` 的 `dependencies` 中按文件是否存在加载它。

```kotlin
val ort = file("libs/ort-comic-arm64.aar")
if (ort.isFile) implementation(files(ort))
```

发布版开启混淆时，在应用的 ProGuard 规则中保留 `-keep class ai.onnxruntime.** { *; }`。重新打包后在 ARM64 设备调用 `OrtRuntimeProbe.inspect()`，确认 `available` 为真，再分别加载两个模型验证算子支持。

## 从源码构建

准备 JDK 17、Python 3.11、CMake、Ninja、Android SDK 35 和 NDK r26d，设置 `JAVA_HOME`、`ANDROID_HOME`、`ANDROID_NDK_HOME`。Windows 需允许创建符号链接。首次构建需联网。

```powershell
git clone --recursive --branch v1.20.1 https://github.com/microsoft/onnxruntime.git C:\src\ort
.\tools\b2_ort_build\build_slim_ort_arm64.ps1 -OrtRoot C:\src\ort
```

脚本使用上游 `build_aar_package.py`，完成后直接覆盖应用目录中的同名 AAR 并输出 SHA-256。若使用自带 AAR 打包功能的分支，可追加 `-BuildAndroid C:\src\ort\build_android.py`，该脚本需支持 `--build_dir` 并在其中输出唯一的 AAR。

`comic_ocr_ops.config` 覆盖 opset 1–20 的常用算子。DepthwiseConv 对应分组 Conv，Swish 可由 Sigmoid 和 Mul 表示。用同版 ORT 转换模型，核对转换时生成的算子清单，补齐模型特有的算子和融合算子后重新构建。

## 制作本地模型包

在四个文件所在目录执行。压缩包根目录只能有这四个普通文件，解压总大小不得超过 200 MiB。清单与 ZIP 并排存放。

```powershell
Compress-Archive -LiteralPath detector.ort,recognizer.ort,vocab.txt,config.json -DestinationPath comic-jp.zip -Force
(Get-Item comic-jp.zip).Length
(Get-FileHash comic-jp.zip -Algorithm SHA256).Hash
```

将以下 `manifest.json` 示例中的大小和摘要替换为上述实际输出。仅本地导入时可保留空下载地址。

```json
{
  "packs": [{
    "id": "comic-jp",
    "version": "1",
    "fileName": "comic-jp.zip",
    "sizeBytes": 12345678,
    "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    "downloadUrl": "",
    "scripts": ["JAPANESE"]
  }]
}
```

在 IO 线程用 `ModelManifest.parse` 读取可信清单，再调用 `importLocalPack(entry, zipFile)`。通过 `acquire` 取得租约，在租约内调用 `ModelPackBundleExtractor.extract(lease.file)`，推理结束并关闭会话后释放租约。
