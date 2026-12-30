# mangaOCR — 面向 Android 端侧的轻量化离线漫画 OCR 引擎

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Android MinSDK](https://img.shields.io/badge/Android-API%2026%2B%20(arm64--v8a)-3DDC84.svg)](#)
[![Kotlin](https://img.shields.io/badge/Kotlin-2.0%20Zero--OpenCV-7F52FF.svg)](#)

**mangaOCR** 是一个专为 Android 移动端漫画/条漫场景设计的**零 OpenCV、纯 Kotlin + 按需 FlatBuffers `.ort` 模型交付**的离线 OCR 引擎库。针对传统移动端通用 OCR（如 Google ML Kit）在日漫竖排多列、边缘假名/标点漏字、韩漫空格粘连以及重型 SDK 体积膨胀上的痛点进行了全链路重构。

---

## 核心特性

1. **零 OpenCV 纯 Kotlin 视觉前后处理**
   - 自适应滑窗切图（条漫高长图 768px 双窗、双页宽图 640px 双窗、常规单页 640px 单窗）+ 双线性 RGB NCHW Letterbox（同时支持对称 `[-1, 1]` 与 ImageNet 归一化）+ 扁平数组 NMS。
   - 内置纯 Kotlin **8-连通域 DBNet 概率图解码器**（`DbNetBoxDecoder`），同时兼容 `[1, 1, H, W]` DBNet 检测器与 `[N, >=6] + Mask` 漫画检测器。
   - 像素级字形概率掩膜（`Mask2D`）逆 Letterbox 映射回原帧坐标，直接服务下游漫画原位擦字与气泡底色保护。

2. **面向竖排漫画与长文本的 CTC 识别优化**
   - **竖排 90° 逆时针旋转归一化**：从共享帧 `ArgbImage` 原地裁切，将日/中漫竖排单列无损转为横排 CTC 输入。
   - **动态宽度分桶 + `FloatArrayPool` 张量池**：按 `96 / 160 / 256 / 384 / 512 / 768 px` 动态分桶（实测节省填充算力 **40%–50%+**），超宽条自动 768px 重叠滑窗拼接去重。
   - **双模式 CTC 解码**：原生支持 raw logits 与后置 Softmax 概率输出（`isProbabilities = true`，省去多余 `exp()` 运算）。
   - **首尾低置信度自动二次复识**：结合字符置信度与 Top-2 概率差判定边界截断风险，通过邻列中线约束安全扩框（`computeSafeColumnCrop`）进行有界复识。
   - **韩语 blank 间隔 MAD 空格还原**：自动恢复韩漫识别结果中的词间自然空格。

3. **端侧工程健壮性（体积、温控、安全与熔断）**
   - **零硬依赖反射加载 ONNX Runtime**：通过 `OrtReflectionSession` 在运行时自动探测 `onnxruntime-android`（剥离非 `arm64-v8a` ABI 并压缩打包后，宿主 APK 增量低至数 MiB，甚至配合 `useLegacyPackaging = true` 可倒减体积）。
   - **按需模型交付与防篡改**：`ModelPackManager` 支持 HTTP `Range` 断点续传、ETag 变更重下、SHA-256 校验、原子发布、本地 `.zip` 导入、多引用 `ModelLease` 活跃保护与 LRU 容量裁剪；`ModelPackBundleExtractor` 内置中央目录校验、Zip-Slip 路径穿越防御与 200 MiB 解压炸弹拦截。
   - **温控分级与熔断降级**：对接 Android `PowerManager.currentThermalStatus`（4 线程 / 2 线程 / 过热保护降级）；`MangaOcrSelector` 支持单帧异常无感回落备用引擎、连续 3 次异常熔断 60 秒，以及翻页失效 `isStillValid()` 毫秒级协程中断。

---

## 整体流水线架构

```mermaid
flowchart LR
    A["Bitmap / ArgbImage"] --> B["planDetectionWindows<br/>滑窗规划 (640 / 768)"]
    B --> C["fillLetterboxNchw<br/>双线性 RGB 归一化"]
    C --> D["OrtReflectionSession<br/>detector.ort"]
    D --> E["DbNetBoxDecoder / Box+Mask<br/>跨窗 NMS + Mask2D 逆映射"]
    E --> F["BatchedCtcComicRecognizer<br/>竖排 90° CCW 裁切 + 动态分桶"]
    F --> G["OrtReflectionSession<br/>recognizer.ort"]
    G --> H["CtcPostProcessor<br/>概率解码 + 边字安全复识 + 韩语空格"]
    H --> I["ReadingOrderGrouper<br/>竖排右→左聚合 + 掩膜融合"]
    I --> J["MangaOcrResult<br/>气泡 / 逐列文本 / 掩膜 / 遥测"]
```

---

## 真机模拟器实测对比（MuMu 12 · Android 12 `arm64-v8a`）

测试样本：双气泡三列竖排日漫页（`1600×900`）+ 双气泡两列竖排日漫页；离线模型包为 `PP-OCRv5 mobile` 转换的 FlatBuffers `.ort`（`comic-jp-zh-v5.zip`，`17.91 MiB`）。

| 对比维度 | Google ML Kit（同页对照） | **mangaOCR（端侧 `.ort` 实测）** |
|---|---|---|
| 第 1 页右气泡（3 列竖排） | `ちょうどいい` / `あっちのペンチで`（误识）/ `ひと体みしょう`（错字） | **`ちょうどいい` / `あっちのベンチで` / `ひと休みしよう`**（100% 准确） |
| 第 1 页左气泡（3 列竖排） | 偶发漏最右列或 `びっくり→がっくり` | **`なんでもない!急に虫が飛んできてびっくりしただけだから!`**（100% 准确） |
| 第 2 页双气泡（4 列竖排） | — | **`そろそろ帰ろうか？暗くなってきたよ`** / **`すごい景色だね！写真を撮っておこう`**（100% 准确） |
| 热启动单页端侧耗时（模拟器 CPU） | ~400–600 ms | **检测 `436 ms` + 识别 `302 ms` = `738 ms`**（2 桶，温控 `NORMAL`） |
| 整页复杂多行分桶收益 | — | 7 桶，**节省填充计算 `44%`** |
| 模型包体积（按需下载，不进 APK） | — | 日/中/英三语包 **`17.91 MiB`**；韩/英包 **`12.38 MiB`** |
| 宿主 App 集成后 APK 变化 | `39.57 MiB`（未压缩原生库） | 内嵌 `ort-comic-arm64.aar` + `useLegacyPackaging = true` 实测 **`30.08 MiB`** |

---

## 快速集成

### 1. 引入模块与 ONNX Runtime

在宿主 App 的 `build.gradle.kts` 中引入 `:mangaocr` 与仅含 `arm64-v8a` 的 ONNX Runtime：

```kotlin
android {
    defaultConfig {
        ndk { abiFilters += "arm64-v8a" }
    }
    packaging {
        jniLibs { useLegacyPackaging = true }
    }
}

dependencies {
    implementation(project(":mangaocr"))
    // 任选其一：放入自行裁剪的 app/libs/ort-comic-arm64.aar，或引入官方包
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
```

### 2. 下载或导入模型包并执行识别

```kotlin
val packManager = ModelPackManager(context)
val engine = MangaRuntimeFactory.create(context, packManager)

// 方式一：从 Manifest URL 下载（支持断点续传与 SHA-256 校验）
val manifest = ModelManifest.parse(manifestJsonText)
val jpPack = manifest.packs.first { OcrScript.JAPANESE in it.scripts }
packManager.installPack(jpPack).getOrThrow()

// 方式二：直接导入本地四文件 .zip 包
// packManager.importLocalPack(entry, localZipFile).getOrThrow()

// 执行整页漫画 OCR（支持传入翻页失效回调立即中断）
val result = engine.recognize(
    bitmap = pageBitmap,
    script = OcrScript.JAPANESE,
    isStillValid = { currentPageVersion == expectedVersion }
)

for (bubble in result.bubbles) {
    println("[Bubble #${bubble.id}] ${bubble.mergedText} @ ${bubble.bounds}")
}
println(result.telemetry?.let(B2DiagnosticsFormatter::formatFrameTelemetry))
```

---

## 生成 `.ort` 模型包与裁剪 ORT 运行时

本仓库不包含大体积二进制权重文件，可通过附带脚本一键复现：

```bash
# 1. 下载官方 PP-OCRv5 mobile ONNX，转换为预优化 FlatBuffers .ort 并生成 4 文件 .zip 与 manifest.json
pip install onnxruntime==1.20.0
python tools/convert_ppocrv5_to_ort.py --out-dir ./dist_packs
```

输出产物：
- `comic-jp-zh-v5.zip`（约 `17.91 MiB`，覆盖日语/中文/繁体/英文）
- `comic-ko-v5.zip`（约 `12.38 MiB`，覆盖韩语/英文）
- `manifest.json`（含精确 `sizeBytes` 与 `sha256`）

如需进一步通过算子白名单裁剪 `libonnxruntime.so`（可将压缩后运行时压到 4–6 MiB），参考 [`tools/b2_ort_build/README.md`](tools/b2_ort_build/README.md) 与 [`tools/b2_ort_build/comic_ocr_ops.config`](tools/b2_ort_build/comic_ocr_ops.config)。

---

## 运行单元测试

```bash
./gradlew :mangaocr:testDebugUnitTest :mangaocr:assembleRelease
```

---

## 开源协议与致谢

本项目基于 [Apache License 2.0](LICENSE) 开源。可选运行时与模型权重分别遵循各自上游协议（详见 [NOTICE](NOTICE)）：
- [ONNX Runtime](https://github.com/microsoft/onnxruntime)（MIT License）
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) / [RapidOCR](https://github.com/RapidAI/RapidOCR)（Apache-2.0 License）
