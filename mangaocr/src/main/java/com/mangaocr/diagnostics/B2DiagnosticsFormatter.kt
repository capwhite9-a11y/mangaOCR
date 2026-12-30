package com.mangaocr.diagnostics

import com.mangaocr.model.OcrScript
import java.util.Locale

enum class B2FallbackReason(val code: String, val label: String) {
    NONE("none", ""),
    DISABLED_BY_USER("disabled", "已停用 B2"),
    LATIN_SCRIPT("latin_script", "拉丁语系直走 ML Kit"),
    RUNTIME_NOT_BUNDLED("runtime_missing", "未内置 ORT 运行时"),
    MODEL_NOT_READY("model_missing", "当前语种未装模型包"),
    THERMAL_CRITICAL("thermal_critical", "设备过热保护降级"),
    CIRCUIT_OPEN("circuit_open", "连续异常熔断降级"),
    INFERENCE_ERROR("inference_error", "单帧异常回落")
}

data class B2EngineOverview(
    val enabled: Boolean,
    val runtimeAvailable: Boolean,
    val runtimeVersion: String?,
    val installedPackCount: Int,
    val installedScripts: Set<OcrScript>,
    val totalBytes: Long,
    val currentScript: OcrScript
)

data class B2FrameTelemetry(
    val backendName: String,
    val fallbackReason: B2FallbackReason = B2FallbackReason.NONE,
    val detectorMs: Long = 0L,
    val recognizerMs: Long = 0L,
    val bucketCount: Int = 0,
    val paddingSavingsPercent: Int = 0,
    val edgeReOcrCount: Int = 0,
    val thermalLabel: String = ""
)

object B2DiagnosticsFormatter {
    private const val KB = 1024L
    private const val MIB = KB * KB

    fun formatByteSize(bytes: Long): String = when {
        bytes < KB -> "${bytes.coerceAtLeast(0L)} B"
        bytes < MIB && bytes % KB == 0L -> "${bytes / KB} KB"
        bytes < MIB -> String.format(Locale.ROOT, "%.1f KB", bytes.toDouble() / KB)
        else -> String.format(Locale.ROOT, "%.1f MiB", bytes.toDouble() / MIB)
    }

    private enum class Status(val badge: String) {
        DISABLED("已停用"),
        NO_RUNTIME("待装运行时"),
        NO_MODEL("待下模型"),
        READY("已就绪")
    }

    private fun status(overview: B2EngineOverview): Status = when {
        !overview.enabled -> Status.DISABLED
        !overview.runtimeAvailable -> Status.NO_RUNTIME
        overview.currentScript !in overview.installedScripts -> Status.NO_MODEL
        else -> Status.READY
    }

    fun formatStatusBadge(overview: B2EngineOverview): String = status(overview).badge

    fun formatStatusSummary(overview: B2EngineOverview): String = with(overview) {
        when (status(overview)) {
            Status.DISABLED -> "已停用 B2，使用 ML Kit"
            Status.NO_RUNTIME -> "未内置 ORT 运行时，使用 ML Kit"
            Status.NO_MODEL -> buildString {
                append("${currentScript.displayName}未安装模型包")
                if (installedScripts.isNotEmpty()) {
                    append(" · 已安装")
                    append(installedScripts.sortedBy { it.ordinal }.joinToString("、") { it.displayName })
                }
            }
            Status.READY -> buildString {
                append("B2 已就绪 · ${currentScript.displayName}")
                append(" · 已安装 ${installedPackCount} 个模型包，共 ${formatByteSize(totalBytes)}")
                if (!runtimeVersion.isNullOrBlank()) append(" · ORT $runtimeVersion")
            }
        }
    }

    fun formatFrameTelemetry(telemetry: B2FrameTelemetry): String = with(telemetry) {
        when (backendName) {
            "mlkit" -> if (fallbackReason == B2FallbackReason.NONE) {
                "引擎=ML Kit"
            } else {
                "引擎=ML Kit（${fallbackReason.label}）"
            }
            "comic" -> buildList {
                add("引擎=B2漫画OCR")
                val timings = buildList {
                    if (detectorMs > 0) add("检测 ${detectorMs}ms")
                    if (recognizerMs > 0) add("识别 ${recognizerMs}ms")
                }
                if (timings.isNotEmpty()) add(timings.joinToString(" / "))
                val savings = if (paddingSavingsPercent > 0) "省填充${paddingSavingsPercent}%" else ""
                if (bucketCount > 0) {
                    add(if (savings.isEmpty()) "${bucketCount}桶" else "${bucketCount}桶($savings)")
                } else if (savings.isNotEmpty()) {
                    add(savings)
                }
                if (edgeReOcrCount > 0) add("边字复识$edgeReOcrCount")
                if (thermalLabel.isNotBlank()) add("温控${thermalLabel.trim().lineSequence().joinToString(" ")}")
            }.joinToString(" · ")
            else -> "引擎=${backendName.ifBlank { "未知" }}"
        }
    }
}
