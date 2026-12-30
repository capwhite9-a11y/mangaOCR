package com.mangaocr.diagnostics

import com.mangaocr.model.OcrScript
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class B2PreferencesAndDiagnosticsTest {
    private val ready = B2EngineOverview(
        enabled = true,
        runtimeAvailable = true,
        runtimeVersion = "1.20",
        installedPackCount = 2,
        installedScripts = setOf(OcrScript.JAPANESE, OcrScript.KOREAN),
        totalBytes = 40_265_318L,
        currentScript = OcrScript.JAPANESE
    )

    @Test
    fun acceptsAndTrimsHttpAndHttpsUrls() {
        listOf("https://example.org/model.json?v=2", "http://localhost:8080").forEach { url ->
            assertEquals(url, B2OcrPreferences.validateManifestUrl("  $url  "))
        }
    }

    @Test
    fun rejectsBlankUnsupportedAndMalformedUrls() {
        listOf(
            "", "   ", "file:///manifest.json", "ftp://example.org", "javascript:alert(1)",
            "https://", "http:///manifest.json", "https://:8080", "http:example.org",
            "https://bad host/model", "https://example.org:99999", "https://example.org/%zz"
        ).forEach { url ->
            assertNull(url, B2OcrPreferences.validateManifestUrl(url))
        }
    }

    @Test
    fun formatsByteSizesUsingBinaryUnits() {
        assertEquals("0 B", B2DiagnosticsFormatter.formatByteSize(-1L))
        assertEquals("0 B", B2DiagnosticsFormatter.formatByteSize(0L))
        assertEquals("1023 B", B2DiagnosticsFormatter.formatByteSize(1023L))
        assertEquals("1 KB", B2DiagnosticsFormatter.formatByteSize(1024L))
        assertEquals("1.5 KB", B2DiagnosticsFormatter.formatByteSize(1536L))
        assertEquals("512 KB", B2DiagnosticsFormatter.formatByteSize(512L * 1024))
        assertEquals("1.0 MiB", B2DiagnosticsFormatter.formatByteSize(1024L * 1024))
        assertEquals("38.4 MiB", B2DiagnosticsFormatter.formatByteSize(ready.totalBytes))
    }

    @Test
    fun disabledTakesPriorityOverMissingRuntime() {
        val overview = ready.copy(enabled = false, runtimeAvailable = false, runtimeVersion = null)
        assertEquals("已停用", B2DiagnosticsFormatter.formatStatusBadge(overview))
        assertTrue(B2DiagnosticsFormatter.formatStatusSummary(overview).contains("已停用 B2"))
    }

    @Test
    fun missingRuntimeTakesPriorityOverInstalledPacks() {
        val overview = ready.copy(runtimeAvailable = false, runtimeVersion = null)
        assertEquals("待装运行时", B2DiagnosticsFormatter.formatStatusBadge(overview))
        assertTrue(B2DiagnosticsFormatter.formatStatusSummary(overview).contains("未内置 ORT 运行时"))
    }

    @Test
    fun missingCurrentPackListsOtherInstalledScripts() {
        val overview = ready.copy(currentScript = OcrScript.CHINESE)
        assertEquals("待下模型", B2DiagnosticsFormatter.formatStatusBadge(overview))
        val summary = B2DiagnosticsFormatter.formatStatusSummary(overview)
        assertTrue(summary.contains("中文（含英文）未安装模型包"))
        assertTrue(summary.contains("日语"))
        assertTrue(summary.contains("韩语"))
    }

    @Test
    fun emptyInventoryOmitsInstalledScripts() {
        val overview = ready.copy(installedScripts = emptySet(), installedPackCount = 0, totalBytes = 0L)
        assertEquals("待下模型", B2DiagnosticsFormatter.formatStatusBadge(overview))
        assertEquals("日语（含英文）未安装模型包", B2DiagnosticsFormatter.formatStatusSummary(overview))
    }

    @Test
    fun readyShowsPackCountAndTotalSize() {
        assertEquals("已就绪", B2DiagnosticsFormatter.formatStatusBadge(ready))
        val summary = B2DiagnosticsFormatter.formatStatusSummary(ready)
        assertTrue(summary.contains("已就绪"))
        assertTrue(summary.contains("2 个模型包"))
        assertTrue(summary.contains("38.4 MiB"))
    }

    @Test
    fun formatsFullComicTelemetry() {
        val frame = B2FrameTelemetry(
            backendName = "comic",
            detectorMs = 42L,
            recognizerMs = 85L,
            bucketCount = 3,
            paddingSavingsPercent = 52,
            edgeReOcrCount = 1,
            thermalLabel = "NORMAL"
        )
        assertEquals(
            "引擎=B2漫画OCR · 检测 42ms / 识别 85ms · 3桶(省填充52%) · 边字复识1 · 温控NORMAL",
            B2DiagnosticsFormatter.formatFrameTelemetry(frame)
        )
    }

    @Test
    fun omitsEmptyComicMetricsAndSeparators() {
        val frame = B2FrameTelemetry("comic")
        assertEquals("引擎=B2漫画OCR", B2DiagnosticsFormatter.formatFrameTelemetry(frame))
        assertEquals(
            "引擎=B2漫画OCR · 识别 5ms · 2桶",
            B2DiagnosticsFormatter.formatFrameTelemetry(frame.copy(recognizerMs = 5L, bucketCount = 2))
        )
    }

    @Test
    fun formatsMlKitWithAndWithoutFallbackReasons() {
        fun format(reason: B2FallbackReason) =
            B2DiagnosticsFormatter.formatFrameTelemetry(B2FrameTelemetry("mlkit", reason))

        assertEquals("引擎=ML Kit", format(B2FallbackReason.NONE))
        assertEquals("引擎=ML Kit（当前语种未装模型包）", format(B2FallbackReason.MODEL_NOT_READY))
        assertEquals("引擎=ML Kit（设备过热保护降级）", format(B2FallbackReason.THERMAL_CRITICAL))
        assertEquals("引擎=ML Kit（连续异常熔断降级）", format(B2FallbackReason.CIRCUIT_OPEN))
    }
}
