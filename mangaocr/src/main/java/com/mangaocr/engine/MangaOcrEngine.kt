package com.mangaocr.engine

import android.graphics.Bitmap
import com.mangaocr.diagnostics.B2FallbackReason
import com.mangaocr.diagnostics.B2FrameTelemetry
import com.mangaocr.model.ArgbImage
import com.mangaocr.model.ComicDetectorHints
import com.mangaocr.model.DetectorLineHint
import com.mangaocr.model.MangaOcrResult
import com.mangaocr.model.OcrScript
import com.mangaocr.model.PixelBox
import com.mangaocr.model.RecognizedLine
import com.mangaocr.model.TextOrientation
import com.mangaocr.pack.ModelLease
import com.mangaocr.pack.ModelPackManager
import java.io.Closeable
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

class ComicModelNotReadyException(message: String = "Comic OCR model or runtime unavailable") :
    IllegalStateException(message)

internal suspend fun checkOcrFrame(isStillValid: () -> Boolean) {
    currentCoroutineContext().ensureActive()
    if (!isStillValid()) throw CancellationException("Stale OCR frame")
}

interface ComicDetectorSession : Closeable {
    suspend fun detect(
        image: ArgbImage,
        contentBounds: PixelBox,
        script: OcrScript,
        lease: ModelLease,
        isStillValid: () -> Boolean
    ): ComicDetectorHints

    override fun close() {}
}

interface ComicRecognizerSession : Closeable {
    suspend fun recognizeLine(
        image: ArgbImage,
        line: DetectorLineHint,
        script: OcrScript,
        lease: ModelLease,
        isStillValid: () -> Boolean
    ): String

    suspend fun recognizeBatch(
        image: ArgbImage,
        lines: List<DetectorLineHint>,
        script: OcrScript,
        lease: ModelLease,
        isStillValid: () -> Boolean
    ): List<String> = lines.map { line ->
        checkOcrFrame(isStillValid)
        recognizeLine(image, line, script, lease, isStillValid)
    }

    override fun close() {}
}

interface MangaOcrBackend : Closeable {
    val backendId: String
    suspend fun recognize(
        bitmap: Bitmap,
        script: OcrScript,
        contentBounds: PixelBox? = null,
        isStillValid: () -> Boolean = { true }
    ): MangaOcrResult

    suspend fun recognizeArgb(
        image: ArgbImage,
        script: OcrScript,
        contentBounds: PixelBox = PixelBox(0, 0, image.width, image.height),
        isStillValid: () -> Boolean = { true }
    ): MangaOcrResult
}

/**
 * 端侧漫画离线 OCR 主引擎：
 * 持有按需模型包租约（[ModelLease]），串联检测、批处理 CTC 识别、阅读序气泡分组与像素级掩膜融合。
 */
class MangaOcrEngine(
    private val packs: ModelPackManager,
    private val detector: ComicDetectorSession? = null,
    private val recognizer: ComicRecognizerSession? = null
) : MangaOcrBackend {
    override val backendId = "comic"
    private val closed = AtomicBoolean(false)

    override suspend fun recognize(
        bitmap: Bitmap,
        script: OcrScript,
        contentBounds: PixelBox?,
        isStillValid: () -> Boolean
    ): MangaOcrResult = withContext(Dispatchers.Default) {
        checkOcrFrame(isStillValid)
        val image = ArgbImage.fromAndroidBitmap(bitmap)
        val bounds = contentBounds ?: PixelBox(0, 0, image.width, image.height)
        recognizeArgb(image, script, bounds, isStillValid)
    }

    override suspend fun recognizeArgb(
        image: ArgbImage,
        script: OcrScript,
        contentBounds: PixelBox,
        isStillValid: () -> Boolean
    ): MangaOcrResult = withContext(Dispatchers.Default) {
        checkOcrFrame(isStillValid)
        if (closed.get() || detector == null || recognizer == null) {
            throw ComicModelNotReadyException("runtime_missing")
        }
        val lease = packs.acquire(script) ?: throw ComicModelNotReadyException("model_missing")
        lease.use {
            checkOcrFrame(isStillValid)
            val frameBox = PixelBox(0, 0, image.width, image.height)
            val bounds = contentBounds.intersect(frameBox)
                ?: return@use MangaOcrResult(emptyList(), emptyList(), B2FrameTelemetry(backendId))
            val hints = detector.detect(image, bounds, script, lease, isStillValid)
            checkOcrFrame(isStillValid)
            val clippedLines = hints.lines.mapNotNull { line ->
                bounds.intersect(line.bounds)?.let { line.copy(bounds = it) }
            }
            checkOcrFrame(isStillValid)
            val texts = if (clippedLines.isEmpty()) {
                emptyList()
            } else {
                recognizer.recognizeBatch(image, clippedLines, script, lease, isStillValid)
            }
            checkOcrFrame(isStillValid)
            check(texts.size == clippedLines.size) { "Comic OCR batch length mismatch" }

            val recognizedLines = clippedLines.mapIndexedNotNull { idx, line ->
                val text = texts[idx].trim()
                if (text.isBlank()) return@mapIndexedNotNull null
                val orientation = if (line.orientation != TextOrientation.UNKNOWN) {
                    line.orientation
                } else if (line.bounds.height > line.bounds.width * 1.45f) {
                    TextOrientation.VERTICAL
                } else {
                    TextOrientation.HORIZONTAL
                }
                RecognizedLine(
                    text = text,
                    bounds = line.bounds,
                    confidence = line.confidence,
                    orientation = orientation,
                    bubbleId = line.bubbleId,
                    glyphMask = line.glyphMask
                )
            }
            val bubbles = ReadingOrderGrouper.group(
                lines = recognizedLines,
                script = script,
                detectorHints = hints.copy(lines = clippedLines)
            )
            val detTel = (detector as? SlidingWindowComicDetector)?.lastTelemetry
            val recTel = (recognizer as? BatchedCtcComicRecognizer)?.lastTelemetry
            val telemetry = B2FrameTelemetry(
                backendName = backendId,
                fallbackReason = B2FallbackReason.NONE,
                detectorMs = detTel?.detectorMs ?: 0L,
                recognizerMs = recTel?.recognizerMs ?: 0L,
                bucketCount = recTel?.bucketCount ?: 0,
                paddingSavingsPercent = recTel?.paddingSavingsPercent ?: 0,
                edgeReOcrCount = recTel?.edgeReOcrCount ?: 0,
                thermalLabel = (recTel?.thermalTier ?: detTel?.thermalTier)?.name.orEmpty()
            )
            MangaOcrResult(bubbles = bubbles, rawLines = recognizedLines, telemetry = telemetry)
        }
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        try {
            detector?.close()
        } finally {
            recognizer?.close()
        }
    }
}

/**
 * 可选路由与熔断选择器：在主引擎未就绪、过热或连续 3 次推理异常时自动熔断 60 秒并回落到备用引擎。
 */
class MangaOcrSelector(
    private val packs: ModelPackManager,
    private val primary: MangaOcrBackend,
    private val fallback: MangaOcrBackend,
    private val enabledProvider: () -> Boolean = { true },
    private val runtimeAvailableProvider: () -> Boolean = { true },
    private val clockMs: () -> Long = { System.nanoTime() / 1_000_000L }
) : MangaOcrBackend {
    override val backendId = "selector"
    private var failures = 0
    private var retryAt = Long.MIN_VALUE

    override suspend fun recognize(
        bitmap: Bitmap,
        script: OcrScript,
        contentBounds: PixelBox?,
        isStillValid: () -> Boolean
    ): MangaOcrResult = route(script, isStillValid) {
        it.recognize(bitmap, script, contentBounds, isStillValid)
    }

    override suspend fun recognizeArgb(
        image: ArgbImage,
        script: OcrScript,
        contentBounds: PixelBox,
        isStillValid: () -> Boolean
    ): MangaOcrResult = route(script, isStillValid) {
        it.recognizeArgb(image, script, contentBounds, isStillValid)
    }

    internal suspend fun route(
        script: OcrScript,
        isStillValid: () -> Boolean = { true },
        invoke: suspend (MangaOcrBackend) -> MangaOcrResult
    ): MangaOcrResult {
        checkOcrFrame(isStillValid)
        val preReason = when {
            !enabledProvider() -> B2FallbackReason.DISABLED_BY_USER
            script == OcrScript.LATIN -> B2FallbackReason.LATIN_SCRIPT
            !runtimeAvailableProvider() -> B2FallbackReason.RUNTIME_NOT_BUNDLED
            synchronized(this) { clockMs() < retryAt } -> B2FallbackReason.CIRCUIT_OPEN
            !packs.isReady(script) -> B2FallbackReason.MODEL_NOT_READY
            else -> null
        }
        if (preReason != null) {
            return runFallback(preReason, isStillValid, invoke)
        }
        val result = try {
            invoke(primary)
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (err: Exception) {
            checkOcrFrame(isStillValid)
            val reason = when {
                err is ComicModelNotReadyException && err.message?.contains("thermal", true) == true -> {
                    synchronized(this) { failures = 0 }
                    B2FallbackReason.THERMAL_CRITICAL
                }
                err is ComicModelNotReadyException && err.message?.contains("runtime", true) == true -> {
                    synchronized(this) { failures = 0 }
                    B2FallbackReason.RUNTIME_NOT_BUNDLED
                }
                err is ComicModelNotReadyException -> {
                    synchronized(this) { failures = 0 }
                    B2FallbackReason.MODEL_NOT_READY
                }
                else -> {
                    val tripped = synchronized(this) {
                        if (++failures >= 3) {
                            retryAt = clockMs() + 60_000L
                            failures = 0
                            true
                        } else {
                            false
                        }
                    }
                    if (tripped) B2FallbackReason.CIRCUIT_OPEN else B2FallbackReason.INFERENCE_ERROR
                }
            }
            return runFallback(reason, isStillValid, invoke)
        }
        checkOcrFrame(isStillValid)
        synchronized(this) { failures = 0 }
        return result
    }

    private suspend fun runFallback(
        reason: B2FallbackReason,
        isStillValid: () -> Boolean,
        invoke: suspend (MangaOcrBackend) -> MangaOcrResult
    ): MangaOcrResult {
        checkOcrFrame(isStillValid)
        val res = invoke(fallback)
        checkOcrFrame(isStillValid)
        return res.copy(
            telemetry = B2FrameTelemetry(
                backendName = fallback.backendId,
                fallbackReason = reason
            )
        )
    }

    override fun close() {
        try {
            primary.close()
        } finally {
            if (primary !== fallback) fallback.close()
        }
    }
}
